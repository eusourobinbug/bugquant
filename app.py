"""
app.py — Servidor do BugQuant (FastAPI + WebSocket).

Rode com:   python app.py        e abra  http://localhost:8000

Fluxo em tempo real:
  conector (tick) -> MarketDataManager (velas) -> ExecutionEngine.on_price (stop/alvo/limite)
                                              -> fila do navegador (velas a cada 250 ms)
  laço de análise (1 s) -> AnalysisEngine -> sinais -> alertas sonoros, Parecer da Biblioteca,
                                                     modo semi/automático
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from analysis_engine import SETUP_INFO, SETUPS, AnalysisEngine
from backtester import Backtester, BacktestConfig
from execution_engine import ExecutionEngine, br
from knowledge_brain import ALLOWED_EXT, KnowledgeBrain
from market_data import B3_SYMBOLS, CRYPTO_SYMBOLS, TIMEFRAMES, MarketDataManager, contract_spec

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
MAX_UPLOAD_MB = 200

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
log = logging.getLogger("app")


# ----------------------------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------------------------
def clean_json(obj: Any) -> Any:
    """Troca NaN/inf por None para o JSON ser válido no navegador."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):  # numpy escalar
        try:
            return clean_json(obj.item())
        except Exception:
            return str(obj)
    return obj


def load_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_config_section(section: str, values: dict) -> None:
    data = load_config()
    data[section] = values
    CONFIG_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


class Hub:
    """Uma fila por navegador conectado; nada de envios concorrentes no mesmo socket."""

    def __init__(self) -> None:
        self.clients: dict[WebSocket, asyncio.Queue] = {}

    async def register(self, ws: WebSocket) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=800)
        self.clients[ws] = q
        return q

    def unregister(self, ws: WebSocket) -> None:
        self.clients.pop(ws, None)

    async def broadcast(self, msg: dict) -> None:
        if not self.clients:
            return
        data = json.dumps(clean_json(msg), ensure_ascii=False, separators=(",", ":"))
        for ws, q in list(self.clients.items()):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            q.put_nowait(data)


# ----------------------------------------------------------------------------------------------
# Estado global
# ----------------------------------------------------------------------------------------------
class AppState:
    def __init__(self) -> None:
        cfg = load_config()
        oll = cfg.get("ollama", {})
        self.hub = Hub()
        self.market = MarketDataManager()
        self.brain = KnowledgeBrain(BASE_DIR, oll.get("url", "http://localhost:11434"),
                                    oll.get("chat_model", "llama3.1"), oll.get("embed_model", "nomic-embed-text"))
        self.engine = AnalysisEngine(weight_provider=self.brain.memory.setup_weight)
        self.execution = ExecutionEngine(self.brain.memory, CONFIG_PATH, alert=self.alert)
        self.engine.rr = self.execution.cfg.default_rr
        self.backtester = Backtester(weight_provider=self.brain.memory.setup_weight)
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.pending_candles: list[dict] = []
        self.candle_dirty = False
        self.closed_since_analysis = True
        self.seen_signals: deque = deque(maxlen=500)
        self.signals: deque = deque(maxlen=60)
        self.pareceres: deque = deque(maxlen=20)
        self.alerts: deque = deque(maxlen=80)
        self.last_analysis: dict = {}
        self.recent_prices: deque = deque(maxlen=600)
        self.last_sharp_alert = 0.0
        self.last_backtest: Optional[dict] = None
        self.last_backtest_meta: dict = {}
        self.tasks: list[asyncio.Task] = []
        self.full_series_request = True

    async def alert(self, level: str, title: str, message: str, data: Optional[dict] = None) -> None:
        a = {"type": "alert", "level": level, "title": title, "message": message, "data": data or {},
             "time": time.time()}
        self.alerts.appendleft(a)
        await self.hub.broadcast(a)
        await self.hub.broadcast({"type": "portfolio", "portfolio": self.execution.state()})


S = AppState()


# ----------------------------------------------------------------------------------------------
# Tarefas de fundo
# ----------------------------------------------------------------------------------------------
async def on_tick(tick, candle: dict, closed: Optional[dict]) -> None:
    if closed:
        S.pending_candles.append(closed)
        S.closed_since_analysis = True
    S.pending_candles = [c for c in S.pending_candles if c["time"] != candle["time"]] + [candle]
    S.candle_dirty = True
    S.recent_prices.append((tick.ts, tick.price))
    await S.execution.on_price(tick.symbol, tick.price)


async def candle_pusher() -> None:
    """Envia velas ao navegador no máximo 4x por segundo."""
    last_portfolio = 0.0
    while True:
        await asyncio.sleep(0.25)
        try:
            if S.candle_dirty and S.pending_candles:
                batch = S.pending_candles[-5:]
                S.pending_candles = [batch[-1]]
                S.candle_dirty = False
                await S.hub.broadcast({"type": "candles", "candles": batch, "price": S.market.last_price,
                                       "ticks": S.market.tick_count})
            if time.time() - last_portfolio > 1.0:
                last_portfolio = time.time()
                await S.hub.broadcast({"type": "portfolio", "portfolio": S.execution.state()})
                status = S.market.status()
                key = (status["connector"], status["status"], status["fallback"])
                if key != getattr(S, "_last_status_key", None) or int(last_portfolio) % 5 == 0:
                    S._last_status_key = key
                    await S.hub.broadcast({"type": "status", "market": status})
        except Exception:
            log.exception("candle_pusher")


async def analysis_loop() -> None:
    while True:
        await asyncio.sleep(1.0)
        try:
            await run_analysis_once()
        except Exception:
            log.exception("analysis_loop")


async def run_analysis_once() -> None:
    df = S.market.aggregator.to_df()
    if df.empty:
        return
    full = S.closed_since_analysis or S.full_series_request
    S.closed_since_analysis = False
    S.full_series_request = False
    symbol = S.market.symbol
    tick_size = contract_spec(symbol)["tick"]
    res = await asyncio.to_thread(S.engine.analyze, df, symbol, full, 3, tick_size)
    S.last_analysis = res
    await S.hub.broadcast({"type": "analysis", **res})
    if not res.get("ready"):
        return
    atr = res["indicators"].get("atr")
    price = S.market.last_price
    for sig in res["signals"]:
        if sig["id"] in S.seen_signals:
            continue
        S.seen_signals.append(sig["id"])
        sig["symbol"] = symbol
        S.signals.appendleft(sig)
        await S.hub.broadcast({"type": "signal", "signal": sig})
        if sig["score"] >= S.execution.cfg.alert_min_score:
            await S.alert("buy" if sig["direction"] == "buy" else "sell",
                          f"{sig['label']} forte · {sig['nome']}",
                          f"{symbol} score {sig['score']:.0f} — {sig['reason']}", {"signal_id": sig["id"]})
        asyncio.create_task(make_parecer(sig))
        out = await S.execution.on_signal(sig, symbol, price, atr)
        if out and out.get("pending"):
            await S.alert("buy" if sig["direction"] == "buy" else "sell", "Confirmação pendente (semi-automático)",
                          f"{sig['label']} {symbol} pelo {sig['nome']} — confirme no Terminal em "
                          f"{S.execution.cfg.semi_timeout_s}s", {"pending": out["pending"]})
        elif out and out.get("order"):
            o = out["order"]
            await S.alert("buy" if sig["direction"] == "buy" and o.get("ok") else ("sell" if o.get("ok") else "critical"),
                          "Ordem automática" if o.get("ok") else "Ordem automática recusada", o.get("msg", ""))
    await check_sharp_move(atr)


async def check_sharp_move(atr: Optional[float]) -> None:
    if not atr or len(S.recent_prices) < 5:
        return
    now = time.time()
    window = [p for ts, p in S.recent_prices if ts >= now - 10]
    if len(window) < 3 or now - S.last_sharp_alert < 60:
        return
    drop = window[-1] - max(window)
    tf_factor = max(1.0, math.sqrt(10.0 / S.market.tf_seconds)) if S.market.tf_seconds < 10 else 1.0
    if drop <= -2.5 * atr * tf_factor:
        S.last_sharp_alert = now
        await S.alert("sell", "Queda brusca", f"{S.market.symbol} caiu {br(abs(drop))} em 10 s "
                                              f"({abs(drop) / atr:.1f}x o ATR)")


async def make_parecer(sig: dict) -> None:
    try:
        par = await asyncio.to_thread(S.brain.parecer_for_signal, sig)
        par["time"] = time.time()
        S.pareceres.appendleft(par)
        await S.hub.broadcast({"type": "parecer", "parecer": par})
    except Exception:
        log.exception("parecer")


def schedule_library_broadcast() -> None:
    if S.loop:
        asyncio.run_coroutine_threadsafe(
            S.hub.broadcast({"type": "library", "books": S.brain.library.list_books(),
                             "status": S.brain.library.status()}), S.loop)


async def boot_brain() -> None:
    await asyncio.to_thread(S.brain.library.init_backends)
    pending = await asyncio.to_thread(S.brain.library.scan_folder)
    for p in pending:
        await asyncio.to_thread(S.brain.library.index_file, p)


async def on_market_status(status: dict) -> None:
    await S.hub.broadcast({"type": "status", "market": status})
    if status.get("fallback"):
        await S.alert("critical", "Fonte de dados indisponível",
                      f"Usando o SIMULADOR. Motivo: {status.get('fallback_reason')}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    S.loop = asyncio.get_running_loop()
    S.brain.library.on_change = schedule_library_broadcast
    S.market.add_listener(on_tick)
    S.market.on_status_change = on_market_status
    mcfg = load_config().get("market", {})
    try:
        await S.market.start(mcfg.get("source", "cripto"), mcfg.get("symbol", "BTC/USDT"),
                             mcfg.get("timeframe", "15s"), mcfg.get("exchange", "binance"))
    except Exception:
        log.exception("falha ao iniciar dados; usando simulador")
        await S.market.start("simulador", "BTC/USDT", "15s")
    S.execution.source_name = S.market.status()["connector"] or "simulador"
    S.tasks = [asyncio.create_task(candle_pusher()), asyncio.create_task(analysis_loop()),
               asyncio.create_task(boot_brain())]
    log.info("BugQuant pronto — abra o endereço mostrado pelo uvicorn abaixo (padrão http://localhost:8000)")
    yield
    for t in S.tasks:
        t.cancel()
    await S.market.stop()


app = FastAPI(title="BugQuant", lifespan=lifespan)
(BASE_DIR / "static").mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


# ----------------------------------------------------------------------------------------------
# Página e WebSocket
# ----------------------------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8"))


def snapshot() -> dict:
    df = S.market.aggregator.to_df()
    candles = [] if df.empty else df[["time", "open", "high", "low", "close", "volume"]].to_dict("records")
    S.full_series_request = True
    return {
        "type": "snapshot",
        "market": S.market.status(),
        "candles": candles,
        "analysis": S.last_analysis,
        "signals": list(S.signals),
        "pareceres": list(S.pareceres)[:5],
        "alerts": list(S.alerts)[:20],
        "portfolio": S.execution.state(),
        "setups": [{"key": k, **{kk: vv for kk, vv in SETUP_INFO[k].items() if kk != "busca"}} for k in SETUPS],
        "symbols": {"cripto": CRYPTO_SYMBOLS, "mt5": B3_SYMBOLS, "simulador": CRYPTO_SYMBOLS + B3_SYMBOLS},
        "timeframes": list(TIMEFRAMES.keys()),
    }


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    q = await S.hub.register(ws)
    await q.put(json.dumps(clean_json(snapshot()), ensure_ascii=False))

    async def sender():
        while True:
            data = await q.get()
            await ws.send_text(data)

    send_task = asyncio.create_task(sender())
    try:
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await q.put('{"type":"pong"}')
            elif msg == "snapshot":
                await q.put(json.dumps(clean_json(snapshot()), ensure_ascii=False))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        send_task.cancel()
        S.hub.unregister(ws)


# ----------------------------------------------------------------------------------------------
# REST — mercado
# ----------------------------------------------------------------------------------------------
class SourceReq(BaseModel):
    source: str = "cripto"
    symbol: str = "BTC/USDT"
    timeframe: str = "15s"
    exchange: str = "binance"


@app.get("/api/state")
async def api_state():
    brain = await asyncio.to_thread(S.brain.status)
    return clean_json({"market": S.market.status(), "portfolio": S.execution.state(),
                       "analysis": S.last_analysis, "brain": brain})


@app.post("/api/source")
async def api_source(req: SourceReq):
    if S.execution.positions:
        raise HTTPException(400, "Zere as posições antes de trocar de ativo/fonte.")
    if not re.fullmatch(r"[A-Za-z0-9$/._\-]{2,20}", req.symbol.strip()):
        raise HTTPException(400, "símbolo inválido")
    status = await S.market.start(req.source, req.symbol.strip().upper() if req.source != "cripto" else
                                  req.symbol.strip().upper(), req.timeframe, req.exchange)
    S.execution.source_name = status["connector"] or req.source
    S.seen_signals.clear()
    S.signals.clear()
    S.recent_prices.clear()
    S.closed_since_analysis = True
    save_config_section("market", {"source": req.source, "symbol": status["symbol"],
                                   "timeframe": status["timeframe"], "exchange": req.exchange})
    await S.hub.broadcast(clean_json(snapshot()))
    if status.get("fallback"):
        await S.alert("critical", "Fonte de dados indisponível",
                      f"Usando o SIMULADOR. Motivo: {status.get('fallback_reason')}")
    return clean_json(status)


# ----------------------------------------------------------------------------------------------
# REST — ordens e risco
# ----------------------------------------------------------------------------------------------
class OrderReq(BaseModel):
    side: str
    qty: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


@app.post("/api/order")
async def api_order(req: OrderReq):
    atr = (S.last_analysis.get("indicators") or {}).get("atr")
    res = await S.execution.submit_market(S.market.symbol, req.side, S.market.last_price, qty=req.qty,
                                          stop_loss=req.stop_loss, take_profit=req.take_profit, atr=atr,
                                          origin="manual")
    await S.hub.broadcast({"type": "portfolio", "portfolio": S.execution.state()})
    return clean_json(res)


@app.post("/api/close")
async def api_close():
    res = await S.execution.close_position(S.market.symbol, S.market.last_price, "manual")
    await S.hub.broadcast({"type": "portfolio", "portfolio": S.execution.state()})
    return clean_json(res)


@app.post("/api/panic")
async def api_panic():
    res = await S.execution.panic({S.market.symbol: S.market.last_price})
    return clean_json(res)


@app.post("/api/pending/{pid}/{action}")
async def api_pending(pid: str, action: str):
    if action == "confirm":
        atr = (S.last_analysis.get("indicators") or {}).get("atr")
        res = await S.execution.confirm_pending(pid, S.market.last_price, atr)
    elif action == "reject":
        res = {"ok": S.execution.reject_pending(pid), "msg": "sinal descartado"}
    else:
        raise HTTPException(400, "ação inválida")
    await S.hub.broadcast({"type": "portfolio", "portfolio": S.execution.state()})
    return clean_json(res)


@app.get("/api/risk")
async def api_risk_get():
    return clean_json(S.execution.state()["config"])


@app.post("/api/risk")
async def api_risk_set(changes: dict):
    try:
        cfg = S.execution.update_config(changes)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    S.engine.rr = cfg.default_rr
    await S.hub.broadcast({"type": "portfolio", "portfolio": S.execution.state()})
    return clean_json(S.execution.state()["config"])


class KeysReq(BaseModel):
    api_key: str = ""
    secret: str = ""


@app.post("/api/keys")
async def api_keys(req: KeysReq):
    # Edição educacional: não aceita nem guarda chaves de corretora.
    raise HTTPException(403, "Edição educacional: o BugQuant não aceita chaves de API nem opera conta real.")


class LiveReq(BaseModel):
    enable: bool
    phrase: str = ""


@app.post("/api/live")
async def api_live(req: LiveReq):
    if not req.enable:
        S.execution.disable_live()
        await S.alert("critical", "Modo real DESLIGADO", "Voltando ao paper trading.")
        return {"ok": True, "live": False}
    raise HTTPException(403, "Edição educacional: conta real desativada — somente paper trading.")
    try:
        res = await asyncio.to_thread(S.execution.enable_live, req.phrase)
    except Exception as exc:
        raise HTTPException(400, str(exc))
    await S.alert("critical", "MODO REAL LIGADO", f"Ordens serão enviadas para {res['broker']}.")
    return res


@app.post("/api/paper/reset")
async def api_paper_reset():
    try:
        S.execution.reset_paper()
    except Exception as exc:
        raise HTTPException(400, str(exc))
    await S.hub.broadcast({"type": "portfolio", "portfolio": S.execution.state()})
    return {"ok": True}


@app.post("/api/unlock")
async def api_unlock():
    S.execution.unlock()
    await S.hub.broadcast({"type": "portfolio", "portfolio": S.execution.state()})
    return {"ok": True}


# ----------------------------------------------------------------------------------------------
# REST — backtest
# ----------------------------------------------------------------------------------------------
class BacktestReq(BaseModel):
    source: str = "cripto"
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "5m"
    days: float = 7
    setups: list[str] = list(SETUPS)
    rr: float = 2.0
    initial_capital: float = 10000.0
    risk_pct: float = 1.0
    fee_pct: float = 0.04
    slippage_pct: float = 0.01
    max_bars_in_trade: int = 60
    min_score: float = 0.0
    use_weights: bool = False


@app.post("/api/backtest")
async def api_backtest(req: BacktestReq):
    if req.timeframe not in TIMEFRAMES:
        raise HTTPException(400, "timeframe inválido")
    tf = TIMEFRAMES[req.timeframe]
    seconds_back = int(max(req.days, 0.05) * 86400)
    if seconds_back // tf > 60000:
        raise HTTPException(400, f"período longo demais para {req.timeframe} ({seconds_back // tf} velas). "
                                 "Use um timeframe maior ou menos dias (máx. 60.000 velas).")
    t0 = time.time()
    df, origin = await S.market.fetch_history(req.source, req.symbol.strip().upper(), tf, seconds_back, req.exchange)
    cfg = BacktestConfig(symbol=req.symbol.strip().upper(), setups=req.setups, rr=req.rr,
                         initial_capital=req.initial_capital, risk_pct=req.risk_pct, fee_pct=req.fee_pct,
                         slippage_pct=req.slippage_pct, max_bars_in_trade=req.max_bars_in_trade,
                         min_score=req.min_score, use_weights=req.use_weights)
    try:
        result = await asyncio.to_thread(S.backtester.run, df, cfg)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    result["origin"] = origin
    result["elapsed_s"] = round(time.time() - t0, 2)
    result["n_candles"] = len(df)
    S.last_backtest = result
    S.last_backtest_meta = {"symbol": cfg.symbol, "source": origin}
    return JSONResponse(clean_json(result))


@app.post("/api/brain/learn_backtest")
async def api_learn_backtest():
    if not S.last_backtest or not S.last_backtest.get("trades"):
        raise HTTPException(400, "rode um backtest com trades primeiro")
    n = S.brain.memory.import_backtest(S.last_backtest["trades"], S.last_backtest_meta["symbol"],
                                       S.last_backtest_meta["source"])
    return {"ok": True, "imported": n}


@app.post("/api/brain/clear_backtest")
async def api_clear_backtest():
    return {"ok": True, "deleted": S.brain.memory.clear_backtest()}


# ----------------------------------------------------------------------------------------------
# REST — biblioteca e cérebro
# ----------------------------------------------------------------------------------------------
def safe_filename(name: str) -> str:
    name = Path(name).name
    stem, ext = Path(name).stem, Path(name).suffix.lower()
    stem = re.sub(r"[^\w\-. ]+", "_", stem, flags=re.UNICODE).strip(" .")[:120] or "livro"
    return f"{stem}{ext}"


@app.post("/api/books/upload")
async def api_upload(files: list[UploadFile] = File(...)):
    saved = []
    for f in files:
        name = safe_filename(f.filename or "livro.txt")
        if Path(name).suffix.lower() not in ALLOWED_EXT:
            saved.append({"file": name, "ok": False, "error": "formato não suportado (use PDF, EPUB, TXT ou MD)"})
            continue
        dest = S.brain.library.books_dir / name
        size = 0
        with dest.open("wb") as out:
            while chunk := await f.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(413, f"{name}: maior que {MAX_UPLOAD_MB} MB")
                out.write(chunk)
        S.brain.library.register_file(dest)
        asyncio.get_running_loop().run_in_executor(None, S.brain.library.index_file, dest)
        saved.append({"file": name, "ok": True, "size": size})
    schedule_library_broadcast()
    return {"files": saved}


@app.get("/api/books")
async def api_books():
    status = await asyncio.to_thread(S.brain.status)
    return clean_json({"books": S.brain.library.list_books(), "status": status})


@app.delete("/api/books/{book_id}")
async def api_book_delete(book_id: int):
    ok = await asyncio.to_thread(S.brain.library.delete_book, book_id, True)
    if not ok:
        raise HTTPException(404, "livro não encontrado")
    return {"ok": True}


@app.post("/api/books/reindex")
async def api_reindex():
    asyncio.get_running_loop().run_in_executor(None, S.brain.library.reindex_all)
    return {"ok": True, "msg": "reindexação iniciada"}


class AskReq(BaseModel):
    question: str


@app.post("/api/brain/ask")
async def api_ask(req: AskReq):
    q = req.question.strip()
    if not q:
        raise HTTPException(400, "pergunta vazia")
    return clean_json(await asyncio.to_thread(S.brain.ask, q[:2000]))


@app.get("/api/brain/insights")
async def api_insights():
    return clean_json(await asyncio.to_thread(S.brain.memory.insights))


@app.get("/api/trades")
async def api_trades(limit: int = 100, include_backtest: bool = False):
    return clean_json({"trades": S.brain.memory.list_trades(min(limit, 1000), include_backtest)})


@app.get("/api/brain/status")
async def api_brain_status():
    return clean_json(await asyncio.to_thread(S.brain.status))


class OllamaReq(BaseModel):
    url: str = "http://localhost:11434"
    chat_model: str = "llama3.1"
    embed_model: str = "nomic-embed-text"


@app.post("/api/ollama")
async def api_ollama(req: OllamaReq):
    if not re.match(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?/?$", req.url.strip()):
        raise HTTPException(400, "por segurança, o Ollama precisa estar em localhost")
    await asyncio.to_thread(S.brain.configure_ollama, req.url, req.chat_model, req.embed_model)
    save_config_section("ollama", req.model_dump())
    return clean_json(await asyncio.to_thread(S.brain.status))


if __name__ == "__main__":
    import uvicorn

    # 127.0.0.1 = só este computador acessa (não exponha na rede)
    import os

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
