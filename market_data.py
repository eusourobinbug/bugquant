"""
market_data.py — Camada de dados unificada do BugQuant.

Três conectores intercambiáveis, todos com a mesma interface:
  * CryptoConnector    -> WebSocket público (Binance aggTrade / Bybit publicTrade) tick-a-tick,
                          histórico via ccxt (com fallback HTTP direto para data-api.binance.vision).
  * MT5Connector       -> Terminal MetaTrader 5 aberto no Windows (WIN$, WDO$, ações B3).
  * SimulatorConnector -> Gerador de ticks sintéticos (fallback automático quando a fonte real falha).

O MarketDataManager agrega os ticks em velas (1s, 5s, 15s, 1m, 5m, 15m), distribui para os ouvintes
(motor de análise, execução, WebSocket do navegador) e troca para o simulador sozinho quando a fonte
real não entrega ticks.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import threading
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Awaitable, Callable, Optional

import numpy as np
import pandas as pd

log = logging.getLogger("market_data")

try:  # WebSocket cliente
    import websockets
except ImportError:  # pragma: no cover
    websockets = None

try:  # ccxt assíncrono (histórico REST)
    import ccxt.async_support as ccxt_async
except Exception:  # pragma: no cover
    ccxt_async = None

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

try:  # Só existe no Windows com o pacote oficial instalado
    import MetaTrader5 as mt5
except Exception:  # pragma: no cover
    mt5 = None


# ----------------------------------------------------------------------------------------------
# Constantes
# ----------------------------------------------------------------------------------------------
TIMEFRAMES: dict[str, int] = {"1s": 1, "5s": 5, "15s": 15, "1m": 60, "5m": 300, "15m": 900}
CRYPTO_SYMBOLS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT"]
B3_SYMBOLS = ["WIN$", "WDO$", "PETR4", "VALE3", "ITUB4", "BBDC4", "BBAS3", "ABEV3"]
SOURCES = ("cripto", "mt5", "simulador")

# preço inicial, tamanho do tick e volatilidade por segundo (fração) do simulador
SIM_PARAMS: dict[str, tuple[float, float, float]] = {
    "BTC/USDT": (95000.0, 0.01, 0.00018),
    "ETH/USDT": (3500.0, 0.01, 0.00022),
    "SOL/USDT": (200.0, 0.01, 0.00030),
    "BNB/USDT": (650.0, 0.01, 0.00020),
    "XRP/USDT": (2.2, 0.0001, 0.00030),
    "DOGE/USDT": (0.38, 0.00001, 0.00035),
    "WIN$": (128000.0, 5.0, 0.00012),
    "WDO$": (5800.0, 0.5, 0.00008),
    "PETR4": (38.0, 0.01, 0.00010),
    "VALE3": (58.0, 0.01, 0.00010),
}

TickCallback = Callable[["Tick"], Awaitable[None]]


@dataclass
class Tick:
    symbol: str
    price: float
    volume: float
    ts: float  # epoch em segundos (UTC)
    side: Optional[str] = None  # "buy" (agressão compradora) | "sell" | None


def contract_spec(symbol: str) -> dict:
    """Multiplicador financeiro, passo de quantidade e tick de cada instrumento."""
    s = symbol.upper()
    if s.startswith("WIN"):
        return {"multiplier": 0.2, "qty_step": 1, "min_qty": 1, "tick": 5.0, "currency": "R$", "kind": "futuro"}
    if s.startswith("IND"):
        return {"multiplier": 1.0, "qty_step": 1, "min_qty": 1, "tick": 5.0, "currency": "R$", "kind": "futuro"}
    if s.startswith("WDO"):
        return {"multiplier": 10.0, "qty_step": 1, "min_qty": 1, "tick": 0.5, "currency": "R$", "kind": "futuro"}
    if s.startswith("DOL"):
        return {"multiplier": 50.0, "qty_step": 1, "min_qty": 1, "tick": 0.5, "currency": "R$", "kind": "futuro"}
    if "/" in s:
        return {"multiplier": 1.0, "qty_step": 0.0001, "min_qty": 0.0001, "tick": 0.01, "currency": "US$",
                "kind": "cripto"}
    return {"multiplier": 1.0, "qty_step": 1, "min_qty": 1, "tick": 0.01, "currency": "R$", "kind": "acao"}


def resample_ohlcv(df: pd.DataFrame, tf_seconds: int) -> pd.DataFrame:
    """Reamostra velas (coluna time em segundos) para um timeframe maior."""
    if df.empty:
        return df
    d = df.copy()
    d["bucket"] = (d["time"] // tf_seconds) * tf_seconds
    agg = {
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        "buy_vol": "sum", "sell_vol": "sum",
    }
    for col in ("buy_vol", "sell_vol"):
        if col not in d.columns:
            d[col] = 0.0
    out = d.groupby("bucket", sort=True).agg(agg).reset_index().rename(columns={"bucket": "time"})
    out["time"] = out["time"].astype("int64")
    return out


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "buy_vol", "sell_vol"])


# ----------------------------------------------------------------------------------------------
# Agregador de velas
# ----------------------------------------------------------------------------------------------
class CandleAggregator:
    """Monta velas OHLCV + volume comprador/vendedor a partir de ticks."""

    def __init__(self, tf_seconds: int, maxlen: int = 3000):
        self.tf = int(tf_seconds)
        self.maxlen = maxlen
        self.candles: list[dict] = []
        self.lock = threading.Lock()

    def bucket(self, ts: float) -> int:
        return int(ts // self.tf * self.tf)

    def seed(self, df: pd.DataFrame) -> None:
        with self.lock:
            self.candles = []
            if df is None or df.empty:
                return
            d = df.tail(self.maxlen)
            for row in d.itertuples(index=False):
                self.candles.append({
                    "time": int(row.time), "open": float(row.open), "high": float(row.high),
                    "low": float(row.low), "close": float(row.close), "volume": float(row.volume),
                    "buy_vol": float(getattr(row, "buy_vol", 0.0) or 0.0),
                    "sell_vol": float(getattr(row, "sell_vol", 0.0) or 0.0),
                    "ticks": 0,
                })

    def add_tick(self, t: Tick) -> tuple[dict, Optional[dict]]:
        b = self.bucket(t.ts)
        closed = None
        with self.lock:
            last = self.candles[-1] if self.candles else None
            if last is None or b > last["time"]:
                if last is not None:
                    closed = dict(last)
                self.candles.append({
                    "time": b, "open": t.price, "high": t.price, "low": t.price, "close": t.price,
                    "volume": 0.0, "buy_vol": 0.0, "sell_vol": 0.0, "ticks": 0,
                })
                if len(self.candles) > self.maxlen:
                    del self.candles[: len(self.candles) - self.maxlen]
            cur = self.candles[-1]
            if b < cur["time"]:  # tick atrasado de vela já fechada: ignora
                return dict(cur), None
            cur["high"] = max(cur["high"], t.price)
            cur["low"] = min(cur["low"], t.price)
            cur["close"] = t.price
            cur["volume"] += t.volume
            cur["ticks"] += 1
            if t.side == "buy":
                cur["buy_vol"] += t.volume
            elif t.side == "sell":
                cur["sell_vol"] += t.volume
            return dict(cur), closed

    def to_df(self) -> pd.DataFrame:
        with self.lock:
            if not self.candles:
                return _empty_df()
            return pd.DataFrame(self.candles)

    def last_close(self) -> Optional[float]:
        with self.lock:
            return self.candles[-1]["close"] if self.candles else None


# ----------------------------------------------------------------------------------------------
# Conectores
# ----------------------------------------------------------------------------------------------
class BaseConnector:
    name = "base"

    def __init__(self) -> None:
        self.running = False
        self.status = "parado"
        self.last_error = ""
        self._task: Optional[asyncio.Task] = None

    def symbols(self) -> list[str]:
        return []

    async def start(self, symbol: str, on_tick: TickCallback) -> None:
        raise NotImplementedError

    async def stop(self) -> None:
        self.running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None
        self.status = "parado"

    async def fetch_history(self, symbol: str, tf_seconds: int, seconds_back: int) -> pd.DataFrame:
        raise NotImplementedError


class CryptoConnector(BaseConnector):
    """Streaming público tick-a-tick (sem chave, sem rate-limit de REST) + histórico."""

    name = "cripto"
    # timeframes de vela nativos usados para buscar histórico (segundos -> string ccxt/binance)
    NATIVE_TF = [(3600, "1h"), (900, "15m"), (300, "5m"), (60, "1m"), (1, "1s")]

    def __init__(self, exchange: str = "binance") -> None:
        super().__init__()
        self.exchange = exchange if exchange in ("binance", "bybit") else "binance"
        self.name = f"cripto:{self.exchange}"

    def symbols(self) -> list[str]:
        return list(CRYPTO_SYMBOLS)

    # ------------------------------ streaming ------------------------------
    async def start(self, symbol: str, on_tick: TickCallback) -> None:
        if websockets is None:
            raise RuntimeError("pacote 'websockets' não instalado")
        self.running = True
        self.status = "conectando"
        self._task = asyncio.create_task(self._run(symbol, on_tick))

    async def _run(self, symbol: str, on_tick: TickCallback) -> None:
        backoff = 1.0
        while self.running:
            try:
                if self.exchange == "bybit":
                    await self._run_bybit(symbol, on_tick)
                else:
                    await self._run_binance(symbol, on_tick)
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # reconecta com backoff exponencial
                self.status = "reconectando"
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.warning("WebSocket %s caiu: %s (nova tentativa em %.0fs)", self.exchange, exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _run_binance(self, symbol: str, on_tick: TickCallback) -> None:
        stream = symbol.replace("/", "").lower()
        url = f"wss://stream.binance.com:9443/ws/{stream}@aggTrade"
        async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_size=2 ** 20) as ws:
            self.status = "conectado"
            self.last_error = ""
            async for raw in ws:
                if not self.running:
                    break
                d = json.loads(raw)
                if "p" not in d:
                    continue
                # m=True -> comprador é maker -> agressão VENDEDORA
                side = "sell" if d.get("m") else "buy"
                await on_tick(Tick(symbol, float(d["p"]), float(d["q"]), d["T"] / 1000.0, side))

    async def _run_bybit(self, symbol: str, on_tick: TickCallback) -> None:
        url = "wss://stream.bybit.com/v5/public/spot"
        sym = symbol.replace("/", "").upper()
        async with websockets.connect(url, ping_interval=None, max_size=2 ** 20) as ws:
            await ws.send(json.dumps({"op": "subscribe", "args": [f"publicTrade.{sym}"]}))
            self.status = "conectado"
            self.last_error = ""
            last_ping = time.time()
            while self.running:
                if time.time() - last_ping > 18:
                    await ws.send(json.dumps({"op": "ping"}))
                    last_ping = time.time()
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5)
                except asyncio.TimeoutError:
                    continue
                d = json.loads(raw)
                for tr in d.get("data", []) if isinstance(d.get("data"), list) else []:
                    side = "buy" if tr.get("S") == "Buy" else "sell"
                    await on_tick(Tick(symbol, float(tr["p"]), float(tr["v"]), int(tr["T"]) / 1000.0, side))

    # ------------------------------ histórico ------------------------------
    def _native_for(self, tf_seconds: int) -> tuple[int, str]:
        for secs, name in self.NATIVE_TF:
            if secs == 1 and self.exchange != "binance":
                continue
            if tf_seconds % secs == 0:
                return secs, name
        return 60, "1m"

    async def fetch_history(self, symbol: str, tf_seconds: int, seconds_back: int,
                            max_candles: int = 60000) -> pd.DataFrame:
        native_secs, native_tf = self._native_for(tf_seconds)
        now_ms = int(time.time() * 1000)
        since = now_ms - int(seconds_back) * 1000
        rows: list[list] = []
        try:
            rows = await self._fetch_ccxt(symbol, native_tf, native_secs, since, now_ms, max_candles)
        except Exception as exc:
            log.warning("ccxt falhou (%s); tentando HTTP direto da Binance", exc)
            if self.exchange == "binance" or native_tf != "1s":
                rows = await self._fetch_binance_http(symbol, native_tf, native_secs, since, now_ms, max_candles)
        if not rows:
            raise RuntimeError("não foi possível obter histórico da corretora")
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df = df.drop_duplicates("ts").sort_values("ts")
        df["time"] = (df["ts"] // 1000).astype("int64")
        df["buy_vol"] = 0.0
        df["sell_vol"] = 0.0
        df = df[["time", "open", "high", "low", "close", "volume", "buy_vol", "sell_vol"]].astype(
            {"open": float, "high": float, "low": float, "close": float, "volume": float})
        if tf_seconds != native_secs:
            df = resample_ohlcv(df, tf_seconds)
        return df.reset_index(drop=True)

    async def _fetch_ccxt(self, symbol, tf, tf_secs, since, now_ms, max_candles) -> list[list]:
        if ccxt_async is None:
            raise RuntimeError("ccxt não instalado")
        ex = getattr(ccxt_async, self.exchange)({"enableRateLimit": True, "timeout": 15000})
        out: list[list] = []
        try:
            cursor = since
            while cursor < now_ms and len(out) < max_candles:
                batch = await ex.fetch_ohlcv(symbol, tf, since=cursor, limit=1000)
                if not batch:
                    break
                out.extend(batch)
                nxt = batch[-1][0] + tf_secs * 1000
                if nxt <= cursor:
                    break
                cursor = nxt
                if len(batch) < 5:
                    break
        finally:
            await ex.close()
        return out

    async def _fetch_binance_http(self, symbol, tf, tf_secs, since, now_ms, max_candles) -> list[list]:
        if httpx is None:
            return []
        sym = symbol.replace("/", "").upper()
        out: list[list] = []
        hosts = ["https://data-api.binance.vision", "https://api.binance.com"]
        async with httpx.AsyncClient(timeout=15) as client:
            for host in hosts:
                try:
                    cursor = since
                    out = []
                    while cursor < now_ms and len(out) < max_candles:
                        r = await client.get(f"{host}/api/v3/klines", params={
                            "symbol": sym, "interval": tf, "startTime": cursor, "limit": 1000})
                        r.raise_for_status()
                        batch = r.json()
                        if not batch:
                            break
                        out.extend([[b[0], float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])]
                                    for b in batch])
                        nxt = batch[-1][0] + tf_secs * 1000
                        if nxt <= cursor or len(batch) < 5:
                            break
                        cursor = nxt
                    if out:
                        return out
                except Exception as exc:
                    log.warning("HTTP %s falhou: %s", host, exc)
        return out


class MT5Connector(BaseConnector):
    """Lê o terminal MetaTrader 5 aberto no Windows (B3: WIN$, WDO$, ações)."""

    name = "mt5"
    TF_MAP_NAMES = {60: "TIMEFRAME_M1", 300: "TIMEFRAME_M5", 900: "TIMEFRAME_M15", 3600: "TIMEFRAME_H1"}

    def __init__(self) -> None:
        super().__init__()
        self.server_offset = 0  # segundos: horário do servidor MT5 - UTC real

    def symbols(self) -> list[str]:
        return list(B3_SYMBOLS)

    def _ensure(self) -> None:
        if mt5 is None:
            raise RuntimeError("pacote MetaTrader5 não instalado (só funciona no Windows)")
        if not mt5.initialize():
            err = mt5.last_error()
            raise RuntimeError(f"MetaTrader 5 não está aberto/logado ({err})")

    def _select(self, symbol: str) -> None:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"símbolo '{symbol}' não encontrado no MT5 (confira o nome na Observação de Mercado)")

    def _calc_offset(self, symbol: str) -> None:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None or not tick.time:
            self.server_offset = 0
            return
        raw = tick.time - time.time()
        # arredonda para o fuso mais próximo (múltiplos de 30 min)
        self.server_offset = int(round(raw / 1800.0) * 1800)
        if abs(raw - self.server_offset) > 900:  # mercado fechado: tick antigo; mantém fuso estimado
            self.server_offset = int(round(raw / 1800.0) * 1800) if abs(raw) < 14 * 3600 else 0

    async def start(self, symbol: str, on_tick: TickCallback) -> None:
        await asyncio.to_thread(self._ensure)
        await asyncio.to_thread(self._select, symbol)
        await asyncio.to_thread(self._calc_offset, symbol)
        self.running = True
        self.status = "conectado"
        self._task = asyncio.create_task(self._poll(symbol, on_tick))

    async def _poll(self, symbol: str, on_tick: TickCallback) -> None:
        last_msc = 0
        flag_buy = getattr(mt5, "TICK_FLAG_BUY", 32)
        flag_sell = getattr(mt5, "TICK_FLAG_SELL", 64)
        while self.running:
            try:
                tick = await asyncio.to_thread(mt5.symbol_info_tick, symbol)
                if tick is not None and tick.time_msc != last_msc:
                    last_msc = tick.time_msc
                    price = tick.last if tick.last else (tick.bid + tick.ask) / 2.0
                    if price:
                        vol = float(getattr(tick, "volume_real", 0.0) or tick.volume or 0.0)
                        side = "buy" if tick.flags & flag_buy else ("sell" if tick.flags & flag_sell else None)
                        ts = tick.time_msc / 1000.0 - self.server_offset
                        await on_tick(Tick(symbol, float(price), vol, ts, side))
                self.status = "conectado"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.status = "erro"
                self.last_error = str(exc)
                await asyncio.sleep(1.0)
            await asyncio.sleep(0.1)

    async def fetch_history(self, symbol: str, tf_seconds: int, seconds_back: int) -> pd.DataFrame:
        return await asyncio.to_thread(self._history_sync, symbol, tf_seconds, seconds_back)

    def _history_sync(self, symbol: str, tf_seconds: int, seconds_back: int) -> pd.DataFrame:
        self._ensure()
        self._select(symbol)
        self._calc_offset(symbol)
        if tf_seconds < 60:
            server_now = time.time() + self.server_offset
            dt_from = datetime.fromtimestamp(server_now - seconds_back, tz=timezone.utc)
            dt_to = datetime.fromtimestamp(server_now + 60, tz=timezone.utc)
            ticks = mt5.copy_ticks_range(symbol, dt_from, dt_to, mt5.COPY_TICKS_TRADE)
            if ticks is None or len(ticks) == 0:
                raise RuntimeError("MT5 não retornou ticks para o período")
            t = pd.DataFrame(ticks)
            t["price"] = np.where(t["last"] > 0, t["last"], (t["bid"] + t["ask"]) / 2)
            t["ts"] = t["time_msc"] / 1000.0 - self.server_offset
            t["time"] = (t["ts"] // tf_seconds * tf_seconds).astype("int64")
            vol = t["volume_real"] if "volume_real" in t else t["volume"]
            t["vol"] = vol.astype(float)
            fb, fs = getattr(mt5, "TICK_FLAG_BUY", 32), getattr(mt5, "TICK_FLAG_SELL", 64)
            t["bv"] = np.where(t["flags"] & fb, t["vol"], 0.0)
            t["sv"] = np.where(t["flags"] & fs, t["vol"], 0.0)
            g = t.groupby("time")
            df = pd.DataFrame({
                "open": g["price"].first(), "high": g["price"].max(), "low": g["price"].min(),
                "close": g["price"].last(), "volume": g["vol"].sum(), "buy_vol": g["bv"].sum(),
                "sell_vol": g["sv"].sum(),
            }).reset_index()
            return df
        base = tf_seconds if tf_seconds in self.TF_MAP_NAMES else 60
        tf_const = getattr(mt5, self.TF_MAP_NAMES[base])
        count = int(min(max(seconds_back // base, 50), 99000))
        rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, count)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"MT5 não retornou candles ({mt5.last_error()})")
        r = pd.DataFrame(rates)
        vol = r["real_volume"].astype(float) if r["real_volume"].sum() > 0 else r["tick_volume"].astype(float)
        df = pd.DataFrame({
            "time": (r["time"] - self.server_offset).astype("int64"), "open": r["open"].astype(float),
            "high": r["high"].astype(float), "low": r["low"].astype(float), "close": r["close"].astype(float),
            "volume": vol, "buy_vol": 0.0, "sell_vol": 0.0,
        })
        if base != tf_seconds:
            df = resample_ohlcv(df, tf_seconds)
        return df


class SimulatorConnector(BaseConnector):
    """Gerador de ticks com regimes (tendência/lateral/explosão). Usado como fallback e para treino."""

    name = "simulador"

    def __init__(self, start_prices: Optional[dict[str, float]] = None) -> None:
        super().__init__()
        self.start_prices = dict(start_prices or {})

    def symbols(self) -> list[str]:
        return list(CRYPTO_SYMBOLS) + list(B3_SYMBOLS)

    @staticmethod
    def _params(symbol: str) -> tuple[float, float, float]:
        if symbol in SIM_PARAMS:
            return SIM_PARAMS[symbol]
        spec = contract_spec(symbol)
        return 100.0, spec["tick"], 0.00015

    async def start(self, symbol: str, on_tick: TickCallback) -> None:
        self.running = True
        self.status = "simulando"
        self._task = asyncio.create_task(self._run(symbol, on_tick))

    async def _run(self, symbol: str, on_tick: TickCallback) -> None:
        base, tick_size, sigma = self._params(symbol)
        price = float(self.start_prices.get(symbol, base))
        rng = random.Random()
        drift = 0.0
        regime_left = 0.0
        vol_mult = 1.0
        last = time.time()
        while self.running:
            await asyncio.sleep(rng.uniform(0.08, 0.35))
            now = time.time()
            dt = max(now - last, 0.01)
            last = now
            regime_left -= dt
            if regime_left <= 0:  # troca de regime a cada 1–5 minutos
                regime_left = rng.uniform(60, 300)
                kind = rng.choices(["alta", "baixa", "lateral", "explosao"], [0.3, 0.3, 0.3, 0.1])[0]
                drift = {"alta": 0.6, "baixa": -0.6, "lateral": 0.0, "explosao": rng.choice([-1.5, 1.5])}[kind]
                vol_mult = {"alta": 1.0, "baixa": 1.1, "lateral": 0.7, "explosao": 2.2}[kind]
            shock = rng.gauss(0, 1)
            if rng.random() < 0.004:
                shock *= 6  # pequenos saltos raros
            ret = sigma * vol_mult * math.sqrt(dt) * shock + drift * sigma * dt * 0.8
            price = max(tick_size, price * (1 + ret))
            price = round(round(price / tick_size) * tick_size, 8)
            volume = round(rng.lognormvariate(0, 1.0) * (1 if "/" in symbol else 5), 6)
            side = "buy" if shock > 0 else "sell"
            await on_tick(Tick(symbol, price, volume, now, side))

    async def fetch_history(self, symbol: str, tf_seconds: int, seconds_back: int) -> pd.DataFrame:
        return self.synthetic_history(symbol, tf_seconds, seconds_back)

    def synthetic_history(self, symbol: str, tf_seconds: int, seconds_back: int,
                          end_price: Optional[float] = None) -> pd.DataFrame:
        base, tick_size, sigma = self._params(symbol)
        n = int(max(min(seconds_back // tf_seconds, 60000), 50))
        seed = zlib.crc32(f"{symbol}-{tf_seconds}-{int(time.time() // 3600)}".encode())
        rng = np.random.default_rng(seed)
        step_sigma = sigma * math.sqrt(tf_seconds)
        regime = np.repeat(rng.choice([-0.5, 0.0, 0.5, 0.0], size=n // 120 + 1), 120)[:n]
        vol_reg = np.repeat(rng.choice([0.7, 1.0, 1.0, 1.8], size=n // 90 + 1), 90)[:n]
        rets = rng.normal(0, step_sigma, n) * vol_reg + regime * step_sigma * 0.15
        closes = (end_price or self.start_prices.get(symbol, base)) * np.exp(np.cumsum(rets) - np.sum(rets))
        opens = np.concatenate([[closes[0] * (1 - rets[0])], closes[:-1]])
        spread = np.abs(rng.normal(0, step_sigma * 0.6, n)) * closes
        highs = np.maximum(opens, closes) + spread * rng.uniform(0.2, 1.0, n)
        lows = np.minimum(opens, closes) - spread * rng.uniform(0.2, 1.0, n)
        rnd = lambda a: np.round(np.round(a / tick_size) * tick_size, 8)  # noqa: E731
        end = int(time.time() // tf_seconds * tf_seconds) - tf_seconds
        times = end - (n - 1 - np.arange(n)) * tf_seconds
        vol = rng.lognormal(0, 0.8, n) * (1 if "/" in symbol else 50) * vol_reg
        buy = vol * np.clip(0.5 + (closes - opens) / (highs - lows + 1e-12) * 0.4, 0.05, 0.95)
        return pd.DataFrame({
            "time": times.astype("int64"), "open": rnd(opens), "high": rnd(highs), "low": rnd(lows),
            "close": rnd(closes), "volume": vol, "buy_vol": buy, "sell_vol": vol - buy,
        })


# ----------------------------------------------------------------------------------------------
# Gerenciador
# ----------------------------------------------------------------------------------------------
Listener = Callable[[Tick, dict, Optional[dict]], Awaitable[None]]


class MarketDataManager:
    """Ponto único de dados: escolhe o conector, agrega velas e faz o fallback para o simulador."""

    def __init__(self) -> None:
        self.source = "cripto"
        self.exchange = "binance"
        self.symbol = "BTC/USDT"
        self.tf_name = "15s"
        self.aggregator = CandleAggregator(TIMEFRAMES[self.tf_name])
        self.connector: Optional[BaseConnector] = None
        self.listeners: list[Listener] = []
        self.last_price: Optional[float] = None
        self.last_tick_ts = 0.0
        self.started_at = 0.0
        self.fallback = False
        self.fallback_reason = ""
        self.tick_count = 0
        self._watchdog: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self.on_status_change: Optional[Callable[[dict], Awaitable[None]]] = None

    @property
    def tf_seconds(self) -> int:
        return TIMEFRAMES[self.tf_name]

    def add_listener(self, fn: Listener) -> None:
        self.listeners.append(fn)

    def _make(self, source: str, exchange: str) -> BaseConnector:
        if source == "mt5":
            return MT5Connector()
        if source == "simulador":
            return SimulatorConnector()
        return CryptoConnector(exchange)

    async def start(self, source: Optional[str] = None, symbol: Optional[str] = None,
                    tf_name: Optional[str] = None, exchange: Optional[str] = None) -> dict:
        async with self._lock:
            await self._stop_unlocked()
            self.source = source if source in SOURCES else self.source
            self.symbol = (symbol or self.symbol).strip()
            self.tf_name = tf_name if tf_name in TIMEFRAMES else self.tf_name
            self.exchange = exchange or self.exchange
            self.aggregator = CandleAggregator(self.tf_seconds)
            self.fallback = False
            self.fallback_reason = ""
            self.tick_count = 0
            self.last_price = None
            seconds_back = self.tf_seconds * 700
            conn = self._make(self.source, self.exchange)
            try:
                df = await asyncio.wait_for(conn.fetch_history(self.symbol, self.tf_seconds, seconds_back), 45)
                self.aggregator.seed(df)
                self.last_price = self.aggregator.last_close()
                await conn.start(self.symbol, self._on_tick)
                self.connector = conn
            except Exception as exc:
                if self.source == "simulador":
                    raise
                await conn.stop()
                await self._go_fallback(f"{self.source}: {exc}")
            self.started_at = time.time()
            self.last_tick_ts = 0.0
            self._watchdog = asyncio.create_task(self._watch())
            return self.status()

    async def _go_fallback(self, reason: str) -> None:
        log.warning("Fonte indisponível -> simulador. Motivo: %s", reason)
        self.fallback = True
        self.fallback_reason = reason
        last = self.aggregator.last_close()
        sim = SimulatorConnector({self.symbol: last} if last else None)
        if not self.aggregator.candles:
            self.aggregator.seed(sim.synthetic_history(self.symbol, self.tf_seconds, self.tf_seconds * 700))
            last = self.aggregator.last_close()
            sim.start_prices[self.symbol] = last
        await sim.start(self.symbol, self._on_tick)
        self.connector = sim
        if self.on_status_change:
            await self.on_status_change(self.status())

    async def _watch(self) -> None:
        """Se a fonte real não mandar nenhum tick em 25 s, cai para o simulador."""
        try:
            await asyncio.sleep(25)
            if self.connector and self.connector.name != "simulador" and self.tick_count == 0:
                async with self._lock:
                    reason = self.connector.last_error or "nenhum tick recebido em 25 s"
                    await self.connector.stop()
                    await self._go_fallback(f"{self.source}: {reason}")
        except asyncio.CancelledError:
            pass

    async def _on_tick(self, tick: Tick) -> None:
        self.last_price = tick.price
        self.last_tick_ts = time.time()
        self.tick_count += 1
        candle, closed = self.aggregator.add_tick(tick)
        for fn in list(self.listeners):
            try:
                await fn(tick, candle, closed)
            except Exception:
                log.exception("erro em ouvinte de tick")

    async def _stop_unlocked(self) -> None:
        if self._watchdog and not self._watchdog.done():
            self._watchdog.cancel()
        self._watchdog = None
        if self.connector:
            await self.connector.stop()
        self.connector = None

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_unlocked()

    def status(self) -> dict:
        conn = self.connector
        return {
            "source": self.source,
            "exchange": self.exchange,
            "symbol": self.symbol,
            "timeframe": self.tf_name,
            "tf_seconds": self.tf_seconds,
            "connector": conn.name if conn else None,
            "status": conn.status if conn else "parado",
            "last_error": conn.last_error if conn else "",
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
            "last_price": self.last_price,
            "ticks": self.tick_count,
            "seconds_since_tick": round(time.time() - self.last_tick_ts, 1) if self.last_tick_ts else None,
            "spec": contract_spec(self.symbol),
            "mt5_available": mt5 is not None,
        }

    async def fetch_history(self, source: str, symbol: str, tf_seconds: int, seconds_back: int,
                            exchange: Optional[str] = None) -> tuple[pd.DataFrame, str]:
        """Histórico para o backtest. Retorna (df, origem_real) — cai no simulador se precisar."""
        conn = self._make(source if source in SOURCES else "cripto", exchange or self.exchange)
        try:
            df = await asyncio.wait_for(conn.fetch_history(symbol, tf_seconds, seconds_back), 180)
            if df is None or df.empty:
                raise RuntimeError("histórico vazio")
            return df, conn.name
        except Exception as exc:
            if source == "simulador":
                raise
            log.warning("histórico real indisponível (%s); usando dados sintéticos", exc)
            sim = SimulatorConnector()
            return sim.synthetic_history(symbol, tf_seconds, seconds_back), f"simulador (fallback: {exc})"
