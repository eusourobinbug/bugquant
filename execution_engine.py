"""
execution_engine.py — Edição educacional: SOMENTE paper trading (carteira virtual) e travas de risco.

Travas (valem para QUALQUER origem de ordem: manual, semi ou automática):
  * stop loss obrigatório (se não informado, é calculado pelo ATR; sem ATR a ordem é recusada);
  * take profit (informado ou calculado pela relação risco/retorno padrão);
  * limite de perda diária: ao atingir, zera tudo e BLOQUEIA novas ordens até o dia seguinte;
  * ordem recusada se a perda até o stop puder estourar o que resta do limite diário;
  * número máximo de ordens por dia, quantidade máxima, uma posição por ativo (sem pirâmide).

EDIÇÃO EDUCACIONAL (cópia pública do Robin Bug): a execução em conta real foi REMOVIDA.
Não há ponte para corretora, não se aceitam chaves de API e nenhuma ordem sai deste programa.
Sinais, backtests e resultados simulados NÃO são recomendação de investimento e NÃO prometem lucro.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

from market_data import contract_spec

log = logging.getLogger("execution")

LIVE_CONFIRM_PHRASE = ""  # sem conta real nesta edição educacional


def br(v: float, d: int = 2) -> str:
    """Formata número no padrão brasileiro (1.234,56)."""
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")

AlertFn = Callable[[str, str, str, Optional[dict]], Awaitable[None]]


@dataclass
class RiskConfig:
    initial_balance: float = 100000.0
    risk_per_trade_pct: float = 1.0
    max_daily_loss_pct: float = 3.0
    max_trades_per_day: int = 20
    max_qty: float = 0.0              # 0 = sem limite
    default_rr: float = 2.0
    default_stop_atr: float = 1.5
    fee_pct: float = 0.04             # por lado, % do valor negociado
    slippage_pct: float = 0.01
    mode: str = "manual"              # manual | semi | auto
    min_score_auto: float = 75.0
    alert_min_score: float = 65.0
    semi_timeout_s: int = 45
    broker: str = "paper"             # paper | ccxt | mt5
    live_enabled: bool = False
    allow_auto_live: bool = False
    ccxt_exchange: str = "binance"
    ccxt_sandbox: bool = True

    @classmethod
    def from_dict(cls, d: dict) -> "RiskConfig":
        base = cls()
        for k, v in (d or {}).items():
            if hasattr(base, k):
                cur = getattr(base, k)
                try:
                    if isinstance(cur, bool):
                        v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "sim", "on")
                    elif isinstance(cur, int):
                        v = int(float(v))
                    elif isinstance(cur, float):
                        v = float(v)
                    else:
                        v = str(v)
                except (TypeError, ValueError):
                    continue
                setattr(base, k, v)
        base.mode = base.mode if base.mode in ("manual", "semi", "auto") else "manual"
        base.broker = "paper"  # edição educacional: conta real desativada
        base.live_enabled = False
        base.allow_auto_live = False
        base.risk_per_trade_pct = max(0.01, min(base.risk_per_trade_pct, 10.0))
        base.max_daily_loss_pct = max(0.1, min(base.max_daily_loss_pct, 50.0))
        base.default_rr = max(0.5, min(base.default_rr, 10.0))
        return base


@dataclass
class Position:
    id: str
    symbol: str
    side: str            # buy | sell
    qty: float
    entry: float
    stop_loss: float
    take_profit: float
    opened_at: float
    origin: str
    setup: Optional[str]
    multiplier: float
    fee_in: float
    trade_id: Optional[int] = None
    score: Optional[float] = None
    broker: str = "paper"
    broker_ref: Optional[str] = None
    last_price: float = 0.0
    unrealized: float = 0.0

    @property
    def sgn(self) -> int:
        return 1 if self.side == "buy" else -1


# ----------------------------------------------------------------------------------------------
# Conta real: REMOVIDA nesta edição educacional. Nenhuma ponte para corretora existe aqui;
# ccxt/MetaTrader5, quando usados, servem apenas para LER cotações públicas (market_data.py).
# ----------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------
# Motor de execução
# ----------------------------------------------------------------------------------------------
class ExecutionEngine:
    def __init__(self, memory, config_path: Path, alert: Optional[AlertFn] = None) -> None:
        self.memory = memory
        self.config_path = config_path
        self.alert = alert
        self.cfg = self._load_config()
        self.balance = self.cfg.initial_balance
        self.positions: dict[str, Position] = {}
        self.history: list[dict] = []
        self.pending: dict[str, dict] = {}
        self.day = time.strftime("%Y-%m-%d")
        self.day_start_equity = self.balance
        self.realized_today = 0.0
        self.trades_today = 0
        self.locked = False
        self.lock_reason = ""
        self.bridge = None  # sem ponte para corretora (educacional)
        self.live_confirmed = False
        self.keys: dict[str, str] = {}  # edição educacional não aceita chaves de API
        self.source_name = "simulador"
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ config
    def _load_config(self) -> RiskConfig:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8")).get("risk", {})
        except Exception:
            data = {}
        cfg = RiskConfig.from_dict(data)
        cfg.live_enabled = False  # nunca volta ligado sozinho ao reiniciar
        return cfg

    def save_config(self) -> None:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        risk = asdict(self.cfg)
        risk["live_enabled"] = False
        data["risk"] = risk
        self.config_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def update_config(self, changes: dict) -> RiskConfig:
        merged = asdict(self.cfg)
        merged.update({k: v for k, v in changes.items() if k not in ("live_enabled",)})
        new = RiskConfig.from_dict(merged)
        new.live_enabled = False
        if new.initial_balance != self.cfg.initial_balance and not self.positions and not self.history:
            self.balance = new.initial_balance
            self.day_start_equity = self.balance
        self.cfg = new
        if new.broker == "paper":
            self.disable_live()
        self.save_config()
        return self.cfg

    def set_keys(self, api_key: str, secret: str) -> None:
        raise ValueError("edição educacional: o BugQuant não aceita chaves de API nem opera conta real")

    def enable_live(self, phrase: str) -> dict:
        raise ValueError("edição educacional: conta real desativada — somente paper trading (dinheiro fictício)")

    def disable_live(self) -> None:
        self.cfg.live_enabled = False
        self.live_confirmed = False
        self.bridge = None

    @property
    def is_live(self) -> bool:
        return False  # edição educacional: nunca opera conta real

    # ------------------------------------------------------------------ helpers
    async def _alert(self, level: str, title: str, msg: str, data: Optional[dict] = None) -> None:
        if self.alert:
            await self.alert(level, title, msg, data)

    def _roll_day(self) -> None:
        today = time.strftime("%Y-%m-%d")
        if today != self.day:
            self.day = today
            self.day_start_equity = self.equity()
            self.realized_today = 0.0
            self.trades_today = 0
            if self.locked and self.lock_reason.startswith("limite diário"):
                self.locked = False
                self.lock_reason = ""

    def unrealized(self) -> float:
        return sum(p.unrealized for p in self.positions.values())

    def equity(self) -> float:
        return self.balance + self.unrealized()

    def daily_loss_limit(self) -> float:
        return self.day_start_equity * self.cfg.max_daily_loss_pct / 100.0

    def daily_pnl(self) -> float:
        return self.equity() - self.day_start_equity

    def state(self) -> dict:
        self._roll_day()
        lim = self.daily_loss_limit()
        return {
            "balance": round(self.balance, 2),
            "equity": round(self.equity(), 2),
            "unrealized": round(self.unrealized(), 2),
            "realized_today": round(self.realized_today, 2),
            "daily_pnl": round(self.daily_pnl(), 2),
            "daily_loss_limit": round(lim, 2),
            "daily_loss_used_pct": round(max(0.0, -self.daily_pnl()) / lim * 100, 1) if lim else 0.0,
            "trades_today": self.trades_today,
            "locked": self.locked,
            "lock_reason": self.lock_reason,
            "positions": [self._pos_dict(p) for p in self.positions.values()],
            "pending": [self._pending_dict(p) for p in self.pending.values()],
            "history": self.history[-60:][::-1],
            "config": asdict(self.cfg),
            "live": self.is_live,
            "broker": self.bridge.name if self.bridge else "paper",
            "keys_set": bool(self.keys.get("api_key")),
            "confirm_phrase": LIVE_CONFIRM_PHRASE,
        }

    @staticmethod
    def _pos_dict(p: Position) -> dict:
        d = asdict(p)
        d["unrealized"] = round(p.unrealized, 2)
        return d

    @staticmethod
    def _pending_dict(p: dict) -> dict:
        return {"id": p["id"], "signal": p["signal"], "symbol": p["symbol"], "expires_at": p["expires_at"],
                "seconds_left": max(0, int(p["expires_at"] - time.time()))}

    @staticmethod
    def _round_step(qty: float, step: float) -> float:
        if step <= 0:
            return qty
        return round(math.floor(qty / step + 1e-9) * step, 8)

    # ------------------------------------------------------------------ ordens
    async def submit_market(self, symbol: str, side: str, price: Optional[float], *, qty: Optional[float] = None,
                            stop_loss: Optional[float] = None, take_profit: Optional[float] = None,
                            atr: Optional[float] = None, origin: str = "manual",
                            signal: Optional[dict] = None) -> dict:
        async with self._lock:
            self._roll_day()
            side = side.lower()
            if side not in ("buy", "sell"):
                return {"ok": False, "msg": "lado inválido"}
            if price is None or price <= 0:
                return {"ok": False, "msg": "sem preço de mercado ainda — aguarde os primeiros ticks"}
            if self.locked:
                return {"ok": False, "msg": f"Ordens bloqueadas: {self.lock_reason}"}
            if self.trades_today >= self.cfg.max_trades_per_day:
                return {"ok": False, "msg": f"limite de {self.cfg.max_trades_per_day} ordens/dia atingido"}
            if symbol in self.positions:
                return {"ok": False, "msg": "já existe posição neste ativo — zere antes de entrar de novo"}
            if origin == "auto" and self.is_live and not self.cfg.allow_auto_live:
                return {"ok": False, "msg": "modo automático em conta real não autorizado nas configurações"}

            spec = contract_spec(symbol)
            mult, step, min_qty = spec["multiplier"], spec["qty_step"], spec["min_qty"]
            sgn = 1 if side == "buy" else -1
            slip = self.cfg.slippage_pct / 100.0
            fill = price * (1 + slip * sgn) if not self.is_live else price

            # stop obrigatório
            if stop_loss is None or stop_loss <= 0:
                if not atr or atr <= 0:
                    return {"ok": False, "msg": "Stop Loss obrigatório (informe o stop ou aguarde o ATR)"}
                stop_loss = fill - sgn * atr * self.cfg.default_stop_atr
            if (fill - stop_loss) * sgn <= 0:
                return {"ok": False, "msg": "Stop Loss do lado errado do preço"}
            risk_pts = (fill - stop_loss) * sgn
            if take_profit is None or take_profit <= 0:
                take_profit = fill + sgn * risk_pts * self.cfg.default_rr
            if (take_profit - fill) * sgn <= 0:
                return {"ok": False, "msg": "Take Profit do lado errado do preço"}

            # dimensionamento pelo risco
            risk_cash_budget = self.equity() * self.cfg.risk_per_trade_pct / 100.0
            auto_qty = qty is None or qty <= 0
            if auto_qty:
                qty = risk_cash_budget / (risk_pts * mult)
                if spec["kind"] != "futuro":  # sem alavancagem: não passa do saldo disponível
                    qty = min(qty, self.equity() * 0.98 / (fill * mult))
            qty = self._round_step(qty, step)
            if self.cfg.max_qty > 0:
                qty = min(qty, self.cfg.max_qty)
            if qty < min_qty:
                return {"ok": False, "msg": f"quantidade abaixo do mínimo ({min_qty}); o stop está largo demais "
                                           f"para o risco por operação configurado"}
            loss_at_stop = risk_pts * qty * mult + 2 * fill * qty * mult * self.cfg.fee_pct / 100.0
            remaining = self.daily_loss_limit() + min(0.0, self.daily_pnl())
            if loss_at_stop > remaining:
                return {"ok": False, "msg": f"trava: perda até o stop ({br(loss_at_stop)}) ultrapassa o que resta "
                                           f"do limite diário ({br(remaining)})"}
            notional = fill * qty * mult
            if not self.is_live and spec["kind"] != "futuro" and notional > self.equity() * 1.0001:
                return {"ok": False, "msg": "saldo insuficiente para essa quantidade (sem alavancagem no paper)"}

            broker_ref = None
            if self.is_live:
                try:
                    res = await asyncio.to_thread(self.bridge.market_order, symbol, side, qty, stop_loss, take_profit)
                    fill = res.get("price") or fill
                    qty = res.get("qty") or qty
                    broker_ref = res.get("ref")
                except Exception as exc:
                    await self._alert("critical", "Ordem real recusada", str(exc))
                    return {"ok": False, "msg": f"corretora recusou: {exc}"}

            fee_in = notional * self.cfg.fee_pct / 100.0
            self.balance -= fee_in
            ctx = (signal or {}).get("context") or {}
            trade_id = self.memory.open_trade(
                symbol=symbol, source=self.source_name, mode="real" if self.is_live else "paper", origin=origin,
                setup=(signal or {}).get("setup"), direction=side, entry=fill, stop_loss=stop_loss,
                take_profit=take_profit, qty=qty, score=(signal or {}).get("score"),
                patterns=(signal or {}).get("patterns"), context=ctx)
            pos = Position(id=uuid.uuid4().hex[:10], symbol=symbol, side=side, qty=qty, entry=fill,
                           stop_loss=float(stop_loss), take_profit=float(take_profit), opened_at=time.time(),
                           origin=origin, setup=(signal or {}).get("setup"), multiplier=mult, fee_in=fee_in,
                           trade_id=trade_id, score=(signal or {}).get("score"),
                           broker=self.bridge.name if self.is_live else "paper", broker_ref=broker_ref,
                           last_price=price)
            self.positions[symbol] = pos
            self.trades_today += 1
            return {"ok": True, "msg": f"{'COMPRA' if side == 'buy' else 'VENDA'} {qty:g} {symbol} @ {br(fill)}",
                    "position": self._pos_dict(pos)}

    async def close_position(self, symbol: str, price: Optional[float], reason: str = "manual") -> dict:
        async with self._lock:
            return await self._close_unlocked(symbol, price, reason)

    async def _close_unlocked(self, symbol: str, price: Optional[float], reason: str) -> dict:
        pos = self.positions.get(symbol)
        if not pos:
            return {"ok": False, "msg": "sem posição aberta neste ativo"}
        px = price or pos.last_price
        if pos.broker != "paper" and self.bridge:
            try:
                res = await asyncio.to_thread(self.bridge.close_position, pos)
                px = res.get("price") or px
            except Exception as exc:
                await self._alert("critical", "Falha ao zerar na corretora", str(exc))
                return {"ok": False, "msg": f"corretora recusou a zeragem: {exc} — ZERE MANUALMENTE NA PLATAFORMA"}
        elif reason == "stop_loss":
            px = px * (1 - pos.sgn * self.cfg.slippage_pct / 100.0)
        gross = (px - pos.entry) * pos.sgn * pos.qty * pos.multiplier
        fee_out = abs(px * pos.qty * pos.multiplier) * self.cfg.fee_pct / 100.0
        self.balance += gross - fee_out
        pnl = gross - fee_out - pos.fee_in
        risk = abs(pos.entry - pos.stop_loss) or 1e-12
        pnl_r = (px - pos.entry) * pos.sgn / risk
        self.realized_today += pnl
        del self.positions[symbol]
        if pos.trade_id:
            self.memory.close_trade(pos.trade_id, exit_price=px, pnl=pnl, pnl_r=pnl_r,
                                    fees=pos.fee_in + fee_out, exit_reason=reason)
        rec = {"symbol": symbol, "side": pos.side, "qty": pos.qty, "entry": pos.entry, "exit": round(px, 8),
               "pnl": round(pnl, 2), "pnl_r": round(pnl_r, 2), "reason": reason, "setup": pos.setup,
               "origin": pos.origin, "opened_at": pos.opened_at, "closed_at": time.time(), "broker": pos.broker}
        self.history.append(rec)
        self.history = self.history[-500:]
        return {"ok": True, "msg": f"Posição zerada ({reason}) · resultado {'+' if pnl > 0 else ''}{br(pnl)}", "trade": rec}

    async def panic(self, prices: dict[str, float]) -> dict:
        async with self._lock:
            self.pending.clear()
            results = []
            for sym in list(self.positions.keys()):
                results.append(await self._close_unlocked(sym, prices.get(sym), "panico"))
        await self._alert("critical", "BOTÃO DE PÂNICO", f"{len(results)} posição(ões) zerada(s) e pendências canceladas")
        return {"ok": True, "closed": results}

    def unlock(self) -> None:
        self.locked = False
        self.lock_reason = ""

    # ------------------------------------------------------------------ eventos de mercado
    async def on_price(self, symbol: str, price: float) -> list[dict]:
        events = []
        pos = self.positions.get(symbol)
        if pos:
            pos.last_price = price
            pos.unrealized = (price - pos.entry) * pos.sgn * pos.qty * pos.multiplier
            hit = None
            if pos.sgn > 0:
                if price <= pos.stop_loss:
                    hit = "stop_loss"
                elif price >= pos.take_profit:
                    hit = "take_profit"
            else:
                if price >= pos.stop_loss:
                    hit = "stop_loss"
                elif price <= pos.take_profit:
                    hit = "take_profit"
            if hit:
                px = pos.stop_loss if hit == "stop_loss" else pos.take_profit
                res = await self.close_position(symbol, px if pos.broker == "paper" else price, hit)
                if res.get("ok"):
                    title = "STOP LOSS atingido" if hit == "stop_loss" else "TAKE PROFIT atingido"
                    await self._alert("critical", title, res["msg"], res.get("trade"))
                    events.append(res)
        # limite diário
        self._roll_day()
        if not self.locked and self.daily_pnl() <= -self.daily_loss_limit():
            self.locked = True
            self.lock_reason = f"limite diário de perda ({self.cfg.max_daily_loss_pct:g}%) atingido"
            async with self._lock:
                for sym in list(self.positions.keys()):
                    await self._close_unlocked(sym, price if sym == symbol else None, "limite_diario")
                self.pending.clear()
            await self._alert("critical", "LIMITE DIÁRIO ATINGIDO",
                              "Posições zeradas e novas ordens bloqueadas até amanhã.")
        # expira confirmações pendentes
        now = time.time()
        for pid in [k for k, p in self.pending.items() if p["expires_at"] < now]:
            self.pending.pop(pid, None)
        return events

    async def on_signal(self, signal: dict, symbol: str, price: float, atr: Optional[float]) -> Optional[dict]:
        mode = self.cfg.mode
        if mode == "manual" or self.locked:
            return None
        if mode == "semi":
            if symbol in self.positions or signal["score"] < self.cfg.alert_min_score:
                return None
            pid = uuid.uuid4().hex[:8]
            self.pending[pid] = {"id": pid, "signal": signal, "symbol": symbol,
                                 "expires_at": time.time() + self.cfg.semi_timeout_s}
            return {"pending": self._pending_dict(self.pending[pid])}
        if mode == "auto" and signal["score"] >= self.cfg.min_score_auto:
            res = await self.submit_market(symbol, signal["direction"], price, stop_loss=signal["stop_loss"],
                                           take_profit=signal["take_profit"], atr=atr, origin="auto", signal=signal)
            return {"order": res}
        return None

    async def confirm_pending(self, pid: str, price: Optional[float], atr: Optional[float]) -> dict:
        p = self.pending.pop(pid, None)
        if not p:
            return {"ok": False, "msg": "confirmação expirada ou inexistente"}
        sig = p["signal"]
        if price is not None:  # se o preço já passou do stop/alvo, não entra
            sgn = 1 if sig["direction"] == "buy" else -1
            if (price - sig["stop_loss"]) * sgn <= 0 or (sig["take_profit"] - price) * sgn <= 0:
                return {"ok": False, "msg": "o preço já passou do stop/alvo do sinal — entrada cancelada"}
        return await self.submit_market(p["symbol"], sig["direction"], price, stop_loss=sig["stop_loss"],
                                        take_profit=sig["take_profit"], atr=atr, origin="semi", signal=sig)

    def reject_pending(self, pid: str) -> bool:
        return self.pending.pop(pid, None) is not None

    def reset_paper(self) -> None:
        if self.is_live:
            raise ValueError("desligue o modo real antes de reiniciar a carteira")
        self.positions.clear()
        self.pending.clear()
        self.history.clear()
        self.balance = self.cfg.initial_balance
        self.day_start_equity = self.balance
        self.realized_today = 0.0
        self.trades_today = 0
        self.unlock()
