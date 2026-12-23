"""
backtester.py — Simulação histórica dos 5 setups com as mesmas regras do Terminal Ao Vivo.

Regras da simulação (conservadoras, para não enganar):
  * o sinal nasce no FECHAMENTO da vela i e a entrada acontece na ABERTURA da vela i+1 (+ slippage);
  * uma posição por vez; tamanho calculado pelo risco (% do capital) até o stop;
  * se a mesma vela tocar stop e alvo, conta como STOP (pior caso);
  * gap além do stop/alvo sai no preço de abertura;
  * saída por tempo após N velas; taxas cobradas na entrada e na saída.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from analysis_engine import (SETUPS, SETUP_INFO, build_signal, compute_indicators, detect_patterns,
                             regime_at, setup_masks)
from market_data import contract_spec

SETUP_CODE = {"TRAP_VWAP": "TV", "PULLBACK_EMA": "PB", "EXAUSTAO_BB_RSI": "EX", "ABSORCAO_FLUXO": "AB", "INSIDE_BAR": "IB"}


@dataclass
class BacktestConfig:
    symbol: str = "BTC/USDT"
    setups: list[str] = field(default_factory=lambda: list(SETUPS))
    rr: float = 2.0
    initial_capital: float = 10000.0
    risk_pct: float = 1.0
    fee_pct: float = 0.04          # % do valor negociado, por lado
    slippage_pct: float = 0.01     # % do preço contra você na entrada e no stop
    max_bars_in_trade: int = 60
    min_score: float = 0.0
    warmup: int = 50
    use_weights: bool = False


def _f(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    return round(v, 6) if math.isfinite(v) else None


class Backtester:
    def __init__(self, weight_provider: Optional[Callable[[str, Optional[str]], float]] = None) -> None:
        self.weight_provider = weight_provider

    def run(self, df: pd.DataFrame, cfg: BacktestConfig) -> dict:
        if df is None or len(df) < cfg.warmup + 10:
            raise ValueError(f"histórico curto demais ({0 if df is None else len(df)} velas)")
        spec = contract_spec(cfg.symbol)
        mult, step, min_qty, tick = spec["multiplier"], spec["qty_step"], spec["min_qty"], spec["tick"]
        d = compute_indicators(df)
        pats = detect_patterns(d)
        masks = setup_masks(d, pats)
        setups = [s for s in cfg.setups if s in masks] or list(SETUPS)

        any_long = np.zeros(len(d), dtype=bool)
        any_short = np.zeros(len(d), dtype=bool)
        for s in setups:
            any_long |= masks[s][0].to_numpy()
            any_short |= masks[s][1].to_numpy()
        candidate = any_long | any_short

        o = d["open"].to_numpy()
        h = d["high"].to_numpy()
        l = d["low"].to_numpy()
        c = d["close"].to_numpy()
        times = d["time"].astype("int64").to_numpy()
        n = len(d)

        def wfun(setup, regime):
            if cfg.use_weights and self.weight_provider:
                try:
                    return float(self.weight_provider(setup, regime))
                except Exception:
                    return 1.0
            return 1.0

        equity = float(cfg.initial_capital)
        equity_curve = np.empty(n)
        trades: list[dict] = []
        markers: list[dict] = []
        pos: Optional[dict] = None
        slip = cfg.slippage_pct / 100.0
        fee = cfg.fee_pct / 100.0

        def close_pos(j: int, price: float, reason: str) -> None:
            nonlocal equity, pos
            p = pos
            sgn = 1 if p["direction"] == "buy" else -1
            gross = (price - p["entry"]) * sgn * p["qty"] * mult
            fees = p["fee_in"] + abs(price * p["qty"] * mult) * fee
            pnl = gross - fees
            equity += gross - abs(price * p["qty"] * mult) * fee  # fee de entrada já foi descontada
            r_mult = (price - p["entry"]) * sgn / p["risk"] if p["risk"] > 0 else 0.0
            trades.append({
                "setup": p["setup"], "direction": p["direction"], "entry_time": int(times[p["i"]]),
                "exit_time": int(times[j]), "entry": _f(p["entry"]), "exit": _f(price),
                "stop_loss": _f(p["sl"]), "take_profit": _f(p["tp"]), "qty": _f(p["qty"]),
                "pnl": _f(pnl), "pnl_r": _f(r_mult), "result": "gain" if pnl > 0 else "loss",
                "exit_reason": reason, "bars": int(j - p["i"]), "score": _f(p["score"]),
                "patterns": p["patterns"], "context": p["context"], "reason": p["reason"],
            })
            markers.append({"time": int(times[j]), "position": "aboveBar" if sgn > 0 else "belowBar",
                            "color": "#2fd27a" if pnl > 0 else "#ff5a6a", "shape": "circle",
                            "text": f"{pnl:+.0f}"})
            pos = None

        for j in range(n):
            # 1) gerencia posição aberta na vela j
            if pos is not None and j >= pos["i"]:
                sgn = 1 if pos["direction"] == "buy" else -1
                sl, tp = pos["sl"], pos["tp"]
                if sgn > 0:
                    hit_sl = l[j] <= sl
                    hit_tp = h[j] >= tp
                    if hit_sl:
                        px = min(o[j], sl) if j > pos["i"] else sl
                        close_pos(j, px * (1 - slip), "stop_loss")
                    elif hit_tp:
                        px = max(o[j], tp) if j > pos["i"] else tp
                        close_pos(j, px, "take_profit")
                else:
                    hit_sl = h[j] >= sl
                    hit_tp = l[j] <= tp
                    if hit_sl:
                        px = max(o[j], sl) if j > pos["i"] else sl
                        close_pos(j, px * (1 + slip), "stop_loss")
                    elif hit_tp:
                        px = min(o[j], tp) if j > pos["i"] else tp
                        close_pos(j, px, "take_profit")
                if pos is not None and j - pos["i"] >= cfg.max_bars_in_trade:
                    close_pos(j, c[j], "tempo")

            # 2) marcação a mercado
            if pos is not None:
                sgn = 1 if pos["direction"] == "buy" else -1
                equity_curve[j] = equity + (c[j] - pos["entry"]) * sgn * pos["qty"] * mult
            else:
                equity_curve[j] = equity

            # 3) novo sinal no fechamento da vela j -> entra na abertura de j+1
            if pos is None and j >= cfg.warmup and j < n - 1 and candidate[j] and equity > 0:
                best = None
                for s in setups:
                    for direction, m in (("buy", masks[s][0]), ("sell", masks[s][1])):
                        if bool(m.iat[j]):
                            sig = build_signal(d, j, s, direction, cfg.rr, pats, wfun(s, regime_at(d, j)), tick)
                            if sig and sig["score"] >= cfg.min_score and (best is None or sig["score"] > best["score"]):
                                best = sig
                if best is None:
                    continue
                sgn = 1 if best["direction"] == "buy" else -1
                entry = o[j + 1] * (1 + slip * sgn)
                sl, tp = best["stop_loss"], best["take_profit"]
                if (entry - sl) * sgn <= 0 or (tp - entry) * sgn <= 0:
                    continue  # gap invalidou o sinal
                risk = (entry - sl) * sgn
                risk_cash = equity * cfg.risk_pct / 100.0
                qty = risk_cash / (risk * mult)
                qty = math.floor(qty / step) * step
                if qty < min_qty:
                    if spec["kind"] == "futuro" and risk * mult * min_qty <= equity * 0.05:
                        qty = min_qty
                    else:
                        continue
                fee_in = abs(entry * qty * mult) * fee
                equity -= fee_in
                pos = {"i": j + 1, "direction": best["direction"], "entry": entry, "sl": sl, "tp": tp,
                       "qty": qty, "risk": risk, "fee_in": fee_in, "setup": best["setup"],
                       "score": best["score"], "patterns": best["patterns"], "context": best["context"],
                       "reason": best["reason"]}
                markers.append({"time": int(times[j + 1]), "position": "belowBar" if sgn > 0 else "aboveBar",
                                "color": "#3aa8ff" if sgn > 0 else "#ff2e45",
                                "shape": "arrowUp" if sgn > 0 else "arrowDown",
                                "text": SETUP_CODE.get(best["setup"], best["setup"][:2])})

        if pos is not None:
            close_pos(n - 1, c[-1], "fim_do_periodo")
            equity_curve[-1] = equity

        return {
            "metrics": self.metrics(trades, equity_curve, cfg.initial_capital),
            "by_setup": self.by_setup(trades),
            "trades": trades,
            "markers": sorted(markers, key=lambda m: m["time"]),
            "equity": self._downsample(times, equity_curve, 3000),
            "candles": [{"time": int(t), "open": _f(a), "high": _f(b), "low": _f(x), "close": _f(y)}
                        for t, a, b, x, y in zip(times, o, h, l, c)],
            "config": cfg.__dict__,
        }

    @staticmethod
    def _downsample(times: np.ndarray, eq: np.ndarray, max_points: int) -> list[dict]:
        n = len(eq)
        idx = np.arange(n) if n <= max_points else np.unique(np.linspace(0, n - 1, max_points).astype(int))
        return [{"time": int(times[i]), "value": round(float(eq[i]), 2)} for i in idx]

    @staticmethod
    def metrics(trades: list[dict], eq: np.ndarray, initial: float) -> dict:
        pnl = np.array([t["pnl"] for t in trades], dtype=float) if trades else np.array([])
        rs = np.array([t["pnl_r"] for t in trades], dtype=float) if trades else np.array([])
        wins = pnl[pnl > 0]
        losses = pnl[pnl <= 0]
        gp, gl = float(wins.sum()), float(-losses.sum())
        peak = np.maximum.accumulate(eq) if len(eq) else np.array([initial])
        dd = (eq - peak) if len(eq) else np.array([0.0])
        dd_pct = dd / np.where(peak == 0, 1, peak) * 100
        max_consec = cur = 0
        for v in pnl:
            cur = cur + 1 if v <= 0 else 0
            max_consec = max(max_consec, cur)
        final = float(eq[-1]) if len(eq) else initial
        sharpe = float(pnl.mean() / pnl.std() * math.sqrt(len(pnl))) if len(pnl) > 1 and pnl.std() > 0 else None
        return {
            "total_trades": int(len(pnl)),
            "wins": int(len(wins)),
            "losses": int(len(losses)),
            "win_rate": round(len(wins) / len(pnl) * 100, 2) if len(pnl) else 0.0,
            "profit_factor": round(gp / gl, 3) if gl > 0 else (None if gp == 0 else 999.0),
            "net_profit": round(float(pnl.sum()), 2),
            "final_equity": round(final, 2),
            "return_pct": round((final - initial) / initial * 100, 2) if initial else 0.0,
            "max_drawdown": round(float(-dd.min()), 2),
            "max_drawdown_pct": round(float(-dd_pct.min()), 2),
            "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
            "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
            "payoff": round(float(wins.mean() / -losses.mean()), 3) if len(wins) and len(losses) and losses.mean() < 0 else None,
            "expectancy": round(float(pnl.mean()), 2) if len(pnl) else 0.0,
            "avg_r": round(float(rs.mean()), 3) if len(rs) else 0.0,
            "largest_win": round(float(pnl.max()), 2) if len(pnl) else 0.0,
            "largest_loss": round(float(pnl.min()), 2) if len(pnl) else 0.0,
            "max_consecutive_losses": int(max_consec),
            "sharpe_trades": round(sharpe, 3) if sharpe is not None else None,
        }

    @staticmethod
    def by_setup(trades: list[dict]) -> list[dict]:
        out = []
        for s in SETUPS:
            ts = [t for t in trades if t["setup"] == s]
            if not ts:
                out.append({"setup": s, "nome": SETUP_INFO[s]["nome"], "trades": 0, "win_rate": 0.0,
                            "net": 0.0, "profit_factor": None, "avg_r": 0.0})
                continue
            p = np.array([t["pnl"] for t in ts])
            gp, gl = p[p > 0].sum(), -p[p <= 0].sum()
            out.append({
                "setup": s, "nome": SETUP_INFO[s]["nome"], "trades": len(ts),
                "win_rate": round(float((p > 0).mean() * 100), 1), "net": round(float(p.sum()), 2),
                "profit_factor": round(float(gp / gl), 2) if gl > 0 else (None if gp == 0 else 999.0),
                "avg_r": round(float(np.mean([t["pnl_r"] for t in ts])), 3),
            })
        return out
