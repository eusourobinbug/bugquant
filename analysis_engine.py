"""
analysis_engine.py — Indicadores técnicos, padrões de Price Action e os 5 setups institucionais.

Tudo vetorizado com pandas/numpy. Os mesmos cálculos alimentam:
  * o Terminal Ao Vivo (analisa a última vela FECHADA, sem repintar);
  * o Backtester (máscaras booleanas sobre todo o histórico);
  * o Cérebro (contexto técnico salvo em cada trade para o aprendizado adaptativo).

Setups: TRAP_VWAP, PULLBACK_EMA, EXAUSTAO_BB_RSI, ABSORCAO_FLUXO, INSIDE_BAR.
Cada sinal traz direção, entrada, stop loss, take profit, motivo técnico, padrões, contexto e score.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

import numpy as np
import pandas as pd

EPS = 1e-12

SETUPS = ["TRAP_VWAP", "PULLBACK_EMA", "EXAUSTAO_BB_RSI", "ABSORCAO_FLUXO", "INSIDE_BAR"]

SETUP_INFO: dict[str, dict] = {
    "TRAP_VWAP": {
        "nome": "Armadilha na VWAP",
        "descricao": "Preço fura a VWAP, prende quem entrou no rompimento e fecha de volta do outro lado "
                     "com pavio de rejeição (bull/bear trap).",
        "base": 62,
        "busca": "armadilha falso rompimento VWAP preço médio ponderado por volume rejeição pavio stop hunt",
    },
    "PULLBACK_EMA": {
        "nome": "Pullback na EMA 21",
        "descricao": "Tendência alinhada (EMA 9 > EMA 21 > EMA 200 ou o inverso) e correção que toca a EMA 21 "
                     "e volta a favor da tendência.",
        "base": 64,
        "busca": "pullback média móvel exponencial tendência correção continuação reteste suporte dinâmico",
    },
    "EXAUSTAO_BB_RSI": {
        "nome": "Exaustão Bollinger + RSI",
        "descricao": "Preço fora da Banda de Bollinger com RSI em extremo (sobrevendido/sobrecomprado) e vela "
                     "de reversão: aposta no retorno à média.",
        "base": 58,
        "busca": "exaustão bandas de bollinger RSI sobrevendido sobrecomprado reversão à média divergência",
    },
    "ABSORCAO_FLUXO": {
        "nome": "Absorção de Fluxo",
        "descricao": "Volume muito acima da média em uma extremidade, com agressão forte de um lado e o preço "
                     "sem avançar: o outro lado está absorvendo (tape reading).",
        "base": 60,
        "busca": "absorção fluxo de ordens tape reading agressão volume times and trades lote escondido",
    },
    "INSIDE_BAR": {
        "nome": "Inside Bar (rompimento)",
        "descricao": "Vela de compressão totalmente dentro da vela-mãe, seguida de rompimento da máxima/mínima "
                     "da mãe a favor da tendência.",
        "base": 60,
        "busca": "inside bar barra interna vela mãe compressão rompimento volatilidade price action",
    },
}

PATTERNS: dict[str, dict] = {
    "martelo": {"nome": "Martelo", "bias": 1},
    "estrela_cadente": {"nome": "Estrela Cadente", "bias": -1},
    "engolfo_alta": {"nome": "Engolfo de Alta", "bias": 1},
    "engolfo_baixa": {"nome": "Engolfo de Baixa", "bias": -1},
    "doji": {"nome": "Doji", "bias": 0},
    "pin_bar_alta": {"nome": "Pin Bar de Alta", "bias": 1},
    "pin_bar_baixa": {"nome": "Pin Bar de Baixa", "bias": -1},
    "rompimento_volume_alta": {"nome": "Rompimento de Volume (alta)", "bias": 1},
    "rompimento_volume_baixa": {"nome": "Rompimento de Volume (baixa)", "bias": -1},
}


def local_utc_offset() -> int:
    return int(time.localtime().tm_gmtoff)


# ----------------------------------------------------------------------------------------------
# Indicadores
# ----------------------------------------------------------------------------------------------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=1).mean()


def compute_indicators(df: pd.DataFrame, tz_offset: Optional[int] = None) -> pd.DataFrame:
    """Recebe velas (time, open, high, low, close, volume[, buy_vol, sell_vol]) e devolve com indicadores."""
    d = df.copy().reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        d[col] = d[col].astype(float)
    for col in ("buy_vol", "sell_vol"):
        if col not in d.columns:
            d[col] = 0.0
        d[col] = d[col].fillna(0.0).astype(float)
    o, h, l, c, v = d["open"], d["high"], d["low"], d["close"], d["volume"]
    tz = local_utc_offset() if tz_offset is None else tz_offset

    d["ema9"] = ema(c, 9)
    d["ema21"] = ema(c, 21)
    d["ema200"] = ema(c, 200)

    # VWAP com reinício diário (dia local)
    tp = (h + l + c) / 3.0
    day = (d["time"].astype("int64") + tz) // 86400
    vol_eff = v.where(v > 0, 0.0)
    if float(vol_eff.sum()) <= 0:
        vol_eff = pd.Series(1.0, index=d.index)
    cum_pv = (tp * vol_eff).groupby(day).cumsum()
    cum_v = vol_eff.groupby(day).cumsum()
    d["vwap"] = (cum_pv / cum_v.replace(0, np.nan)).fillna(tp)

    # RSI (Wilder)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / (loss + EPS)
    d["rsi"] = (100 - 100 / (1 + rs)).fillna(50.0)

    # MACD 12/26/9
    macd = ema(c, 12) - ema(c, 26)
    d["macd"] = macd
    d["macd_signal"] = ema(macd, 9)
    d["macd_hist"] = macd - d["macd_signal"]

    # ATR (Wilder)
    prev_c = c.shift(1).fillna(c)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=1).mean()
    d["atr_pct"] = d["atr"] / c.replace(0, np.nan) * 100

    # Bandas de Bollinger 20/2
    mid = c.rolling(20, min_periods=5).mean()
    std = c.rolling(20, min_periods=5).std(ddof=0)
    d["bb_mid"] = mid
    d["bb_up"] = mid + 2 * std
    d["bb_low"] = mid - 2 * std
    d["bb_width"] = (d["bb_up"] - d["bb_low"]) / (mid + EPS)

    # Volume, fluxo e anatomia da vela
    d["vol_sma"] = v.rolling(20, min_periods=5).mean()
    d["vol_ratio"] = (v / (d["vol_sma"] + EPS)).fillna(1.0)
    rng = (h - l)
    has_flow = (d["buy_vol"] + d["sell_vol"]) > 0
    proxy = v * (c - o) / (rng + EPS)
    d["delta"] = np.where(has_flow, d["buy_vol"] - d["sell_vol"], proxy)
    d["delta_ratio"] = d["delta"] / (v + EPS)
    d["body"] = (c - o).abs()
    d["range"] = rng
    d["upper_wick"] = h - np.maximum(o, c)
    d["lower_wick"] = np.minimum(o, c) - l
    d["close_pos"] = ((c - l) / (rng + EPS)).clip(0, 1)
    d["ema21_slope"] = (d["ema21"].diff(5) / (d["atr"] * 5 + EPS)).fillna(0.0)
    d["atr_pct_med"] = d["atr_pct"].rolling(100, min_periods=10).median()
    return d


def market_regime_series(d: pd.DataFrame) -> pd.Series:
    up = (d["ema21"] > d["ema200"]) & (d["ema21_slope"] > 0.05)
    down = (d["ema21"] < d["ema200"]) & (d["ema21_slope"] < -0.05)
    reg = np.where(up, "tendencia_alta", np.where(down, "tendencia_baixa", "lateral"))
    return pd.Series(reg, index=d.index)


def regime_at(d: pd.DataFrame, i: int) -> str:
    r = d.iloc[i]
    if r["ema21"] > r["ema200"] and r["ema21_slope"] > 0.05:
        return "tendencia_alta"
    if r["ema21"] < r["ema200"] and r["ema21_slope"] < -0.05:
        return "tendencia_baixa"
    return "lateral"


# ----------------------------------------------------------------------------------------------
# Padrões de Price Action
# ----------------------------------------------------------------------------------------------
def detect_patterns(d: pd.DataFrame) -> dict[str, pd.Series]:
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    body, rng, uw, lw = d["body"], d["range"], d["upper_wick"], d["lower_wick"]
    atr = d["atr"]
    meaningful = rng >= 0.3 * atr  # ignora velas minúsculas (ruído)
    po, pc = o.shift(1), c.shift(1)
    pbody = (pc - po).abs()
    prior_high = h.rolling(20, min_periods=5).max().shift(1)
    prior_low = l.rolling(20, min_periods=5).min().shift(1)
    bull, bear = c > o, c < o

    pats = {
        "martelo": meaningful & (lw >= 2 * body) & (uw <= 0.35 * rng) & (body > 0.05 * rng),
        "estrela_cadente": meaningful & (uw >= 2 * body) & (lw <= 0.35 * rng) & (body > 0.05 * rng),
        "engolfo_alta": meaningful & bull & (pc < po) & (o <= pc) & (c >= po) & (body > pbody),
        "engolfo_baixa": meaningful & bear & (pc > po) & (o >= pc) & (c <= po) & (body > pbody),
        "doji": meaningful & (body <= 0.1 * rng),
        "pin_bar_alta": meaningful & (lw >= 0.66 * rng) & (rng >= 0.8 * atr),
        "pin_bar_baixa": meaningful & (uw >= 0.66 * rng) & (rng >= 0.8 * atr),
        "rompimento_volume_alta": (d["vol_ratio"] >= 2.0) & (c > prior_high) & bull,
        "rompimento_volume_baixa": (d["vol_ratio"] >= 2.0) & (c < prior_low) & bear,
    }
    return {k: v.fillna(False).astype(bool) for k, v in pats.items()}


def patterns_at(pats: dict[str, pd.Series], i: int) -> list[str]:
    return [k for k, s in pats.items() if bool(s.iloc[i])]


# ----------------------------------------------------------------------------------------------
# Os 5 setups institucionais (máscaras vetorizadas)
# ----------------------------------------------------------------------------------------------
def setup_masks(d: pd.DataFrame, pats: Optional[dict[str, pd.Series]] = None) -> dict[str, tuple[pd.Series, pd.Series]]:
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    atr, vwap = d["atr"], d["vwap"]
    body, lw, uw, rng = d["body"], d["lower_wick"], d["upper_wick"], d["range"]
    ema9, ema21, ema200 = d["ema9"], d["ema21"], d["ema200"]
    rsi = d["rsi"]
    valid = atr > 0
    masks: dict[str, tuple[pd.Series, pd.Series]] = {}

    # 1) TRAP_VWAP — fura a VWAP e fecha de volta com rejeição
    pc = c.shift(1)
    trap_long = valid & (l < vwap - 0.1 * atr) & (c > vwap) & (pc > vwap - 0.5 * atr) & \
        (lw >= 1.2 * body) & (d["close_pos"] >= 0.55)
    trap_short = valid & (h > vwap + 0.1 * atr) & (c < vwap) & (pc < vwap + 0.5 * atr) & \
        (uw >= 1.2 * body) & (d["close_pos"] <= 0.45)
    masks["TRAP_VWAP"] = (trap_long, trap_short)

    # 2) PULLBACK_EMA — tendência alinhada, toca a EMA21 e volta
    up = (ema9 > ema21) & (ema21 > ema200) & (d["ema21_slope"] > 0)
    dn = (ema9 < ema21) & (ema21 < ema200) & (d["ema21_slope"] < 0)
    pb_long = valid & up & (l <= ema21 + 0.15 * atr) & (c > ema21) & (c > o) & (rsi > 40) & (rsi < 70)
    pb_short = valid & dn & (h >= ema21 - 0.15 * atr) & (c < ema21) & (c < o) & (rsi < 60) & (rsi > 30)
    masks["PULLBACK_EMA"] = (pb_long, pb_short)

    # 3) EXAUSTAO_BB_RSI — fora da banda + RSI extremo + vela de reversão
    ex_long = valid & (l < d["bb_low"]) & (rsi < 32) & (c > o) & (d["close_pos"] >= 0.5)
    ex_short = valid & (h > d["bb_up"]) & (rsi > 68) & (c < o) & (d["close_pos"] <= 0.5)
    masks["EXAUSTAO_BB_RSI"] = (ex_long, ex_short)

    # 4) ABSORCAO_FLUXO — volume alto numa extremidade, agressão contrária sem deslocar o preço
    at_low = l <= l.rolling(20, min_periods=5).min() + 0.2 * atr
    at_high = h >= h.rolling(20, min_periods=5).max() - 0.2 * atr
    heavy = d["vol_ratio"] >= 1.8
    small_move = rng <= 1.2 * atr
    ab_long = valid & heavy & at_low & small_move & (d["delta_ratio"] <= -0.15) & (d["close_pos"] >= 0.45)
    ab_short = valid & heavy & at_high & small_move & (d["delta_ratio"] >= 0.15) & (d["close_pos"] <= 0.55)
    # sem fluxo real (sem lado do agressor), usa pavio como proxy de absorção
    no_flow = (d["buy_vol"] + d["sell_vol"]) <= 0
    ab_long = ab_long | (valid & no_flow & heavy & at_low & small_move & (lw >= 0.5 * rng))
    ab_short = ab_short | (valid & no_flow & heavy & at_high & small_move & (uw >= 0.5 * rng))
    masks["ABSORCAO_FLUXO"] = (ab_long, ab_short)

    # 5) INSIDE_BAR — vela i-1 dentro da mãe (i-2) e vela i rompe a mãe
    mh, ml = h.shift(2), l.shift(2)
    inside = (h.shift(1) <= mh) & (l.shift(1) >= ml) & ((mh - ml) > 0)
    ib_long = valid & inside & (c > mh) & (ema21 >= ema200 * 0.999)
    ib_short = valid & inside & (c < ml) & (ema21 <= ema200 * 1.001)
    masks["INSIDE_BAR"] = (ib_long, ib_short)

    return {k: (a.fillna(False).astype(bool), b.fillna(False).astype(bool)) for k, (a, b) in masks.items()}


def _round_tick(x: float, tick: Optional[float]) -> float:
    if not tick or tick <= 0:
        return float(x)
    return round(round(x / tick) * tick, 8)


def build_signal(d: pd.DataFrame, i: int, setup: str, direction: str, rr: float = 2.0,
                 pats: Optional[dict[str, pd.Series]] = None, weight: float = 1.0,
                 tick: Optional[float] = None) -> Optional[dict]:
    """Monta o sinal completo (entrada, SL, TP, motivo, contexto e score) para a vela i."""
    r = d.iloc[i]
    entry = float(r["close"])
    atr = float(r["atr"]) if r["atr"] > 0 else max(float(r["range"]), entry * 1e-4)
    is_long = direction == "buy"
    sgn = 1 if is_long else -1
    tp: Optional[float] = None
    fmt = lambda x: f"{x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")  # noqa: E731

    if setup == "TRAP_VWAP":
        sl = (r["low"] - 0.15 * atr) if is_long else (r["high"] + 0.15 * atr)
        reason = (f"Preço furou a VWAP ({fmt(r['vwap'])}) e fechou de volta "
                  f"{'acima' if is_long else 'abaixo'} com pavio de rejeição: "
                  f"{'vendedores' if is_long else 'compradores'} presos (armadilha).")
    elif setup == "PULLBACK_EMA":
        ref = min(r["low"], r["ema21"]) if is_long else max(r["high"], r["ema21"])
        sl = ref - 0.5 * atr if is_long else ref + 0.5 * atr
        reason = (f"Tendência de {'alta' if is_long else 'baixa'} alinhada (EMA9/21/200) e correção até a "
                  f"EMA21 ({fmt(r['ema21'])}) com vela de retomada. RSI {r['rsi']:.0f}.")
    elif setup == "EXAUSTAO_BB_RSI":
        sl = (r["low"] - 0.3 * atr) if is_long else (r["high"] + 0.3 * atr)
        target = float(r["bb_mid"]) if not math.isnan(r["bb_mid"]) else None
        if target is not None and (target - entry) * sgn > 0:
            tp = target
        reason = (f"Preço {'abaixo da banda inferior' if is_long else 'acima da banda superior'} de Bollinger "
                  f"com RSI {r['rsi']:.0f} ({'sobrevendido' if is_long else 'sobrecomprado'}) e vela de reversão: "
                  f"alvo no retorno à média ({fmt(r['bb_mid'])}).")
    elif setup == "ABSORCAO_FLUXO":
        sl = (r["low"] - 0.3 * atr) if is_long else (r["high"] + 0.3 * atr)
        reason = (f"Volume {r['vol_ratio']:.1f}x a média na {'mínima' if is_long else 'máxima'} recente, "
                  f"saldo de agressão {r['delta_ratio'] * 100:+.0f}% e preço sem avançar: "
                  f"{'compradores' if is_long else 'vendedores'} absorvendo a agressão.")
    elif setup == "INSIDE_BAR":
        ib = d.iloc[i - 1]
        sl = (ib["low"] - 0.1 * atr) if is_long else (ib["high"] + 0.1 * atr)
        mother = d.iloc[i - 2]
        reason = (f"Inside bar comprimida dentro da vela-mãe e rompimento da "
                  f"{'máxima' if is_long else 'mínima'} da mãe "
                  f"({fmt(mother['high'] if is_long else mother['low'])}) a favor da EMA 200.")
    else:
        return None

    risk = (entry - sl) * sgn
    if not np.isfinite(risk) or risk <= 0:
        return None
    if risk < 0.25 * atr:  # stop curto demais vira ruído
        sl = entry - sgn * 0.25 * atr
        risk = 0.25 * atr
    if tp is None or abs(tp - entry) < risk * 1.0:
        tp = entry + sgn * risk * rr
    sl, tp = _round_tick(sl, tick), _round_tick(tp, tick)

    pat_list = patterns_at(pats, i) if pats else []
    regime = regime_at(d, i)
    raw = float(SETUP_INFO[setup]["base"])
    confl: list[str] = []
    aligned = [p for p in pat_list if PATTERNS[p]["bias"] == sgn]
    if aligned:
        raw += min(16, 8 * len(aligned))
        confl.append("padrão de vela a favor: " + ", ".join(PATTERNS[p]["nome"] for p in aligned))
    if (is_long and r["rsi"] < 40) or (not is_long and r["rsi"] > 60):
        raw += 6
        confl.append(f"RSI {r['rsi']:.0f} favorável")
    if r["vol_ratio"] >= 1.5:
        raw += 6
        confl.append(f"volume {r['vol_ratio']:.1f}x")
    trend_ok = (r["ema9"] > r["ema21"] > r["ema200"]) if is_long else (r["ema9"] < r["ema21"] < r["ema200"])
    if trend_ok:
        raw += 8
        confl.append("tendência alinhada")
    if (is_long and r["close"] < r["ema200"]) or (not is_long and r["close"] > r["ema200"]):
        raw -= 8
        confl.append("contra a EMA 200 (−)")
    if (is_long and r["macd_hist"] > 0) or (not is_long and r["macd_hist"] < 0):
        raw += 4
        confl.append("MACD a favor")
    if abs(entry - r["vwap"]) <= 0.5 * atr:
        raw += 3
        confl.append("perto da VWAP")
    score = float(max(0.0, min(100.0, raw * weight)))

    t = int(r["time"])
    hour = time.localtime(t).tm_hour
    vol_state = "alta_vol" if (not math.isnan(r["atr_pct_med"]) and r["atr_pct"] > 1.5 * r["atr_pct_med"]) else "normal"
    return {
        "id": f"{setup}-{direction}-{t}",
        "setup": setup,
        "nome": SETUP_INFO[setup]["nome"],
        "direction": direction,
        "label": "COMPRA" if is_long else "VENDA",
        "time": t,
        "entry": _round_tick(entry, tick),
        "stop_loss": sl,
        "take_profit": tp,
        "rr": round(abs(tp - entry) / risk, 2),
        "risk_points": round(risk, 6),
        "reason": reason,
        "confluences": confl,
        "patterns": pat_list,
        "pattern_names": [PATTERNS[p]["nome"] for p in pat_list],
        "raw_score": round(raw, 1),
        "weight": round(weight, 3),
        "score": round(score, 1),
        "context": {
            "rsi": round(float(r["rsi"]), 2),
            "atr": round(atr, 6),
            "atr_pct": round(float(r["atr_pct"]), 4) if np.isfinite(r["atr_pct"]) else None,
            "vwap": round(float(r["vwap"]), 6),
            "vwap_dist_atr": round((entry - float(r["vwap"])) / atr, 3),
            "ema9": round(float(r["ema9"]), 6),
            "ema21": round(float(r["ema21"]), 6),
            "ema200": round(float(r["ema200"]), 6),
            "macd_hist": round(float(r["macd_hist"]), 6),
            "vol_ratio": round(float(r["vol_ratio"]), 3),
            "delta_ratio": round(float(r["delta_ratio"]), 3),
            "hour": hour,
            "regime": regime,
            "volatilidade": vol_state,
        },
    }


# ----------------------------------------------------------------------------------------------
# Motor em tempo real
# ----------------------------------------------------------------------------------------------
SERIES_COLS = ["ema9", "ema21", "ema200", "vwap", "bb_up", "bb_low", "rsi", "macd_hist"]


def _clean(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return f if math.isfinite(f) else None


class AnalysisEngine:
    """Analisa as velas, gera sinais dos 5 setups e aplica o peso adaptativo do Cérebro."""

    def __init__(self, weight_provider: Optional[Callable[[str, Optional[str]], float]] = None,
                 rr: float = 2.0, enabled_setups: Optional[list[str]] = None) -> None:
        self.weight_provider = weight_provider
        self.rr = rr
        self.enabled_setups = enabled_setups or list(SETUPS)

    def weight(self, setup: str, regime: Optional[str]) -> float:
        if not self.weight_provider:
            return 1.0
        try:
            return float(self.weight_provider(setup, regime))
        except Exception:
            return 1.0

    def signals_at(self, d: pd.DataFrame, i: int, pats: dict, masks: dict, tick: Optional[float] = None) -> list[dict]:
        out = []
        regime = regime_at(d, i)
        for setup in self.enabled_setups:
            long_m, short_m = masks[setup]
            for direction, m in (("buy", long_m), ("sell", short_m)):
                if bool(m.iloc[i]):
                    sig = build_signal(d, i, setup, direction, self.rr, pats, self.weight(setup, regime), tick)
                    if sig:
                        out.append(sig)
        out.sort(key=lambda s: s["score"], reverse=True)
        return out

    def analyze(self, df: pd.DataFrame, symbol: str = "", full_series: bool = False,
                tail: int = 3, tick: Optional[float] = None) -> dict:
        if df is None or len(df) < 30:
            return {"ready": False, "candles": 0 if df is None else len(df), "indicators": {}, "patterns": [],
                    "signals": [], "series": {}, "full": full_series}
        d = compute_indicators(df)
        pats = detect_patterns(d)
        masks = setup_masks(d, pats)
        i_closed = len(d) - 2  # última vela FECHADA (a última está em formação)
        last = d.iloc[-1]
        closed = d.iloc[i_closed]
        signals = self.signals_at(d, i_closed, pats, masks, tick)
        regime = regime_at(d, i_closed)
        ind = {
            "price": _clean(last["close"]),
            "ema9": _clean(last["ema9"]), "ema21": _clean(last["ema21"]), "ema200": _clean(last["ema200"]),
            "vwap": _clean(last["vwap"]), "rsi": _clean(last["rsi"]), "macd": _clean(last["macd"]),
            "macd_signal": _clean(last["macd_signal"]), "macd_hist": _clean(last["macd_hist"]),
            "atr": _clean(closed["atr"]), "atr_pct": _clean(closed["atr_pct"]),
            "bb_up": _clean(last["bb_up"]), "bb_low": _clean(last["bb_low"]), "bb_mid": _clean(last["bb_mid"]),
            "vol_ratio": _clean(closed["vol_ratio"]), "delta_ratio": _clean(closed["delta_ratio"]),
            "regime": regime,
        }
        sl = slice(None) if full_series else slice(-tail, None)
        times = d["time"].astype("int64").to_numpy()[sl]
        series = {}
        for col in SERIES_COLS:
            vals = d[col].to_numpy()[sl]
            series[col] = [{"time": int(t), "value": float(v)} for t, v in zip(times, vals) if np.isfinite(v)]
        return {
            "ready": True,
            "symbol": symbol,
            "candles": len(d),
            "closed_time": int(closed["time"]),
            "indicators": ind,
            "patterns": [{"key": p, "nome": PATTERNS[p]["nome"], "bias": PATTERNS[p]["bias"]}
                         for p in patterns_at(pats, i_closed)],
            "signals": signals,
            "series": series,
            "full": full_series,
        }
