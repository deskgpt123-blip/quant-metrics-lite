#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quant_metrics_lite — Zero-Dependency Quantitative Risk & Overfitting Primitives
===============================================================================
MIT-licensed single-file Python 3.9+ stdlib micro-library:
  - parse_tradingview_trades(): Deduplicate TradingView Strategy Tester 2-row
    Entry/Exit CSV exports into clean 1-row completed trade dicts.
  - deflated_sharpe_ratio(): Bailey & López de Prado Probabilistic Sharpe (PSR),
    Deflated Sharpe Ratio (DSR across N trials), and Minimum Track Record Length
    (MinTRL) without scipy or numpy.
  - losing_streak_prob(): Exact Markov-chain probability of >= k consecutive
    losses anywhere within N trades.
  - kelly_fraction(): Full & Half-Kelly optimal risk fraction.

Companion Free Web Calculators & Pro Offline HTML Report Suites:
  - 6 Free Web Tools: https://deskgpt123-blip.github.io/quant-risk-calculator/
  - Pro Offline HTML Suites: https://desksage.gumroad.com
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

__version__ = "0.1.0"
__all__ = [
    "norm_cdf",
    "norm_ppf",
    "deflated_sharpe_ratio",
    "losing_streak_prob",
    "kelly_fraction",
    "parse_tradingview_trades",
]

EULER_GAMMA = 0.5772156649015329


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam rational approximation, max error < 1.15e-9)."""
    p = min(1.0 - 1e-12, max(1e-12, p))
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > 1.0 - 0.02425:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0))


def deflated_sharpe_ratio(
    returns: Sequence[float],
    trials: int = 1,
    benchmark_sr: float = 0.0,
    confidence: float = 0.95,
) -> dict[str, float | int | None]:
    """
    Compute non-normal Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR),
    expected noise-maximum hurdle SR0 across `trials`, and Minimum Track Record Length.
    """
    vals = [float(x) for x in returns]
    n = len(vals)
    if n < 3:
        raise ValueError("Need at least 3 return observations.")
    trials = max(1, int(trials))
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(max(1e-18, var))
    sr = mean / sd
    skew = sum(((x - mean) / sd) ** 3 for x in vals) / n
    kurt = sum(((x - mean) / sd) ** 4 for x in vals) / n

    rad = max(0.05, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    se = math.sqrt(rad / (n - 1))

    if trials > 1:
        z1 = norm_ppf(1.0 - 1.0 / trials)
        z2 = norm_ppf(1.0 - 1.0 / (trials * math.e))
        sr0 = benchmark_sr + se * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    else:
        sr0 = benchmark_sr

    psr = norm_cdf((sr - benchmark_sr) / se)
    dsr = norm_cdf((sr - sr0) / se)
    z_alpha = norm_ppf(confidence)
    min_trl = math.ceil(1.0 + rad * ((z_alpha / (sr - benchmark_sr)) ** 2)) if sr > benchmark_sr + 1e-9 else None

    return {
        "n": n,
        "trials": trials,
        "sharpe": round(sr, 6),
        "sr0_hurdle": round(sr0, 6),
        "psr": round(psr, 6),
        "dsr": round(dsr, 6),
        "skewness": round(skew, 6),
        "kurtosis": round(kurt, 6),
        "min_trl": min_trl,
    }


def losing_streak_prob(win_rate: float, streak_len: int, n_trades: int) -> float:
    """Exact Markov probability of observing >= `streak_len` consecutive losses within `n_trades`."""
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError("win_rate must be between 0 and 1.")
    if streak_len <= 0:
        return 1.0
    if n_trades < streak_len:
        return 0.0
    q = 1.0 - win_rate
    state = [0.0] * streak_len
    state[0] = 1.0
    absorbed = 0.0
    for _ in range(n_trades):
        nxt = [0.0] * streak_len
        for j, p in enumerate(state):
            if p == 0.0:
                continue
            nxt[0] += p * win_rate
            if j + 1 >= streak_len:
                absorbed += p * q
            else:
                nxt[j + 1] += p * q
        state = nxt
    return min(1.0, max(0.0, absorbed))


def kelly_fraction(win_rate: float, payoff_ratio: float) -> dict[str, float]:
    """Return expectancy in R, full Kelly fraction, and half-Kelly fraction."""
    if payoff_ratio <= 0:
        raise ValueError("payoff_ratio must be positive.")
    q = 1.0 - win_rate
    exp_r = win_rate * payoff_ratio - q
    full_k = max(0.0, win_rate - q / payoff_ratio)
    return {
        "expectancy_r": round(exp_r, 6),
        "full_kelly": round(full_k, 6),
        "half_kelly": round(full_k * 0.5, 6),
    }


def _num(s: str) -> float:
    c = re.sub(r"[$€£₩%\s,]", "", str(s or "").strip())
    if c.startswith("(") and c.endswith(")"):
        c = "-" + c[1:-1]
    return float(c) if c else 0.0


def parse_tradingview_trades(csv_source: str | Path | Iterable[str]) -> list[dict]:
    """
    Parse TradingView Strategy Tester 'List of Trades' CSV (which emits two rows
    per trade: 'Entry long/short' and 'Exit long/short') into clean 1-row dicts.
    Also works cleanly on standard 1-row-per-trade CSVs.
    """
    if isinstance(csv_source, Path) or (isinstance(csv_source, str) and "\n" not in csv_source and Path(csv_source).is_file()):
        text = Path(csv_source).read_text(encoding="utf-8-sig")
    elif isinstance(csv_source, str):
        text = csv_source
    else:
        text = "\n".join(csv_source)

    rows = list(csv.DictReader(io.StringIO(text.strip())))
    if not rows:
        return []

    by_id: dict[str, dict] = {}
    out: list[dict] = []
    has_tv_pairs = any("type" in {k.lower() for k in r} for r in rows[:5])

    for idx, raw in enumerate(rows, 1):
        low = {str(k).strip().lower(): str(v).strip() for k, v in raw.items() if k is not None}
        t_no = low.get("trade #") or low.get("trade_no") or str(idx)
        row_type = low.get("type", "").lower()
        pnl_key = next((k for k in low if "%" not in k and any(w in k for w in ("profit", "pnl", "net"))), "")
        pct_key = next((k for k in low if "%" in k and any(w in k for w in ("profit", "return", "pnl"))), "")
        px_key = next((k for k in low if "price" in k), "")
        dt_key = next((k for k in low if "date" in k or "time" in k), "")
        qty_key = next((k for k in low if any(w in k for w in ("contract", "qty", "quantity", "size", "shares"))), "")

        if has_tv_pairs and "entry" in row_type:
            by_id[t_no] = {
                "trade_no": int(t_no) if t_no.isdigit() else idx,
                "side": "short" if "short" in row_type else "long",
                "entry_time": low.get(dt_key, ""),
                "entry_price": _num(low.get(px_key, "0")),
                "qty": _num(low.get(qty_key, "0")),
            }
        elif has_tv_pairs and "exit" in row_type:
            base = by_id.pop(t_no, {
                "trade_no": int(t_no) if t_no.isdigit() else idx,
                "side": "short" if "short" in row_type else "long",
                "entry_time": "",
                "entry_price": 0.0,
                "qty": _num(low.get(qty_key, "0")),
            })
            base.update({
                "exit_time": low.get(dt_key, ""),
                "exit_price": _num(low.get(px_key, "0")),
                "pnl": _num(low.get(pnl_key, "0")),
                "return_pct": _num(low.get(pct_key, "0")),
            })
            out.append(base)
        else:
            out.append({
                "trade_no": int(t_no) if t_no.isdigit() else idx,
                "side": low.get("side", "long").lower(),
                "exit_time": low.get(dt_key, ""),
                "pnl": _num(low.get(pnl_key, "0")),
                "return_pct": _num(low.get(pct_key, "0")),
            })
    return out


def _selftest() -> int:
    assert abs(norm_cdf(norm_ppf(0.975)) - 0.975) < 1e-7
    sample_tv = (
        "Trade #,Type,Date/Time,Price USD,Contracts,Profit USD,Profit %\n"
        "1,Entry long,2026-10-01 09:00,100.0,2,0,0\n"
        "1,Exit long,2026-10-01 15:00,104.0,2,8.0,4.0\n"
        "2,Entry short,2026-10-02 09:00,104.0,2,0,0\n"
        "2,Exit short,2026-10-02 12:00,105.5,2,-3.0,-1.44\n"
    )
    trades = parse_tradingview_trades(sample_tv)
    assert len(trades) == 2 and trades[0]["pnl"] == 8.0 and trades[1]["side"] == "short"
    dsr_1 = deflated_sharpe_ratio([0.02, -0.01, 0.03, 0.015, -0.008, 0.025] * 12, trials=1)
    dsr_50 = deflated_sharpe_ratio([0.02, -0.01, 0.03, 0.015, -0.008, 0.025] * 12, trials=50)
    assert dsr_1["psr"] > dsr_50["dsr"] > 0.5
    p5 = losing_streak_prob(0.45, 5, 100)
    assert 0.90 < p5 < 0.95
    kf = kelly_fraction(0.5, 2.0)
    assert abs(kf["full_kelly"] - 0.25) < 1e-6
    print(f"SELFTEST OK — quant_metrics_lite v{__version__}")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv or len(sys.argv) == 1:
        raise SystemExit(_selftest())
    p = Path(sys.argv[1])
    tr = parse_tradingview_trades(p)
    res = deflated_sharpe_ratio([t["pnl"] for t in tr], trials=int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    print(json.dumps({"trades_parsed": len(tr), **res}, indent=2))
