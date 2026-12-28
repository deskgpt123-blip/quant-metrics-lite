#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
quant_metrics_lite — Zero-Dependency Quantitative Risk, Carry, Multi-Bot Kelly & OHLCV Primitives
=================================================================================================
MIT-licensed single-file Python 3.9+ stdlib micro-library (`pip install -U quant-metrics-lite` v0.4.0):
  - parse_tradingview_trades(): Deduplicate TradingView Strategy Tester 2-row Entry/Exit CSVs.
  - deflated_sharpe_ratio(): Non-normal PSR, DSR across N trials, SR0 hurdle & MinTRL.
  - losing_streak_prob() & kelly_fraction(): Exact Markov losing-streak probability & Half-Kelly.
  - prop_firm_pass_ev(): Monte Carlo Prop-Firm pass rate & Net $EV (Static / EOD / Intraday HWM).
  - audit_ohlcv_hygiene(): Detect duplicate bars, out-of-order timestamps, inverted High/Low & flash wicks.
  - normalize_funding_rate() & funding_carry_apr(): Normalize 1h/4h/8h & Kraken USD/hr funding quotes
    and compute 4-leg Spot+Perp fee breakeven, Net APR on deployed capital & short squeeze buffer.
  - slippage_breakeven_bps(): +0..+40 bps execution cost stress matrix & exact breakeven cost ceiling.
  - portfolio_kelly_allocation() & crash_correlation_drawdown(): Correlation-adjusted Half-Kelly,
    Crisis Correlation Spike (rho -> 0.70) P95 drawdown amplification & Crash-Safe Quarter-Kelly.
  - walk_forward_efficiency(): Walk-Forward Efficiency (WFE) & OOS Sharpe retention check.

Companion Free Web Calculators & Pro Offline HTML Report Suites:
  - 9 Free Web Tools: https://deskgpt123-blip.github.io/quant-risk-calculator/
  - 4-in-1 Pro Offline HTML Suite ($23.20 w/ 20% off code QUANT20): https://desksage.gumroad.com/l/quant-complete-audit-suite/QUANT20
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path
from typing import Iterable, Sequence

__version__ = "0.4.1"
__all__ = [
    "norm_cdf",
    "norm_ppf",
    "deflated_sharpe_ratio",
    "losing_streak_prob",
    "kelly_fraction",
    "parse_tradingview_trades",
    "prop_firm_pass_ev",
    "audit_ohlcv_hygiene",
    "normalize_funding_rate",
    "funding_carry_apr",
    "slippage_breakeven_bps",
    "portfolio_kelly_allocation",
    "crash_correlation_drawdown",
    "walk_forward_efficiency",
    "main",
]

EULER_GAMMA = 0.5772156649015329
SUITE_Q20_URL = "https://desksage.gumroad.com/l/quant-complete-audit-suite/QUANT20"
STARTER_FREE_URL = "https://desksage.gumroad.com/l/quant-starter-cli"
WEB_CALC_URL = "https://deskgpt123-blip.github.io/quant-risk-calculator/"
HIRE_DESK_URL = "https://deskgpt123-blip.github.io/quant-risk-calculator/hire/"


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


def prop_firm_pass_ev(
    win_rate: float,
    payoff_ratio: float,
    risk_pct: float = 0.8,
    target_pct: float = 8.0,
    max_dd_pct: float = 8.0,
    daily_dd_pct: float = 4.0,
    dd_mode: str = "static",
    trades_per_day: int = 2,
    max_trades: int = 160,
    challenge_fee_usd: float = 155.0,
    first_payout_usd: float = 1600.0,
    runs: int = 1500,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """
    Simulate Prop-Firm evaluation pass probability and Net Expected Dollar Value ($ EV)
    across `static` (FTMO-style), `eod_trailing` (Topstep-style), or `intraday_trailing`
    (Apex-style high-water-mark unrealized excursion) drawdown rules.
    """
    if dd_mode not in ("static", "eod_trailing", "intraday_trailing"):
        raise ValueError("dd_mode must be 'static', 'eod_trailing', or 'intraday_trailing'.")
    rng = random.Random(seed)
    passed = 0
    daily_breach = 0
    max_breach = 0
    trades_per_day = max(1, int(trades_per_day))
    runs = max(100, int(runs))

    for _ in range(runs):
        eq = 100.0
        hwm = 100.0
        floor = 100.0 - max_dd_pct
        day_start = 100.0
        t = 0
        done = False
        while t < max_trades and not done:
            day_start = eq
            for _ in range(trades_per_day):
                if t >= max_trades:
                    break
                t += 1
                win = rng.random() < win_rate
                if dd_mode == "intraday_trailing":
                    mfe_r = (payoff_ratio + rng.uniform(0.15, 0.55)) if win else rng.uniform(0.20, 0.85)
                    intrabar_peak = eq + risk_pct * mfe_r
                    if intrabar_peak > hwm:
                        hwm = intrabar_peak
                        floor = min(100.0, hwm - max_dd_pct)
                pnl_pct = risk_pct * payoff_ratio if win else -risk_pct
                eq += pnl_pct
                if eq - day_start <= -daily_dd_pct:
                    daily_breach += 1
                    done = True
                    break
                if eq <= floor:
                    max_breach += 1
                    done = True
                    break
                if eq >= 100.0 + target_pct:
                    passed += 1
                    done = True
                    break
            if not done and dd_mode == "eod_trailing" and eq > hwm:
                hwm = eq
                floor = min(100.0, hwm - max_dd_pct)

    pass_rate = passed / runs
    net_ev = pass_rate * first_payout_usd - (1.0 - pass_rate) * challenge_fee_usd
    return {
        "dd_mode": dd_mode,
        "risk_pct": round(risk_pct, 4),
        "pass_rate": round(pass_rate, 4),
        "daily_breach_rate": round(daily_breach / runs, 4),
        "max_dd_breach_rate": round(max_breach / runs, 4),
        "timeout_rate": round(max(0.0, 1.0 - (passed + daily_breach + max_breach) / runs), 4),
        "net_ev_usd": round(net_ev, 2),
        "runs": runs,
    }


def _num(s: object) -> float:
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
    has_tv_pairs = any("type" in {k.lower() for k in r if k} for r in rows[:5])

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


def audit_ohlcv_hygiene(candles: str | Path | Sequence[dict]) -> dict[str, int | float | bool]:
    """
    Audit OHLCV candle records (CSV path/string or sequence of dicts) for common backtest-corrupting
    defects: duplicate timestamps, out-of-order bars, inverted High < Low envelopes, non-positive prices,
    negative volume, and flash-wick bad ticks (range > 10x median range).
    """
    if isinstance(candles, Path) or (isinstance(candles, str) and "\n" not in candles and Path(candles).is_file()):
        raw_rows = list(csv.DictReader(io.StringIO(Path(candles).read_text(encoding="utf-8-sig").strip())))
    elif isinstance(candles, str):
        raw_rows = list(csv.DictReader(io.StringIO(candles.strip())))
    else:
        raw_rows = [dict(r) for r in candles]

    dups = 0
    out_of_order = 0
    inverted_hl = 0
    bad_price = 0
    neg_vol = 0
    ranges: list[float] = []
    seen_ts: set[str] = set()
    prev_ts = ""

    for r in raw_rows:
        low = {str(k).strip().lower(): v for k, v in r.items() if k is not None}
        ts = str(low.get("timestamp") or low.get("time") or low.get("date") or "").strip()
        o = _num(low.get("open", 0))
        h = _num(low.get("high", 0))
        l_px = _num(low.get("low", 0))
        c = _num(low.get("close", 0))
        v = _num(low.get("volume", 0))

        if ts:
            if ts in seen_ts:
                dups += 1
            seen_ts.add(ts)
            if prev_ts and ts < prev_ts:
                out_of_order += 1
            prev_ts = ts
        if min(o, h, l_px, c) <= 0:
            bad_price += 1
        if h < l_px or h < max(o, c) or l_px > min(o, c):
            inverted_hl += 1
        if v < 0:
            neg_vol += 1
        if c > 0 and h >= l_px:
            ranges.append((h - l_px) / c)

    flash_wicks = 0
    if len(ranges) >= 5:
        med_r = max(1e-9, statistics.median(ranges))
        flash_wicks = sum(1 for r_pct in ranges if r_pct > med_r * 10.0 and r_pct > 0.05)

    total_issues = dups + out_of_order + inverted_hl + bad_price + neg_vol + flash_wicks
    return {
        "rows_checked": len(raw_rows),
        "clean": total_issues == 0,
        "total_issues": total_issues,
        "duplicate_timestamps": dups,
        "out_of_order_bars": out_of_order,
        "inverted_high_low": inverted_hl,
        "non_positive_prices": bad_price,
        "negative_volume": neg_vol,
        "flash_wick_outliers": flash_wicks,
    }


def normalize_funding_rate(
    raw_rate: float,
    interval_hours: float = 8.0,
    quote_mode: str = "decimal",
    mark_price: float | None = None,
) -> dict[str, float]:
    """
    Normalize heterogeneous perpetual funding rate quotes (1h Hyperliquid, dynamic 1h/4h/8h Gate.io,
    8h Binance/Bybit/Bitget, or Kraken `PF_*` absolute USD-per-base-unit-per-hour) into apples-to-apples
    hourly decimal rate, 8h-equivalent decimal rate, and gross notional APR %.
    """
    if quote_mode not in ("decimal", "percent", "usd_per_unit_hour"):
        raise ValueError("quote_mode must be 'decimal', 'percent', or 'usd_per_unit_hour'.")
    if interval_hours <= 0:
        raise ValueError("interval_hours must be positive.")
    if quote_mode == "usd_per_unit_hour":
        if not mark_price or mark_price <= 0:
            raise ValueError("mark_price > 0 is required for quote_mode='usd_per_unit_hour'.")
        rate_1h = float(raw_rate) / float(mark_price)
    elif quote_mode == "percent":
        rate_1h = (float(raw_rate) / 100.0) / float(interval_hours)
    else:
        rate_1h = float(raw_rate) / float(interval_hours)
    rate_8h = rate_1h * 8.0
    gross_apr_pct = rate_1h * 24.0 * 365.0 * 100.0
    return {
        "rate_1h": round(rate_1h, 10),
        "rate_8h_equiv": round(rate_8h, 10),
        "rate_8h_equiv_pct": round(rate_8h * 100.0, 6),
        "gross_apr_notional_pct": round(gross_apr_pct, 4),
    }


def funding_carry_apr(
    funding_rate: float,
    interval_hours: float = 8.0,
    notional_usd: float = 10000.0,
    perp_leverage: float = 2.0,
    holding_days: float = 14.0,
    perp_one_way_fee_pct: float = 0.04,
    spot_one_way_fee_pct: float = 0.10,
    mode: str = "carry",
    mmr_pct: float = 0.5,
) -> dict[str, float | int | str | None]:
    """
    Compute exact perpetual funding cashflow, 4-leg Spot+Perp round-trip fee drag,
    breakeven holding days (or directional breakeven price move %), annualized Net APR
    on deployed capital, and isolated short-leg liquidation rally buffer %.
    """
    if mode not in ("carry", "long", "short"):
        raise ValueError("mode must be 'carry', 'long', or 'short'.")
    if interval_hours <= 0 or notional_usd <= 0 or perp_leverage <= 0 or holding_days <= 0:
        raise ValueError("interval_hours, notional_usd, perp_leverage, and holding_days must be positive.")

    per_day = 24.0 / float(interval_hours)
    settlements = holding_days * per_day
    sign = -1.0 if mode == "long" else 1.0
    perp_margin = notional_usd / perp_leverage
    deployed_capital = (notional_usd + perp_margin) if mode == "carry" else perp_margin

    fund_per_day = sign * float(funding_rate) * per_day * notional_usd
    fund_total = sign * float(funding_rate) * settlements * notional_usd
    pfee = max(0.0, float(perp_one_way_fee_pct)) / 100.0
    sfee = max(0.0, float(spot_one_way_fee_pct)) / 100.0
    fee_total = notional_usd * (2.0 * pfee + 2.0 * sfee) if mode == "carry" else notional_usd * (2.0 * pfee)
    net_usd = fund_total - fee_total

    gross_apr_notional = sign * float(funding_rate) * per_day * 365.0 * 100.0
    gross_apr_capital = (fund_per_day * 365.0 / deployed_capital) * 100.0
    net_apr_capital = ((net_usd / holding_days) * 365.0 / deployed_capital) * 100.0

    mmr = max(0.0, float(mmr_pct)) / 100.0
    short_liq_rally_pct = max(0.0, ((1.0 + 1.0 / perp_leverage) / (1.0 + mmr) - 1.0) * 100.0)

    breakeven_days = round(fee_total / fund_per_day, 3) if fund_per_day > 0 else None
    breakeven_move_pct = round(max(0.0, -net_usd / notional_usd) * 100.0, 4) if mode != "carry" else 0.0

    return {
        "mode": mode,
        "interval_hours": round(float(interval_hours), 3),
        "settlements_per_day": round(per_day, 2),
        "deployed_capital_usd": round(deployed_capital, 2),
        "gross_apr_notional_pct": round(gross_apr_notional, 3),
        "gross_apr_capital_pct": round(gross_apr_capital, 3),
        "funding_cashflow_usd": round(fund_total, 2),
        "round_trip_fees_usd": round(fee_total, 2),
        "round_trip_fees_bps": round((fee_total / notional_usd) * 10000.0, 2),
        "net_cashflow_usd": round(net_usd, 2),
        "net_apr_capital_pct": round(net_apr_capital, 3),
        "breakeven_holding_days": breakeven_days,
        "breakeven_price_move_pct": breakeven_move_pct,
        "short_liquidation_rally_pct": round(short_liq_rally_pct, 2),
    }


def slippage_breakeven_bps(
    pnls: Sequence[float],
    avg_notional_usd: float = 4000.0,
    stress_bps: Sequence[float] = (0.0, 5.0, 10.0, 20.0, 40.0),
) -> dict[str, object]:
    """
    Stress-test realized trade PnLs (in USD) across extra execution slippage/fee tiers
    and compute exact break-even extra round-trip cost in basis points.
    """
    vals = [float(x) for x in pnls]
    n = len(vals)
    if n == 0 or avg_notional_usd <= 0:
        raise ValueError("Need >= 1 trade PnL and positive avg_notional_usd.")
    net = sum(vals)
    be_bps = (net / (n * float(avg_notional_usd))) * 10000.0
    matrix = []
    for bps in stress_bps:
        drag = float(avg_notional_usd) * (float(bps) / 10000.0)
        adj = [x - drag for x in vals]
        gp = sum(x for x in adj if x > 0)
        gl = abs(sum(x for x in adj if x <= 0))
        matrix.append({
            "extra_bps": float(bps),
            "net_pnl": round(sum(adj), 2),
            "profit_factor": round(gp / gl, 4) if gl > 0 else (99.9 if gp > 0 else 0.0),
            "win_rate": round(sum(1 for x in adj if x > 0) / n, 4),
        })
    return {
        "trades": n,
        "avg_notional_usd": round(float(avg_notional_usd), 2),
        "breakeven_extra_bps": round(be_bps, 2),
        "survives_10bps": be_bps > 10.0,
        "stress_matrix": matrix,
    }


def portfolio_kelly_allocation(
    strategies: Sequence[dict],
    avg_correlation: float = 0.25,
) -> dict[str, object]:
    """
    Compute correlation-penalized multi-strategy Half-Kelly risk allocations and
    portfolio diversification Sharpe multiplier across M strategies.
    """
    m = len(strategies)
    if m < 1:
        raise ValueError("Need at least 1 strategy.")
    rho = min(0.98, max(-1.0 / max(1, m - 1) + 0.02 if m > 1 else 0.0, float(avg_correlation)))
    denom = 1.0 + (m - 1) * rho
    sharpe_mult = math.sqrt(m / max(1e-6, denom))
    corr_scale = 1.0 / max(0.35, denom)

    allocs = []
    raw_hk_sum = 0.0
    for idx, st in enumerate(strategies, 1):
        wr = float(st["win_rate"])
        rr = float(st["payoff_ratio"])
        kf = kelly_fraction(wr, rr)
        adj_hk = kf["half_kelly"] * corr_scale
        raw_hk_sum += max(0.0, kf["half_kelly"])
        allocs.append({
            "name": str(st.get("name") or f"Strategy_{idx}"),
            "expectancy_r": kf["expectancy_r"],
            "standalone_half_kelly_pct": round(kf["half_kelly"] * 100.0, 2),
            "portfolio_half_kelly_pct": round(adj_hk * 100.0, 2),
        })
    for a in allocs:
        a["capital_weight_pct"] = round(
            (a["standalone_half_kelly_pct"] / (raw_hk_sum * 100.0) * 100.0) if raw_hk_sum > 0 else (100.0 / m),
            2,
        )
    return {
        "strategy_count": m,
        "avg_correlation": round(rho, 4),
        "diversification_sharpe_multiplier": round(sharpe_mult, 4),
        "correlation_kelly_scale": round(corr_scale, 4),
        "allocations": allocs,
    }


def crash_correlation_drawdown(
    strategies: Sequence[dict],
    normal_corr: float = 0.15,
    crisis_corr: float = 0.70,
    periods: int = 120,
    runs: int = 1500,
    seed: int = 42,
) -> dict[str, object]:
    """
    Simulate multi-bot P95 max drawdown amplification when calm-market correlation (`normal_corr`)
    spikes to crisis deleveraging synchronization (`crisis_corr`, e.g. 0.70) using a Gaussian copula
    factor model in pure stdlib Python.
    Each strategy dict accepts `name`, `win_rate` (0..1), `payoff_ratio` (>0), and `risk_pct` (default 1.0).
    """
    m = len(strategies)
    if m < 1:
        raise ValueError("Need at least 1 strategy.")
    runs = max(200, int(runs))
    periods = max(20, int(periods))

    def _sim(rho: float, s_offset: int) -> float:
        rng = random.Random(seed + s_offset)
        r_eff = max(0.0, min(0.97, float(rho))) if m > 1 else 0.0
        c_com = math.sqrt(r_eff)
        c_idi = math.sqrt(1.0 - r_eff)
        th = [norm_ppf(1.0 - max(0.01, min(0.99, float(s["win_rate"])))) for s in strategies]
        rps = [max(0.05, float(s.get("risk_pct", 1.0))) / 100.0 for s in strategies]
        rrs = [max(0.1, float(s["payoff_ratio"])) for s in strategies]
        dds = []
        for _ in range(runs):
            eq = 1.0
            pk = 1.0
            mdd = 0.0
            for _ in range(periods):
                zc = norm_ppf(rng.random())
                step = 0.0
                for j in range(m):
                    z = c_com * zc + c_idi * norm_ppf(rng.random())
                    step += (rps[j] * rrs[j]) if (z > th[j]) else (-rps[j])
                eq *= max(0.02, 1.0 + step)
                if eq > pk:
                    pk = eq
                mdd = max(mdd, 1.0 - eq / pk)
            dds.append(mdd * 100.0)
        dds.sort()
        return round(dds[int(0.95 * runs)], 2)

    dd_uncorr = _sim(0.0, 11)
    dd_normal = _sim(normal_corr, 22)
    dd_crisis = _sim(crisis_corr, 33)
    crisis_denom = max(0.35, 1.0 + (m - 1) * max(0.0, float(crisis_corr)))
    crisis_safe_scale = round(0.5 / crisis_denom, 4)

    return {
        "strategy_count": m,
        "normal_corr": round(float(normal_corr), 4),
        "crisis_corr": round(float(crisis_corr), 4),
        "p95_dd_uncorrelated_pct": dd_uncorr,
        "p95_dd_normal_pct": dd_normal,
        "p95_dd_crisis_pct": dd_crisis,
        "drawdown_amplification_ratio": round(dd_crisis / max(0.5, dd_uncorr), 3),
        "crisis_safe_quarter_kelly_scale": crisis_safe_scale,
    }


def walk_forward_efficiency(
    in_sample_returns: Sequence[float],
    out_of_sample_returns: Sequence[float],
) -> dict[str, float | str]:
    """
    Compute per-trade Walk-Forward Efficiency (WFE = mean_oos / mean_is) and Sharpe retention
    between chronological In-Sample (IS) and Out-of-Sample (OOS) return slices.
    """
    is_v = [float(x) for x in in_sample_returns]
    oos_v = [float(x) for x in out_of_sample_returns]
    if len(is_v) < 3 or len(oos_v) < 3:
        raise ValueError("Need at least 3 observations in both IS and OOS slices.")
    m_is = sum(is_v) / len(is_v)
    m_oos = sum(oos_v) / len(oos_v)
    sd_is = math.sqrt(max(1e-18, sum((x - m_is) ** 2 for x in is_v) / (len(is_v) - 1)))
    sd_oos = math.sqrt(max(1e-18, sum((x - m_oos) ** 2 for x in oos_v) / (len(oos_v) - 1)))
    sr_is = m_is / sd_is
    sr_oos = m_oos / sd_oos
    wfe = (m_oos / m_is) if m_is > 1e-12 else 0.0
    sr_ret = (sr_oos / sr_is) if sr_is > 1e-12 else 0.0
    verdict = "ROBUST" if (wfe >= 0.50 and sr_oos > 0) else ("MODERATE_DECAY" if (wfe >= 0.25 and sr_oos > 0) else "OVERFIT")
    return {
        "is_n": len(is_v),
        "oos_n": len(oos_v),
        "is_sharpe": round(sr_is, 4),
        "oos_sharpe": round(sr_oos, 4),
        "wfe_ratio": round(wfe, 4),
        "sharpe_retention": round(sr_ret, 4),
        "verdict": verdict,
    }


def _write_html_preview(out_path: Path, csv_name: str, dsr_res: dict, slip_res: dict) -> None:
    htm = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>quant-metrics-lite v{__version__} Quick Preview</title>
<style>body{{background:#0b0f17;color:#e6edf3;font:14.5px/1.6 -apple-system,Segoe UI,sans-serif;max-width:860px;margin:28px auto;padding:0 18px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px;margin:14px 0}}
.btn{{display:inline-block;background:#3fb950;color:#0d1117;font-weight:700;padding:9px 15px;border-radius:6px;text-decoration:none;margin-right:8px}}</style></head>
<body>
<h2>quant-metrics-lite v{__version__} — Quick Strategy Preview ({html.escape(csv_name)})</h2>
<div class="card">
  <b>Parsed Completed Trades:</b> {dsr_res['n']} &nbsp;|&nbsp;
  <b>Per-Trade Sharpe:</b> {dsr_res['sharpe']:.4f} &nbsp;|&nbsp;
  <b>DSR (@ {dsr_res['trials']} trials):</b> {dsr_res['dsr']*100:.1f}% &nbsp;|&nbsp;
  <b>MinTRL:</b> {dsr_res['min_trl']} trades<br>
  <b>Slippage Breakeven Extra Cost:</b> {slip_res['breakeven_extra_bps']:.1f} bps
</div>
<div class="card" style="border-color:#3fb950">
  <h3 style="margin-top:0;color:#3fb950">Need Full Offline SVG Equity Curves, 2,000-Run Block Monte Carlo, OHLCV Repair, Prop-Firm EV &amp; Multi-Bot Crash-ρ Kelly?</h3>
  <p>PyPI CLI users get <b>20% off</b> the 4-in-1 Offline Python HTML Report Suite (5 CLIs, EN/KO, $76 separate value &rarr; <b>$23.20</b> with auto-applied code <code>QUANT20</code>):</p>
  <a class="btn" href="{SUITE_Q20_URL}">Get 4-in-1 Complete Suite — $23.20 (QUANT20)</a>
  <a class="btn" style="background:#58a6ff;color:#0d1117" href="{HIRE_DESK_URL}">24h Done-For-You Audit ($49) / Custom Build ($99)</a>
  <a class="btn" style="background:#21262d;color:#f0f6fc;border:1px solid #58a6ff" href="{STARTER_FREE_URL}">Free Starter + Pine v5 HUD ($0+)</a>
  <p style="font-size:13px;margin-bottom:0">Live Sample Reports: <a href="{WEB_CALC_URL}sample-overfit-report.html" style="color:#79c0ff">Overfitting</a> · <a href="{WEB_CALC_URL}sample-report.html" style="color:#79c0ff">Journal</a> · <a href="{WEB_CALC_URL}sample-prop-report.html" style="color:#79c0ff">Prop-Firm EV</a> · <a href="{WEB_CALC_URL}sample-carry-portfolio-report.html" style="color:#79c0ff">Carry &amp; Multi-Bot Kelly</a></p>
</div>
</body></html>"""
    out_path.write_text(htm, encoding="utf-8")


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
    assert 0.90 < losing_streak_prob(0.45, 5, 100) < 0.95
    assert abs(kelly_fraction(0.5, 2.0)["full_kelly"] - 0.25) < 1e-6
    ev_static = prop_firm_pass_ev(0.52, 1.8, risk_pct=1.0, dd_mode="static", runs=500)
    ev_intra = prop_firm_pass_ev(0.52, 1.8, risk_pct=1.0, dd_mode="intraday_trailing", runs=500)
    assert ev_static["pass_rate"] > ev_intra["pass_rate"]
    hyg = audit_ohlcv_hygiene(
        "timestamp,open,high,low,close,volume\n"
        "2026-10-01T00:00,100,101,99,100.5,10\n"
        "2026-10-01T00:00,100,98,102,100.5,10\n"
    )
    assert not hyg["clean"] and hyg["duplicate_timestamps"] == 1
    nf_kr = normalize_funding_rate(2.40, interval_hours=1.0, quote_mode="usd_per_unit_hour", mark_price=96000.0)
    assert abs(nf_kr["rate_1h"] - 0.000025) < 1e-9 and nf_kr["gross_apr_notional_pct"] > 20.0
    carry = funding_carry_apr(0.0003, interval_hours=8.0, notional_usd=10000.0, perp_leverage=2.0, holding_days=21.0)
    assert carry["deployed_capital_usd"] == 15000.0 and carry["net_apr_capital_pct"] > 10.0
    sb = slippage_breakeven_bps([80.0, -40.0, 60.0, -30.0, 50.0], avg_notional_usd=4000.0)
    assert abs(sb["breakeven_extra_bps"] - 60.0) < 1e-6
    pk = portfolio_kelly_allocation(
        [{"name": "Trend", "win_rate": 0.45, "payoff_ratio": 2.2}, {"name": "Carry", "win_rate": 0.62, "payoff_ratio": 1.3}],
        avg_correlation=0.10,
    )
    assert pk["diversification_sharpe_multiplier"] > 1.30
    ccd = crash_correlation_drawdown(
        [
            {"name": "Bot1", "win_rate": 0.46, "payoff_ratio": 2.1, "risk_pct": 1.2},
            {"name": "Bot2", "win_rate": 0.50, "payoff_ratio": 1.8, "risk_pct": 1.2},
            {"name": "Bot3", "win_rate": 0.48, "payoff_ratio": 1.9, "risk_pct": 1.2},
        ],
        normal_corr=0.10,
        crisis_corr=0.75,
        runs=600,
    )
    assert ccd["p95_dd_crisis_pct"] > ccd["p95_dd_uncorrelated_pct"] and ccd["drawdown_amplification_ratio"] > 1.2
    wfe = walk_forward_efficiency([2.0, -1.0, 2.5, 1.5, -0.8, 2.2], [1.6, -0.9, 1.8, 1.2, -0.7, 1.7])
    assert wfe["verdict"] == "ROBUST" and wfe["wfe_ratio"] > 0.5
    print(f"SELFTEST OK — quant_metrics_lite v{__version__}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or "--selftest" in args:
        return _selftest()
    if args[0] == "--ohlcv" and len(args) >= 2:
        print(json.dumps(audit_ohlcv_hygiene(Path(args[1])), indent=2))
        return 0
    if args[0] == "--carry" and len(args) >= 2:
        rate = float(args[1])
        iv = float(args[2]) if len(args) >= 3 else 8.0
        lev = float(args[3]) if len(args) >= 4 else 2.0
        print(json.dumps(funding_carry_apr(rate, interval_hours=iv, perp_leverage=lev), indent=2))
        return 0

    html_out = ""
    if "--html-preview" in args:
        idx = args.index("--html-preview")
        html_out = args[idx + 1] if idx + 1 < len(args) else "quant_lite_preview.html"
        args = [a for i, a in enumerate(args) if i not in (idx, idx + 1)]

    p = Path(args[0])
    trials = int(args[1]) if len(args) > 1 else 25
    tr = parse_tradingview_trades(p)
    pnls = [t["pnl"] for t in tr]
    res = deflated_sharpe_ratio(pnls, trials=trials)
    slip = slippage_breakeven_bps(pnls, avg_notional_usd=4000.0)
    if html_out:
        _write_html_preview(Path(html_out), p.name, res, slip)
    out = {
        "trades_parsed": len(tr),
        **res,
        "breakeven_extra_bps": slip["breakeven_extra_bps"],
        "html_preview_written": html_out or None,
        "9_free_web_calculators": WEB_CALC_URL,
        "async_contract_desk_49_audit_99_build": HIRE_DESK_URL,
        "free_starter_and_pine_hud": STARTER_FREE_URL,
        "4in1_pro_html_suite_20pct_off": SUITE_Q20_URL,
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
