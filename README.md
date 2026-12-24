# `quant-metrics-lite` — Zero-Dependency Deflated Sharpe Ratio (DSR), Prop-Firm EV, OHLCV Hygiene & TradingView CSV Parser

[![PyPI version](https://img.shields.io/pypi/v/quant-metrics-lite.svg)](https://pypi.org/project/quant-metrics-lite/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/deskgpt123-blip/quant-metrics-lite/blob/main/LICENSE)

Lightweight, single-file **MIT-licensed** Python 3.9+ utility (`0` external dependencies — **no `scipy`, no `numpy`, no `pandas` required**) for quantitative traders, prop-firm challengers, and backtest engineers:

1. **`parse_tradingview_trades()`** — Deduplicates TradingView Strategy Tester's 2-row (`Entry long` + `Exit long`) CSV exports into clean 1-row completed trade records.
2. **`deflated_sharpe_ratio()`** — Computes Bailey & López de Prado's non-normal **Probabilistic Sharpe Ratio (PSR)**, **Deflated Sharpe Ratio (DSR)** across `N` parameter trials, expected noise-maximum hurdle `SR0`, and **Minimum Track Record Length (`MinTRL`)**.
3. **`prop_firm_pass_ev()`** *(New in v0.2.0)* — Monte Carlo Prop-Firm evaluation pass rate & Net Expected Dollar Value (`$ EV`) across **`static`** (FTMO), **`eod_trailing`** (Topstep), and **`intraday_trailing`** (Apex unrealized high-water-mark) drawdown rules.
4. **`audit_ohlcv_hygiene()`** *(New in v0.2.0)* — Audits OHLCV candle CSVs/dicts for duplicate timestamps, out-of-order bars, inverted `High < Low` envelopes, non-positive prices, and flash-wick spikes.
5. **`losing_streak_prob()`** — Exact Markov-chain probability of hitting `>= k` consecutive losses within `N` trades (not the naive $q^k$ single-window formula).
6. **`kelly_fraction()`** — Expectancy in $R$, Full Kelly, and Half-Kelly risk fractions.

---

## Install from PyPI
```bash
pip install quant-metrics-lite
quant-metrics-lite --selftest
quant-metrics-lite my_tradingview_export.csv 40
```

## Quick Python Example
```python
from quant_metrics_lite import (
    parse_tradingview_trades,
    deflated_sharpe_ratio,
    prop_firm_pass_ev,
    audit_ohlcv_hygiene,
    losing_streak_prob,
    kelly_fraction,
)

# 1. Deduplicate a TradingView Strategy Tester "List of Trades" CSV export
trades = parse_tradingview_trades("tradingview_export.csv")
pnls = [t["pnl"] for t in trades]

# 2. Check if your Sharpe survives N=50 parameter combinations + fat tails
audit = deflated_sharpe_ratio(pnls, trials=50)
print(f"DSR confidence: {audit['dsr']*100:.1f}% | MinTRL: {audit['min_trl']} trades")

# 3. Compare Static vs Intraday Trailing Prop-Firm pass probability & Net $EV
print(prop_firm_pass_ev(win_rate=0.52, payoff_ratio=1.8, risk_pct=0.8, dd_mode="static"))
print(prop_firm_pass_ev(win_rate=0.52, payoff_ratio=1.8, risk_pct=0.8, dd_mode="intraday_trailing"))

# 4. Audit historical OHLCV candles before running a backtest
print(audit_ohlcv_hygiene("ethusdt_1h.csv"))

# 5. Exact probability of >= 6 consecutive losses within 100 trades at 48% win rate
print(f"P(>=6 loss streak in 100 trades): {losing_streak_prob(0.48, 6, 100)*100:.1f}%")
print(kelly_fraction(win_rate=0.48, payoff_ratio=1.9))
```

---

## 7 Interactive Browser Calculators (Free · Zero Tracking)
Prefer instant visual calculators in your browser?
- **[TradingView & Exchange CSV Quick Auditor (Paste/Drop CSV Locally)](https://deskgpt123-blip.github.io/quant-risk-calculator/csv-audit-guide/)**
- **[Position Size, Kelly & Streak Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/)**
- **[Backtest Overfitting & Deflated Sharpe (DSR) Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/backtest-sanity/)**
- **[Prop-Firm Challenge Pass Probability & Optimal Sizing Simulator](https://deskgpt123-blip.github.io/quant-risk-calculator/prop-firm-challenge/)**
- **[Drawdown Recovery & Risk-of-Ruin Monte Carlo](https://deskgpt123-blip.github.io/quant-risk-calculator/drawdown-recovery/)**
- **[Crypto Futures Liquidation & Max Safe Leverage](https://deskgpt123-blip.github.io/quant-risk-calculator/liquidation-price/)**
- **[Perpetual Funding Rate & Cash-and-Carry APR Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/funding-fee-apr/)**

## Need Full Offline HTML Audit Reports, SVG Curves, +40 bps Slippage Stress & Candle Repair?
Upgrade to complete offline HTML report generators (EN/KO, zero `pip install`, UTF-8/CP949 CSV auto-detection):
- **[Free Starter CLI + Formula Cheat Sheet ($0+)](https://desksage.gumroad.com/l/quant-starter-cli)**
- **[Backtest Guard Kit v1.0 ($19)](https://desksage.gumroad.com/l/backtest-overfit-guard)** — DSR + `+0..+40 bps` slippage stress matrix + top-winner removal + 70/30 OOS decay + perturbed block Monte Carlo + `ohlcv_clean.py` full candle repair ([Live Sample Report](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-overfit-report.html))
- **[QuantTrade Audit Kit v1.1 ($19)](https://desksage.gumroad.com/l/quanttrade-audit-kit)** — Realized trade journal HTML report with equity/underwater curves, monthly/weekday/symbol attribution & P95/P99 tail drawdown ([Live Sample Report](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-report.html))
- **[PropFirm Guard Kit v1.0 ($19)](https://desksage.gumroad.com/l/prop-firm-challenge-kit)** — FTMO / Topstep / Apex static, EOD & intraday trailing drawdown Monte Carlo through First Funded Payout + 8-point optimal risk-$EV SVG curve + consistency rule auditor ([Live Sample Report](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-prop-report.html))
- **[3-in-1 Quant Trader Complete Audit Suite ($29 — Save $28 / 49% Off)](https://desksage.gumroad.com/l/quant-complete-audit-suite)** — All 3 kits above in one bundle.

Educational quantitative analytics only — not financial advice.
