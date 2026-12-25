# `quant-metrics-lite` — Zero-Dependency Deflated Sharpe (DSR), Funding Carry APR, Prop-Firm EV, Portfolio Kelly & TradingView CSV Parser

[![PyPI version](https://img.shields.io/pypi/v/quant-metrics-lite.svg)](https://pypi.org/project/quant-metrics-lite/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/deskgpt123-blip/quant-metrics-lite/blob/main/LICENSE)

Lightweight, single-file **MIT-licensed** Python 3.9+ utility (`0` external dependencies — **no `scipy`, no `numpy`, no `pandas` required**) for quantitative traders, crypto carry desks, prop-firm challengers, and backtest engineers:

1. **`parse_tradingview_trades()`** — Deduplicates TradingView Strategy Tester's 2-row (`Entry long` + `Exit long`) CSV exports into clean 1-row completed trade records.
2. **`deflated_sharpe_ratio()`** — Computes Bailey & López de Prado's non-normal **Probabilistic Sharpe Ratio (PSR)**, **Deflated Sharpe Ratio (DSR)** across `N` parameter trials, expected noise-maximum hurdle `SR0`, and **Minimum Track Record Length (`MinTRL`)**.
3. **`funding_carry_apr()`** *(New in v0.3.0)* — Exact delta-neutral Spot+Perp cash-and-carry & directional perpetual funding cashflow across `1h`/`4h`/`8h` schedules, 4-leg maker/taker fee breakeven holding days, annualized Net APR on deployed capital, and short-leg isolated liquidation rally buffer.
4. **`slippage_breakeven_bps()`** *(New in v0.3.0)* — Execution cost stress matrix (`+0` to `+40 bps`) and exact break-even extra round-trip cost in basis points.
5. **`portfolio_kelly_allocation()`** *(New in v0.3.0)* — Correlation-adjusted multi-strategy Half-Kelly sizing and portfolio diversification Sharpe multiplier.
6. **`prop_firm_pass_ev()`** — Monte Carlo Prop-Firm evaluation pass rate & Net Expected Dollar Value (`$ EV`) across **`static`** (FTMO), **`eod_trailing`** (Topstep), and **`intraday_trailing`** (Apex unrealized high-water-mark) drawdown rules.
7. **`audit_ohlcv_hygiene()`** — Audits OHLCV candle CSVs/dicts for duplicate timestamps, out-of-order bars, inverted `High < Low` envelopes, non-positive prices, and flash-wick spikes.
8. **`losing_streak_prob()` & `kelly_fraction()`** — Exact Markov-chain probability of `>= k` consecutive losses within `N` trades, plus Full/Half-Kelly fractions.

---

## Install from PyPI
```bash
pip install -U quant-metrics-lite
quant-metrics-lite --selftest
quant-metrics-lite my_tradingview_export.csv 40
```

## Quick Python Example
```python
from quant_metrics_lite import (
    parse_tradingview_trades,
    deflated_sharpe_ratio,
    funding_carry_apr,
    slippage_breakeven_bps,
    portfolio_kelly_allocation,
    prop_firm_pass_ev,
    audit_ohlcv_hygiene,
)

# 1. Deduplicate a TradingView Strategy Tester 2-row CSV & audit DSR + Slippage Breakeven
trades = parse_tradingview_trades("tradingview_export.csv")
pnls = [t["pnl"] for t in trades]
print(deflated_sharpe_ratio(pnls, trials=50))
print(slippage_breakeven_bps(pnls, avg_notional_usd=4000.0))

# 2. Audit Delta-Neutral Crypto Spot+Perp Cash-and-Carry (+0.025% / 8h, 2x Perp Short)
carry = funding_carry_apr(
    funding_rate=0.00025,
    interval_hours=8.0,
    notional_usd=20000.0,
    perp_leverage=2.0,
    holding_days=21.0,
    perp_one_way_fee_pct=0.04,
    spot_one_way_fee_pct=0.10,
)
print(f"Net Carry APR: {carry['net_apr_capital_pct']:.2f}% | Breakeven: {carry['breakeven_holding_days']}d | Liq Buffer: +{carry['short_liquidation_rally_pct']}%")

# 3. Correlation-Adjusted Multi-Strategy Half-Kelly Allocation
print(portfolio_kelly_allocation([
    {"name": "BTC_Trend", "win_rate": 0.44, "payoff_ratio": 2.3},
    {"name": "ETH_Carry", "win_rate": 0.65, "payoff_ratio": 1.25},
], avg_correlation=0.15))

# 4. Prop-Firm Intraday Trailing Drawdown vs Static Drawdown EV
print(prop_firm_pass_ev(win_rate=0.52, payoff_ratio=1.8, risk_pct=0.8, dd_mode="intraday_trailing"))
```

---

## 8 Interactive Browser Calculators (Free · Zero Tracking)
Prefer instant visual calculators in your browser?
- **[TradingView & Exchange CSV Quick Auditor (Paste/Drop CSV Locally)](https://deskgpt123-blip.github.io/quant-risk-calculator/csv-audit-guide/)**
- **[Multi-Strategy Portfolio Kelly & Correlation Allocator (NEW)](https://deskgpt123-blip.github.io/quant-risk-calculator/portfolio-kelly-sizer/)**
- **[Perpetual Funding Rate & Cash-and-Carry APR Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/funding-fee-apr/)**
- **[Position Size, Kelly & Streak Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/)**
- **[Backtest Overfitting & Deflated Sharpe (DSR) Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/backtest-sanity/)**
- **[Prop-Firm Challenge Pass Probability & Optimal Sizing Simulator](https://deskgpt123-blip.github.io/quant-risk-calculator/prop-firm-challenge/)**
- **[Drawdown Recovery & Risk-of-Ruin Monte Carlo](https://deskgpt123-blip.github.io/quant-risk-calculator/drawdown-recovery/)**
- **[Crypto Futures Liquidation & Max Safe Leverage](https://deskgpt123-blip.github.io/quant-risk-calculator/liquidation-price/)**

## Need Full Offline HTML Audit Reports, SVG Curves, +40 bps Slippage Stress & Candle Repair?
Upgrade to complete offline HTML report generators (EN/KO, zero `pip install`, UTF-8/CP949 CSV auto-detection). **PyPI & GitHub readers get an extra 20% off with auto-applied code `QUANT20`**:
- **[Free Starter CLI + Formula Cheat Sheet ($0+)](https://desksage.gumroad.com/l/quant-starter-cli)** — Instant free download.
- **[3-in-1 Quant Trader Complete Audit Suite ($23.20 w/ `QUANT20` — Reg. $29 · $57 Value)](https://desksage.gumroad.com/l/quant-complete-audit-suite/QUANT20)** — Includes all 3 offline HTML report generators below:
  1. **[Backtest Guard Kit v1.0 ($15.20 w/ `QUANT20`)](https://desksage.gumroad.com/l/backtest-overfit-guard/QUANT20)** — DSR + `+0..+40 bps` slippage stress matrix + top-winner removal + 70/30 OOS decay + perturbed block Monte Carlo + `ohlcv_clean.py` full candle repair ([Live Sample Report](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-overfit-report.html))
  2. **[QuantTrade Audit Kit v1.1 ($15.20 w/ `QUANT20`)](https://desksage.gumroad.com/l/quanttrade-audit-kit/QUANT20)** — Realized trade journal HTML report with equity/underwater curves, monthly/weekday/symbol attribution & P95/P99 tail drawdown ([Live Sample Report](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-report.html))
  3. **[PropFirm Guard Kit v1.0 ($15.20 w/ `QUANT20`)](https://desksage.gumroad.com/l/prop-firm-challenge-kit/QUANT20)** — FTMO / Topstep / Apex static, EOD & intraday trailing drawdown Monte Carlo through First Funded Payout + 8-point optimal risk-$EV SVG curve + consistency rule auditor ([Live Sample Report](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-prop-report.html))

Educational quantitative analytics only — not financial advice.
