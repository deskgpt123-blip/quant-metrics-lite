# `quant-metrics-lite` (v0.4.1) — Zero-Dependency Deflated Sharpe (DSR), Multi-Bot Crash-Correlation Kelly, Funding Carry APR, Prop-Firm EV & TradingView CSV Parser

[![PyPI version](https://img.shields.io/pypi/v/quant-metrics-lite.svg)](https://pypi.org/project/quant-metrics-lite/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/deskgpt123-blip/quant-metrics-lite/blob/main/LICENSE)

Lightweight, single-file **MIT-licensed** Python 3.9+ utility (`0` external dependencies — **no `scipy`, no `numpy`, no `pandas` required**) for quantitative traders, multi-bot systematic desks, crypto carry desks, and prop-firm challengers:

1. **`parse_tradingview_trades()`** — Deduplicates TradingView Strategy Tester's 2-row (`Entry long` + `Exit long`) CSV exports into clean 1-row completed trade records.
2. **`deflated_sharpe_ratio()` & `walk_forward_efficiency()`** *(New in v0.4.0)* — Computes Bailey & López de Prado's non-normal **Probabilistic Sharpe Ratio (PSR)**, **Deflated Sharpe Ratio (DSR)** across `N` trials, `MinTRL`, and chronological **Walk-Forward Efficiency (`WFE`)** retention.
3. **`crash_correlation_drawdown()` & `portfolio_kelly_allocation()`** *(New in v0.4.0)* — Simulates multi-bot P95 max drawdown amplification when calm-market correlation (`ρ = 0.15`) spikes to crisis deleveraging synchronization (`ρ = 0.70`) and returns **Crash-Safe Quarter-Kelly** risk weights.
4. **`normalize_funding_rate()` & `funding_carry_apr()`** *(Enhanced in v0.4.0)* — Normalizes heterogeneous perpetual funding feeds (`1h` Hyperliquid, `1h/4h/8h` Gate.io, `8h` CEXs, and Kraken `PF_*` absolute USD/hr quotes) and computes 4-leg Spot+Perp fee breakeven holding days, Net APR on deployed capital, and isolated short-leg squeeze buffers.
5. **`slippage_breakeven_bps()`** — Execution cost stress matrix (`+0` to `+40 bps`) and exact break-even extra round-trip cost ceiling in basis points.
6. **`prop_firm_pass_ev()`** — Monte Carlo Prop-Firm evaluation pass rate & Net Expected Dollar Value (`$ EV`) across **`static`** (FTMO), **`eod_trailing`** (Topstep), and **`intraday_trailing`** (Apex unrealized HWM) drawdown rules.
7. **`audit_ohlcv_hygiene()`**, **`losing_streak_prob()` & `kelly_fraction()`** — OHLCV dirty-candle detector, exact Markov losing-streak probabilities, and Full/Half-Kelly sizing.

---

## Install & Multi-Mode CLI
```bash
pip install -U quant-metrics-lite
quant-metrics-lite --selftest
quant-metrics-lite my_tradingview_export.csv 40 --html-preview preview.html
quant-metrics-lite --ohlcv historical_candles.csv
quant-metrics-lite --carry 0.00025 8 2
```

## Quick Python Example
```python
from quant_metrics_lite import (
    parse_tradingview_trades,
    deflated_sharpe_ratio,
    walk_forward_efficiency,
    crash_correlation_drawdown,
    portfolio_kelly_allocation,
    normalize_funding_rate,
    funding_carry_apr,
    slippage_breakeven_bps,
)

# 1. Deduplicate TradingView 2-row CSV & audit DSR + Walk-Forward + Slippage Breakeven
trades = parse_tradingview_trades("tradingview_export.csv")
pnls = [t["pnl"] for t in trades]
split = int(len(pnls) * 0.7)
print(deflated_sharpe_ratio(pnls, trials=50))
print(walk_forward_efficiency(pnls[:split], pnls[split:]))
print(slippage_breakeven_bps(pnls, avg_notional_usd=4000.0))

# 2. Simulate Multi-Bot Crisis Correlation Spike (Calm ρ=0.15 -> Crash ρ=0.70)
bots = [
    {"name": "BTC_Trend", "win_rate": 0.44, "payoff_ratio": 2.3, "risk_pct": 1.0},
    {"name": "ETH_Revert", "win_rate": 0.56, "payoff_ratio": 1.4, "risk_pct": 1.0},
    {"name": "Perp_Carry", "win_rate": 0.70, "payoff_ratio": 1.1, "risk_pct": 0.8},
]
print(crash_correlation_drawdown(bots, normal_corr=0.15, crisis_corr=0.70))
print(portfolio_kelly_allocation(bots, avg_correlation=0.15))

# 3. Normalize Kraken Absolute USD/hr Funding & Audit 4-Leg Spot+Perp Carry
kr = normalize_funding_rate(2.45, interval_hours=1.0, quote_mode="usd_per_unit_hour", mark_price=96000.0)
print(funding_carry_apr(funding_rate=kr["rate_1h"], interval_hours=1.0, notional_usd=20000.0, perp_leverage=2.0))
```

---

## 9 Interactive Browser Calculators (Free · Zero Tracking)
- **[Execution Slippage, Maker/Taker Fee Drag & Breakeven Calculator (NEW)](https://deskgpt123-blip.github.io/quant-risk-calculator/slippage-breakeven/)**
- **[Multi-Strategy Portfolio Kelly & Correlation Allocator](https://deskgpt123-blip.github.io/quant-risk-calculator/portfolio-kelly-sizer/)**
- **[TradingView & Exchange CSV Quick Auditor (Paste/Drop CSV Locally)](https://deskgpt123-blip.github.io/quant-risk-calculator/csv-audit-guide/)**
- **[Perpetual Funding Rate & Cash-and-Carry APR Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/funding-fee-apr/)**
- **[Position Size, Kelly & Streak Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/)**
- **[Backtest Overfitting & Deflated Sharpe (DSR) Calculator](https://deskgpt123-blip.github.io/quant-risk-calculator/backtest-sanity/)**
- **[Prop-Firm Challenge Pass Probability & Optimal Sizing Simulator](https://deskgpt123-blip.github.io/quant-risk-calculator/prop-firm-challenge/)**
- **[Drawdown Recovery & Risk-of-Ruin Monte Carlo](https://deskgpt123-blip.github.io/quant-risk-calculator/drawdown-recovery/)**
- **[Crypto Futures Liquidation & Max Safe Leverage](https://deskgpt123-blip.github.io/quant-risk-calculator/liquidation-price/)**

## Full Offline HTML + SVG Audit Suites (20% Off Reader Code `QUANT20`)
Upgrade to complete offline HTML report generators (EN/KO, zero `pip install`, UTF-8/CP949 CSV auto-detection):
- **[Free Starter CLI v1.1 + TradingView Pine Script v5 Risk HUD ($0+)](https://desksage.gumroad.com/l/quant-starter-cli)** — Free instant download.
- **[4-in-1 Quant Trader Complete Audit Suite v2.1 ($23.20 w/ `QUANT20` — Reg. $29 · $76 Separate Value)](https://desksage.gumroad.com/l/quant-complete-audit-suite/QUANT20)** — All 4 offline HTML report generators (5 CLIs):
  1. **[Backtest Guard Kit v1.0 ($15.20 w/ `QUANT20`)](https://desksage.gumroad.com/l/backtest-overfit-guard/QUANT20)** ([Sample HTML](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-overfit-report.html))
  2. **[QuantTrade Audit Kit v1.1 ($15.20 w/ `QUANT20`)](https://desksage.gumroad.com/l/quanttrade-audit-kit/QUANT20)** ([Sample HTML](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-report.html))
  3. **[PropFirm Guard Kit v1.0 ($15.20 w/ `QUANT20`)](https://desksage.gumroad.com/l/prop-firm-challenge-kit/QUANT20)** ([Sample HTML](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-prop-report.html))
  4. **[Crypto Carry & Multi-Bot Portfolio Guard Kit v1.0 ($15.20 w/ `QUANT20`)](https://desksage.gumroad.com/l/crypto-carry-portfolio-kit/QUANT20)** ([Sample HTML](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-carry-portfolio-report.html))

---

## Need Hands-Off Execution or Custom Quant Engineering? (`/hire/` Async Contract Desk)
Don't want to wire up custom pipelines or debug Pine Script v5 look-ahead bias yourself? Commission our **100% Asynchronous Quantitative Contract Desk** (zero calls/meetings, fixed-price turnkey ZIP delivery):
- **[Done-For-You Strategy, Backtest & Prop-Firm Risk Audit ($49 USD · 24h Async)](https://desksage.gumroad.com/l/dfy-strategy-risk-audit)** — Submit your TradingView / MT4 / MT5 / Exchange CSV or Gist link + target prop-firm rules; receive a cleansed dataset, DSR & `+0..+40 bps` slippage audit, 2,000-run block Monte Carlo, EV-optimal prop risk `%`, and bespoke HTML+JSON package ([View Full Sample $49 Deliverable HTML](https://deskgpt123-blip.github.io/quant-risk-calculator/sample-dfy-audit-deliverable.html)).
- **[Custom Pine Script v5 / Python Backtester & Data Automation Build ($99 USD · 24–48h Async)](https://desksage.gumroad.com/l/custom-quant-python-build)** — Zero-lookahead Pine v5 <-> Python conversion, custom event-driven backtester + HTML tearsheet, or public market/funding/OHLCV data cleaner with `--selftest` verification.
- **[Free Pre-Order Feasibility Review & Mini Sample Quote ($0)](https://github.com/deskgpt123-blip/quant-metrics-lite/issues/new?template=custom_work_request.yml)** · **[Contract Desk Overview (`/hire/`)](https://deskgpt123-blip.github.io/quant-risk-calculator/hire/)**

Educational quantitative analytics only — not financial advice.
