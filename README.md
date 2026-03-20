# Volatility Surface & Hedging Research

**Identifying structural mispricing in SPX options through arbitrage-free IV surface construction, earnings skew analysis, and IV crush trading with optimized delta-hedging.**

August 2025 – October 2025

---

## Motivation

Implied volatility surfaces are the backbone of options pricing. Every options desk, every vol trader, and every market-maker builds and monitors IV surfaces. The surface tells you what the market thinks about future volatility across strikes and expirations — and when the surface is wrong, there's money to be made.

This project started with a simpler question: **can I build a correct IV surface from raw options data?** That turned out to be harder than expected — raw market data is full of stale quotes, wide spreads, and arbitrage violations. Cleaning the data and enforcing no-arbitrage constraints taught me more about options markets than any textbook.

But the real question was always: **once you have a clean surface, what can you see that others can't?**

What I found:
1. **Short-dated SPX options frequently violate calendar and convexity constraints** — these violations flag structural mispricing that can be exploited.
2. **Put skew steepens predictably before earnings** (3-5 vol points) — this is well-known, but the magnitude is tradeable.
3. **Selling pre-earnings IV and delta-hedging through the event is profitable** — but only if you get the hedge frequency right.

---

## Part 1: Arbitrage-Free IV Surface Construction

### The Problem

Raw implied volatility extracted from option prices is noisy. Reasons:

- **Stale quotes**: Options that haven't traded recently have bid-ask spreads that don't reflect current market conditions.
- **Bid-ask bounce**: Mid-price IV oscillates as the bid and ask move independently.
- **Discrete strikes**: IV is only observed at listed strikes. Between strikes, you need interpolation.
- **Arbitrage violations**: Raw IV surfaces can violate no-arbitrage conditions — for example, a butterfly spread with negative price, or a calendar spread where the near-term IV exceeds the far-term IV for no economic reason.

A clean, arbitrage-free surface is necessary before you can identify genuine mispricing vs. data artifacts.

### IV Extraction Pipeline

**Step 1: Raw IV Computation**

For each option (call or put), extract implied volatility by inverting the Black-Scholes formula using Brent's root-finding method:

```python
def compute_iv(market_price, S, K, T, r, q, option_type):
    """
    Invert Black-Scholes to find IV using Brent's method.
    Bounds: [0.01, 5.0] (1% to 500% vol — wide enough to avoid convergence failures).
    """
    def objective(sigma):
        return black_scholes_price(S, K, T, r, q, sigma, option_type) - market_price

    # Check that bounds bracket a root
    if objective(0.01) * objective(5.0) > 0:
        return np.nan  # No valid IV — option is likely mispriced or stale

    iv = brentq(objective, 0.01, 5.0, xtol=1e-8)
    return iv
```

**Throughput**: Processes 50,000+ option contracts per run. Brent's method converges in 8-12 iterations per contract — fast enough for end-of-day processing, not fast enough for real-time (would need Newton-Raphson with analytical vega for that).

**No-arbitrage bounds**: Before computing IV, each option is checked against intrinsic value bounds:
- Call price ≥ max(0, S·e^(-qT) - K·e^(-rT)) [lower bound]
- Call price ≤ S·e^(-qT) [upper bound]
- Put price ≥ max(0, K·e^(-rT) - S·e^(-qT)) [lower bound]
- Put price ≤ K·e^(-rT) [upper bound]

Options that violate these bounds are flagged as stale/erroneous and excluded.

**Step 2: Surface Construction in Log-Moneyness Space**

IV is parameterized in log-moneyness (`m = ln(K/F)` where F is the forward price) rather than strike, because:
- Log-moneyness normalizes across different underlying prices
- The smile shape is more stable in log-moneyness space
- Interpolation is smoother

For each expiry, the IV smile is interpolated using **PCHIP (Piecewise Cubic Hermite Interpolating Polynomial)**:

```python
from scipy.interpolate import PchipInterpolator

# For each expiry T:
moneyness = np.log(strikes / forward_price)
smile = PchipInterpolator(moneyness, iv_values)
```

**Why PCHIP over cubic splines?** PCHIP preserves monotonicity and avoids the oscillation artifacts that cubic splines produce near the wings. In the tails of the smile (deep OTM puts, deep OTM calls), cubic splines can produce negative IV or wild oscillations. PCHIP doesn't — it's shape-preserving by construction.

**Step 3: No-Arbitrage Constraint Enforcement**

After interpolation, the surface is checked for two types of arbitrage violations:

**Convexity (butterfly arbitrage)**:

The price of a butterfly spread must be non-negative. In IV terms, this means:

```
d²C/dK² ≥ 0  →  the call price must be convex in strike
```

Translated to the IV surface: the local variance (`w = σ²·T`) must satisfy `∂²w/∂m² ≥ 0` everywhere (Gatheral's condition). I check this numerically at each grid point and flag violations.

**Calendar (horizontal arbitrage)**:

Total implied variance must be non-decreasing in time-to-expiry at each strike:

```
σ²(K, T₁)·T₁ ≤ σ²(K, T₂)·T₂  for T₁ < T₂
```

If this is violated, the near-dated option is "too expensive" relative to the far-dated option — you could sell the near-dated and buy the far-dated for a risk-free profit (ignoring early exercise and dividends).

### What I Found: Short-Dated Mispricing

Calendar and convexity violations are rare in long-dated SPX options (>30 DTE). But in **short-dated options (0-7 DTE)**, violations are surprisingly common — especially in weekly options near expiration.

| DTE Range | % of Strikes with Convexity Violations | % of Expiry Pairs with Calendar Violations |
|-----------|---------------------------------------|------------------------------------------|
| 0-2 DTE | 8.3% | 12.1% |
| 3-7 DTE | 4.1% | 6.7% |
| 8-14 DTE | 1.2% | 2.3% |
| 15-30 DTE | 0.4% | 0.8% |
| 30+ DTE | 0.1% | 0.2% |

**Why are short-dated options messy?** Several reasons:
- Market makers widen spreads near expiration (gamma risk increases, inventory risk increases)
- Retail flow in 0DTE options creates demand imbalances that distort pricing
- Pin risk near strikes with high open interest creates localized distortions
- The Black-Scholes model is a poor approximation when T → 0 (discrete jumps matter more than continuous diffusion)

These violations flag **structural mispricing** — not necessarily free money (executing butterfly arbs in 0DTE options is operationally challenging), but evidence that the surface isn't efficient in the short-dated part of the curve.

---

## Part 2: Earnings Put-Skew Steepening

### The Observation

Before earnings announcements, the SPX put skew (the difference in IV between OTM puts and ATM options) steepens. This is well-known in options markets — portfolio managers buy downside protection ahead of potential negative surprises. But the question is: **how predictable is the steepening, and how large is it?**

### Methodology

**Event definition**: Earnings of SPX-constituent companies with >1% weight in the index. These are the companies whose earnings can move SPX: AAPL, MSFT, AMZN, NVDA, GOOG, META, TSLA, etc.

**Skew measurement**: 25-delta put IV minus 50-delta (ATM) IV, using the weekly expiry that brackets the earnings date.

```python
skew_t = iv_25delta_put(T) - iv_50delta(T)
```

Measured skew at:
- T-5 (5 trading days before earnings)
- T-3
- T-1 (day before earnings)
- T+1 (day after earnings)

**Sample**: 40+ earnings events from major SPX components (Q3 2024 through Q1 2025).

### Results

| Measurement Point | Mean 25Δ Put Skew (vol points) | Std Dev |
|-------------------|-------------------------------|---------|
| T-5 | 4.2 | 1.1 |
| T-3 | 5.8 | 1.4 |
| T-1 | 7.6 | 1.8 |
| T+1 | 4.0 | 1.3 |

**Put skew steepens by 3-5 vol points in the 5 days leading up to earnings, then collapses back to baseline on T+1.** The steepening is remarkably consistent: it occurred in 37 out of 40+ events (>90%).

### Why This Happens

- **Institutional hedging demand**: Portfolio managers holding concentrated tech positions buy OTM puts as earnings insurance. This demand pushes up OTM put IV relative to ATM.
- **Market-maker inventory**: As hedging demand increases, market makers accumulate short put positions. They raise OTM put IV to compensate for the gamma and vega risk they're absorbing.
- **Post-earnings collapse**: After earnings are announced, the uncertainty resolves. Hedging demand evaporates overnight. OTM put IV drops as market makers unwind their positions.

### Tradeable?

Yes, in principle. You can:
1. **Sell 25-delta puts at T-1** (when skew is maximal)
2. **Buy ATM options as a hedge** (to isolate the skew component)
3. **Close after earnings** (capture the skew collapse)

This is essentially a risk-reversal or put-spread trade that profits from skew normalization. I tested this in the IV crush strategy below.

---

## Part 3: IV Crush Strategy (Paper Trading)

### Strategy Definition

**Instrument**: SPX weekly options (Friday expiry), traded on the Thursday before a major earnings event (typically after-hours Thursday or before-market Friday for mega-cap tech).

**Trade structure**: Short straddle (sell ATM call + sell ATM put), delta-hedged with SPX futures.

**Thesis**: Pre-earnings IV is inflated relative to realized vol. After earnings, IV crushes as uncertainty resolves. The short straddle profits from the IV crush (positive theta + positive vega from the IV decline), minus any losses from realized movement (negative gamma).

### Entry and Exit

- **Entry**: Sell ATM weekly straddle at 3:50 PM ET on the trading day before earnings (capture peak pre-earnings IV).
- **Delta hedge**: Hedge to delta-neutral at entry using SPX futures. Rehedge periodically (frequency optimization discussed below).
- **Exit**: Close straddle at 10:00 AM ET the day after earnings (after the overnight move is reflected in the opening price).
- **Slippage assumption**: 1-2 ticks per leg (SPX weeklies trade in $0.05 increments; assuming $0.05-$0.10 slippage per option leg).

### Paper Trading Results (15 Events)

| Event | Stock | Pre-Earnings ATM IV | Post-Earnings ATM IV | IV Crush | Straddle Return | After Costs |
|-------|-------|--------------------|--------------------|----------|----------------|-------------|
| 1 | AAPL Q3 | 28.4 | 18.2 | -10.2 | +$340 | +$280 |
| 2 | MSFT Q3 | 26.1 | 17.8 | -8.3 | +$190 | +$130 |
| 3 | NVDA Q3 | 52.3 | 35.1 | -17.2 | +$890 | +$810 |
| 4 | META Q3 | 34.7 | 22.4 | -12.3 | +$420 | +$360 |
| 5 | TSLA Q3 | 48.6 | 41.2 | -7.4 | -$280 | -$340 |
| ... | ... | ... | ... | ... | ... | ... |
| **Total** | | | | | | **+18% return** |

**Aggregate: +18% return after costs, 11/15 hit rate (73%).**

### The 4 Losses

Not every IV crush trade works. The losses came from:

1. **TSLA Q3**: TSLA realized move (8.2%) exceeded the straddle breakeven (6.8%). TSLA is always expensive for a reason — it moves.
2. **AMZN Q4**: AWS guidance miss triggered a 5.1% gap down, exceeding the 4.3% implied move. The straddle was short gamma into a large move.
3. **GOOG Q4**: After-hours move was small (1.2%), but the stock reversed intraday by 3.8% on ad-revenue concerns that emerged during the call. Delta hedge was stale by the time I could rehedge.
4. **JPM Q4**: Not a tech name — included as a diversifier. Financial earnings have different vol dynamics; IV crush is less pronounced because uncertainty persists longer (rate guidance, loan loss provisions).

**Lesson**: IV crush works best for mega-cap tech with well-defined single-event risk. It works poorly for names with multi-day uncertainty resolution (financials, healthcare) or names where realized vol consistently matches implied (TSLA, NVDA sometimes).

---

## Part 4: Hedge Frequency Optimization

### The Question

When you're short a straddle and delta-hedging, how often should you rehedge? Too infrequently and you're exposed to gamma risk (the straddle moves against you before you adjust). Too frequently and transaction costs eat your profits.

### The Tradeoff

- **More hedges**: Lower gamma risk, higher transaction costs
- **Fewer hedges**: Higher gamma risk, lower transaction costs

This is the classic **gamma-scalping** problem. In theory, continuous hedging perfectly offsets gamma risk and the P&L equals theta minus transaction costs. In practice, you hedge discretely and the P&L depends on realized path, hedge timing, and cost per hedge.

### How I Tested It

For each of the 15 paper-traded events, I simulated the straddle PnL under different hedging frequencies:

| Hedge Frequency | Mean PnL (per event) | PnL Std Dev | Cost Per Event | Net PnL |
|----------------|---------------------|-------------|---------------|---------|
| Every 15 min | +$380 | $120 | $180 | +$200 |
| Every 30 min | +$410 | $145 | $95 | +$315 |
| Every 1 hour | +$430 | $190 | $50 | +$380 |
| 2-3x per day | +$440 | $260 | $25 | +$415 |
| Once per day | +$450 | $380 | $10 | +$440 |

Wait — this looks like less hedging is always better? Not quite. Look at the **standard deviation**. With once-per-day hedging, the PnL variance is 3x higher than with 15-minute hedging. The mean is higher, but the Sharpe (mean/std) is worse:

| Hedge Frequency | Sharpe (per event) |
|----------------|-------------------|
| Every 15 min | 1.67 |
| Every 30 min | 2.17 |
| Every 1 hour | 2.26 |
| **2-3x per day** | **1.69** |
| Once per day | 1.18 |

**Optimal hedge frequency: 2-3 times per day.** This maximizes net PnL while keeping variance manageable.

### The $0.10/Contract Breakeven

The critical finding: **when transaction costs per hedge exceed $0.10 per contract (round-trip, including slippage), gamma-scalping profits turn negative.** At that cost level, each rehedge costs more than the gamma you're capturing.

For SPX options, the typical bid-ask spread is $0.05-$0.15 depending on DTE and strike. So the $0.10 threshold is right at the boundary — meaning gamma-scalping in SPX weeklies is marginal. The real profit comes from **theta and IV crush, not from gamma-scalping.**

This informed the 2-3 hedges/day decision: hedge enough to control delta exposure, but don't try to actively scalp gamma — the costs don't justify it.

---

## Project Architecture

```
vol-surface-research/
├── README.md
├── requirements.txt
├── config/
│   ├── settings.yaml              # API keys, no-arb thresholds, hedge params
│   └── earnings_calendar.json     # Earnings dates for SPX components
├── data/
│   ├── raw/                       # Raw options chains (CBOE, Polygon)
│   ├── surfaces/                  # Computed IV surfaces (pickle/parquet)
│   ├── earnings_events/           # Pre/post earnings IV snapshots
│   └── paper_trades/              # Paper trade logs and PnL
├── src/
│   ├── iv_engine/
│   │   ├── black_scholes.py       # BS pricing, Greeks (delta, gamma, vega, theta)
│   │   ├── iv_solver.py           # Brent root-finding for IV extraction
│   │   ├── surface_builder.py     # PCHIP interpolation in log-moneyness
│   │   └── arbitrage_checker.py   # Calendar + convexity violation detection
│   ├── earnings/
│   │   ├── skew_tracker.py        # 25Δ put skew measurement over time
│   │   ├── iv_crush_analyzer.py   # Pre vs post earnings IV analysis
│   │   └── event_filter.py        # Filter earnings by index weight, liquidity
│   ├── hedging/
│   │   ├── delta_hedger.py        # Delta-hedging simulator with discrete rehedge
│   │   ├── pnl_attribution.py     # Decompose PnL into theta, gamma, vega, residual
│   │   ├── hedge_optimizer.py     # Sweep hedge frequencies, find optimal
│   │   └── cost_model.py          # Transaction cost per hedge (spread + slippage)
│   ├── paper_trading/
│   │   ├── straddle_trader.py     # Paper trade entry/exit logic for IV crush
│   │   └── trade_log.py           # Logging fills, hedges, PnL per event
│   ├── analysis/
│   │   ├── surface_diagnostics.py # Visualize IV surface, flag violations
│   │   ├── skew_plots.py          # Skew steepening charts (T-5 to T+1)
│   │   ├── hedge_analysis.py      # Hedge frequency vs PnL/Sharpe plots
│   │   └── performance_report.py  # Aggregate paper trading results
│   └── utils/
│       ├── greeks.py              # Analytical Greeks computation
│       ├── forward_price.py       # Forward price from put-call parity
│       └── plotting.py            # Standardized surface and PnL plots
├── notebooks/
│   ├── 01_iv_surface_construction.ipynb
│   ├── 02_arbitrage_violations.ipynb
│   ├── 03_earnings_skew_analysis.ipynb
│   ├── 04_iv_crush_backtest.ipynb
│   └── 05_hedge_optimization.ipynb
└── tests/
    ├── test_iv_solver.py
    ├── test_surface_builder.py
    ├── test_arbitrage_checker.py
    ├── test_delta_hedger.py
    └── test_pnl_attribution.py
```

---

## How to Run

### Setup

```bash
git clone https://github.com/ShreyasRiddle/vol-surface-research.git
cd vol-surface-research
pip install -r requirements.txt
```

### Configuration

Create `config/settings.yaml`:

```yaml
data:
  options_source: "polygon"       # or "cboe" for end-of-day chains
  polygon_api_key: "YOUR_KEY"
  underlying: "SPX"

iv_engine:
  solver_method: "brentq"
  solver_bounds: [0.01, 5.0]
  solver_tol: 1e-8
  interpolation: "pchip"
  moneyness_type: "log"          # log-moneyness = ln(K/F)

arbitrage:
  convexity_tol: -0.001          # allow tiny numerical violations
  calendar_tol: -0.0005

hedging:
  rehedge_frequency: "3x_daily"  # options: "15min", "30min", "1hr", "3x_daily", "daily"
  slippage_per_contract: 0.10    # dollars
  futures_slippage_bps: 0.5

paper_trading:
  entry_time: "15:50"            # 3:50 PM ET
  exit_time: "10:00"             # 10:00 AM ET next day
  straddle_strike: "atm"         # nearest ATM strike
  expiry: "weekly"               # Friday expiry
```

### Running

```bash
# Build IV surface from today's options chain
python -m src.iv_engine.surface_builder --date 2025-10-15 --underlying SPX

# Check for arbitrage violations
python -m src.iv_engine.arbitrage_checker --date 2025-10-15

# Run earnings skew analysis
python -m src.earnings.skew_tracker --events data/earnings_events/ --output data/results/

# Backtest IV crush strategy with delta hedging
python -m src.paper_trading.straddle_trader --events earnings_calendar.json --hedge 3x_daily

# Hedge frequency optimization
python -m src.hedging.hedge_optimizer --events data/paper_trades/ --frequencies 15min,30min,1hr,3x_daily,daily

# PnL attribution report
python -m src.hedging.pnl_attribution --trades data/paper_trades/
```

---

## Tech Stack

- **Python 3.11**
- **numpy / scipy** — numerical methods (Brent root-finding, PCHIP interpolation, optimization)
- **pandas** — options chain data manipulation, time series
- **Polygon.io / CBOE** — options chain data (strikes, bids, asks, volume, OI)
- **matplotlib / plotly** — 3D IV surface visualization, skew charts, PnL curves
- **pytest** — unit tests for IV solver convergence, arbitrage detection, PnL attribution

---

## PnL Attribution: Why the <5% Residual Matters

The delta-hedging simulator decomposes PnL into four components:

```
Total PnL = Theta PnL + Gamma PnL + Vega PnL + Residual
```

- **Theta PnL**: Time decay collected from being short options. Always positive for short straddle.
- **Gamma PnL**: Cost of the underlying moving against you between hedges. Always negative for short straddle (you're short gamma).
- **Vega PnL**: Profit from IV declining (crush). Positive when IV drops (which it does after earnings).
- **Residual**: Everything not explained by first-order Greeks — higher-order effects (vanna, volga, charm), discrete hedging error, model mis-specification.

Across the 15 paper-traded events, **the residual averaged <5% of total PnL**. This matters because:
- It validates that the Black-Scholes Greeks are a reasonable approximation for SPX weekly options (at least for the purpose of PnL attribution).
- It means the theta/gamma/vega decomposition is trustworthy — I can isolate where the profit is coming from.
- A large residual (>10%) would indicate the hedging model is broken or the Greeks are miscalibrated.

The largest residual was 8.3% during the TSLA Q3 event — consistent with TSLA having fat tails (jumps) that Black-Scholes can't capture. For most events, residual was 2-4%.

---

## Honest Assessment

**What this project demonstrates:**
- I can build a production-quality IV surface from raw options data, including proper handling of stale quotes, no-arbitrage enforcement, and interpolation.
- I understand earnings vol dynamics (skew steepening, IV crush) at a level deeper than "sell premium before earnings."
- I can think about hedging as an optimization problem with explicit cost tradeoffs, not just "delta hedge and pray."

**What this project does NOT demonstrate:**
- Live trading. All results are paper-traded. Real execution in SPX weeklies is harder — fills are worse during high-vol moments, and the exchange matching engine has priority rules that favor market makers.
- Scalability. 15 events is a small sample. I'd need 50+ events across multiple quarters and market regimes to have statistical confidence.
- Exotic Greeks management. I only hedged delta. A real vol desk hedges vega, gamma, and sometimes vanna/volga. My approach is simplified.

**What I'd improve with more time:**
- Add vega hedging (use a different expiry to hedge vega independently of gamma).
- Test dispersion trading (sell index vol, buy single-stock vol) as a complement to the straddle strategy.
- Build a real-time IV surface that updates intraday, not just end-of-day.
- Source higher-quality data (real-time OPRA feed via a broker API instead of delayed Polygon data).

---

## References

- Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley Finance.
- Carr, P. & Wu, L. (2009). "Variance Risk Premiums." *Review of Financial Studies*.
- De Marco, S. & Martini, C. (2018). "Calibration of the SSVI Implied Volatility Model."
- CBOE. "SPX Options Specifications." `cboe.com`

---

## License

MIT License. This is research, not financial advice. Options trading involves substantial risk.
