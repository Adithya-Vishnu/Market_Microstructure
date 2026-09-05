# Asymmetric-risk equity system — findings (read this before deploying any capital)

**Scope:** long-only, ₹3,000/position, ~₹75 planned risk, 1:3+ R:R, NSE liquid
large-caps. Data: 24 liquid names, ~10.7 years of split/dividend-adjusted **daily**
bars (yfinance). Reproduce with `python -m equity.walkforward`.

**No real orders are placed by any of this. This is not investment advice.**

## 1. Cost reality at ₹3,000 (`equity/costs.py`)

| Segment | Round-trip cost | Breakeven move | % of ₹75 risk |
|---|---|---|---|
| Intraday | ₹6.46 | 0.22% | 9% |
| Delivery | ₹36.24 | 1.21% | 48% |

The flat **~₹22.5 DP charge on every delivery sell** dominates delivery costs at
this size. Intraday (no DP, 0.03% brokerage) is ~6× cheaper.

## 2. Base rates, no model (`equity/labeling.py`, 62,832 setups)

A 1.5×ATR stop / 1:3 target / 10-day hold hits target only **5.6%** of the time
(53% time out near breakeven, 42% stop). Gross expectancy **+0.09 R**; after the
delivery cost drag (0.48 R) → **−0.39 R/trade**. A parameter sweep (stop×RR×hold)
finds **delivery net-negative at every combination** — the cost drag (0.48 R)
exceeds the best gross expectancy anywhere in the grid (0.30 R).

## 3. Out-of-sample walk-forward (`equity/walkforward.py`)

Expanding-window, embargoed, top-10% of setups by model P(target):
- **Mean OOS AUC ≈ 0.55** — a small, real edge, but **unstable**: AUC 0.477 in one
  of five folds; net delivery expectancy positive in only 2 of 5 folds.
- **Pooled OOS net expectancy: delivery −0.146 R (loss); intraday-reference +0.251 R.**

## 4. Monte-Carlo (ruin), ₹75 risk/trade

| Regime | after 100 | after 500 | after 1000 | P(account down @1000) |
|---|---|---|---|---|
| **Delivery (real)** | −₹1,076 | −₹5,486 | **−₹10,925** | **99.8%** |
| Intraday-reference* | +₹1,902 | +₹9,402 | +₹18,851 | 0% |

\*Intraday-reference applies intraday costs to daily-hold outcomes — **hypothetical**;
it is *not* a validated intraday backtest (see limits below). Losing streaks ≥10
occur with high probability over many trades in **both** regimes.

## Verdict

1. **₹3,000 delivery / multi-day swing is a structural loser** — proven OOS and by
   Monte-Carlo. The flat DP charge dooms it regardless of strategy. **Do not deploy.**
2. **Intraday is the only cost-viable regime**, and the edge *might* clear costs
   there — but this is **unvalidated**: Groww gives only ~3 months of 1-min history
   (Yahoo ~60 days), and the edge we found is fold-unstable. It must be **forward
   paper-tested**, not trusted.
3. Options to make delivery viable break the mandate: larger size (₹10k–25k, to
   amortize the flat DP) or higher-volatility (less liquid) names.

**This is the system working:** it says NO TRADE to a negative-expectancy premise
before any real money is at risk.
