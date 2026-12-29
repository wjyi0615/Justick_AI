# 0006 — Run the live hold in shadow before applying it

Status: accepted, 2026-12-27

## Context

The promotion gate compares models with the last price on past windows only. The live record
(as-of days 2026-12-14 to 12-25, near-closure days left out) says the published forecasts are
slightly worse than the last price so far: 14.2% against 13.5% mean error over 297 forecasts,
all from the 1–7 day block. The obvious fix is to hold a block whose live error stays above
the last price.

## Experiment

Replaying that rule over the same days, using only prices known on each day (measured):

| Results for at least | Hold above | Forecasts scored | Model error | Last price error |
| --- | --- | --- | --- | --- |
| 3 days | 100% | 68 | 11.8% | 13.9% |
| 3 days | 120% | 39 | 14.4% | 16.3% |
| 5 days | 110% | 14 | 14.5% | 24.3% |

Every rule that held anything would have made the site worse: the forecasts it held turned out
closer than the last price. The sample is small (nine as-of days, overlapping horizons), so this does not
show that a live hold is a bad idea, only that there is no evidence yet for switching one on.

## Decision

- Record, do not apply. `app/ops/live_hold.py` rebuilds `live_hold.csv` from the forecast log
  and stored prices in every daily run; a failure there cannot stop the site.
- Count as-of days with a result, not forecasts: one day's horizons share the same start price.
- Judge a model on its own forecasts, published or not, over its last 20 as-of days, so a held
  block keeps a record and can come back.
- Compare nine rules side by side instead of trusting one. `would_hold` marks the provisional
  one (5 days, 110%), which is a guess.

## When to switch it on

Review in mid-January 2027. Apply a rule only if the forecasts it would have held were worse
than the last price, over at least 100 scored forecasts and more than one crop. The 28-day
block has no results before 2027-01-11, so it needs a later review.

## Limits

Settlements are corrected for up to a week, so a replayed decision can differ slightly from
what the same day's run saw. Choosing the best of nine rules on this record favours that rule.
