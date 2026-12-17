# 0003 — Leave near-closure days out of training and forecasts

Status: accepted, 2026-12-16

## Context

On some days the Garak market is closed but katSale still records a handful of trades.
2026-12-12 (Saturday): cabbage special 5.6 t at 14,500 won against 500–1,000 t on other
Saturdays and 7,562 won the day before; radish has no row. Fetching the day again returns the
same, so the data is real. Since 2018 there are 20 such days, mostly Saturdays, over the first six crops; with the four crops added in December 2026 the total covers ten, and 2023-01-21 (the Saturday before 설) drops out at 13.8% of the usual intake, leaving 19.

## Decision

A market day whose total intake over all crops is under 10% of the median of the previous
20 market days is a near closure (`rebuild.justick.near_closures`). The rule only looks at
earlier days, so it gives the same answer in a historical replay and on the day itself.
Near-closure days are left out of training, evaluation and forecasts (as inputs, origins and
targets) and out of the persistence baseline. The published price history keeps them; the
site already marks them as thin days. `batch --keep-near-closures` keeps them, for comparison.

## Measured (market-data through 2026-12-15, HGB · XGBoost · DLinear, 11 series)

Both variants scored on the same days (near-closure origins and targets removed from both):

| Mean block score (model MAE ÷ persistence MAE) | Kept | Left out |
| --- | --- | --- |
| Latest 60 days, 1–7 / 14 / 28 days | 1.022 / 0.979 / 0.945 | 1.014 / 0.983 / 0.935 |
| Selection windows, 1–7 / 14 / 28 days | 0.939 / 0.879 / 0.870 | 0.943 / 0.880 / 0.869 |

Average accuracy barely moves (left out is better in 43% of model × block pairs on the latest
60 days), and the week after a near-closure day is no better (0.953 kept, 0.960 left out).

The reason to leave them out is forecasting *from* such a day. With near-closure days kept,
forecasts whose newest day was one missed by 61% on average (persistence 79%), against 20%
from ordinary days. In the year to 2026-12-15 the newest stored day was a near closure on
12 days, so the site would have published forecasts anchored on a few trades 12 times.

## Revisit when

- The market publishes its closure calendar in a form that can be read; this rule could then
  be replaced by the announced days.
- A crop is added whose volume dominates the total, which would change what "the market" means.
