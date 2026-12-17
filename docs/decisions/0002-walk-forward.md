# 0002 — Walk-forward evaluation and a recent-window veto

Status: accepted, 2026-12-15

## Context

Until now every candidate was evaluated on one fixed holdout, the latest 90 days, and the same
90 days both chose the published model and produced the numbers shown on the site. A score
measured on the window used to choose is optimistic, and one 90-day window makes the choice
depend on whether that season happened to be easy.

## Decision

1. Evaluation is walk-forward on forecast origins (`rebuild.evaluate.Windows`): four 30-day
   selection windows, then the latest 60 days. Each window's model trains only on targets
   known at the window's start; the final forecast model is still refitted on everything.
2. Candidates are ranked on the pooled selection windows (`evaluation` in run metadata).
3. A candidate is published for a block only if it beats persistence on the selection windows
   *and* on the latest 60 days (`report`). Otherwise the block shows persistence with the reason
   "lost to persistence in the recent window".
4. The site's backtest column shows the latest 60 days, labelled "최근 60일 확인 (과거 재현)",
   with a note that the veto makes it slightly optimistic. The live record (forecast log) is
   the unbiased measure.
5. Direction hit rate is shown next to a trend baseline: the change over the seven
   observations before the origin continues.

The 60-day window is longer than a selection window because a 28-day forecast needs its
target inside the window; with 30 days almost no 28-day origins remain.

## Measured (market-data through 2026-12-14, HGB · XGBoost · DLinear, 11 series × 3 blocks)

| | Blocks beating persistence | Mean score of the chosen candidate |
| --- | --- | --- |
| Selection windows (used to choose) | 33 / 33 | 0.84 |
| Latest 60 days (not used to choose) | 22 / 33 | 0.98 |

The gap is the optimism of scoring on the selection data. With the veto, 7 blocks show
persistence (radish high 1–7; sweet potato special 1–7 and 28; tomato high 14; tomato special
1–7, 14, 28); in 4 other blocks a different candidate passed both checks. A daily batch takes
about 57 s locally with two cores, up from about 25 s.

## Alternatives considered

- Select on the selection windows only and report the latest 60 days untouched: the most
  honest number, but publishes models that lost to persistence for the last two months.
- Select on all five windows and report how the selection procedure would have done
  (nested evaluation): the most rigorous, but the model in the backtest column could differ
  from the published one, which is hard to read on the site.
- Weekly backtest beside the daily single holdout: the gate and the shown numbers would come
  from different procedures.

## Revisit when

- The live record has enough matured forecasts to compare with the 60-day numbers.
- More candidates are added: more candidates raise the selection optimism.
