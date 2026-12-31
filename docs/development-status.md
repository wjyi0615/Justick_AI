# Development status — 2026-12-15

## Verified baseline

[PR #1](https://github.com/wjyi0615/Justick_AI/pull/1) merged into main as `020a7ba91cba6c84ab40872c833ac030e5bb6ed0`.
- [ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342029), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342054), and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132) passed at PR head `439f526`.
- 12 crop/grade series, 36 evaluation combinations; 25/36 had lower MAE than persistence (not an accuracy percentage).
- Browser interactions and mobile layout passed. [Evidence artifact](https://github.com/wjyi0615/Justick_AI/actions/runs/48500342132/artifacts/16379522795).

## Original React + Vite UI — merged

[PR #4](https://github.com/wjyi0615/Justick_AI/pull/4) merged into main as [`11b3d22`](https://github.com/wjyi0615/Justick_AI/commit/11b3d22eaadabed7f94b01c61eb839b9d6e23e0f) (squash, merge pinned to PR head `ff57bed`, base `2608d7a` = main at merge time, mergeable state clean). Restores the original team's styling, assets and font; see [frontend restoration](frontend-restoration.md).
- [Rebuild ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48505021732), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48505023926) and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48505026450) (backend, frontend, compose, Integration gate) passed at PR head `ff57bed`. [Evidence artifact](https://github.com/wjyi0615/Justick_AI/actions/runs/48505026450/artifacts/16383775630).
- Local check of `ff57bed`: 8 tests passed, 2 optional XGBoost tests skipped; Vite build passed; historical batch published all 12 crop/grade series.
- Eight images and the NotoSansKR font match original `Justick_front` commit `f2a2d37` byte for byte. Weather/retail unavailable labels and historical date notices intentionally differ from the original.
- Earlier approximate frontend [PR #3](https://github.com/wjyi0615/Justick_AI/pull/3) closed as superseded; branch `feat/original-frontend` kept.

## rebuild/ refactor — merged

[PR #6](https://github.com/wjyi0615/Justick_AI/pull/6) merged into main as [`8a5171b`](https://github.com/wjyi0615/Justick_AI/commit/8a5171b73007540af479ad776c55c09603192ad0) (squash, pinned to PR head `6079a28`, base `9b4841a`). Model keys live in one `MODELS` table; grades and the default data directory are defined once.
- [Rebuild ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/48531752545), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/48531752532) and [integrated CI](https://github.com/wjyi0615/Justick_AI/actions/runs/48531752438) passed at `6079a28`.
- Outputs matched main byte for byte for all 12 series, an XGBoost run, a model comparison and a batch publish, normalized for run IDs and code hashes. The equivalence script was not committed.

## Live data, daily site, MLflow and promotion — merged

All merged by squash, pinned to the PR head, after the 6 checks (test, compare, backend, frontend, compose, Integration gate) passed.

| PR | Commit | Change |
| --- | --- | --- |
| [#8](https://github.com/wjyi0615/Justick_AI/pull/8) | `fd48f34` | `AGENTS.md`: pstack working style and multi-agent rules |
| [#9](https://github.com/wjyi0615/Justick_AI/pull/9) | `28690cd` | katSale API ingestion (Garak, 6 crops, special/high) |
| [#10](https://github.com/wjyi0615/Justick_AI/pull/10) | `8f88cd5` | Daily workflow: ingest, train, static export, GitHub Pages |
| [#11](https://github.com/wjyi0615/Justick_AI/pull/11) | `bf692b2` | Resume ingestion from stored days; no deploy with a gap |
| [#12](https://github.com/wjyi0615/Justick_AI/pull/12) | `fa68121` | Retry transport errors and 5xx |
| [#13](https://github.com/wjyi0615/Justick_AI/pull/13) | `b7a3e46` | Exclude settlement corrections (negative prices) |
| [#14](https://github.com/wjyi0615/Justick_AI/pull/14) | `a5643cd` | Skip series too sparse to evaluate |
| [#15](https://github.com/wjyi0615/Justick_AI/pull/15) | `ab56f5a` | Second schedule at 12:31 KST |
| [#16](https://github.com/wjyi0615/Justick_AI/pull/16) | `491202d` | Forecasts on weekly and monthly charts |
| [#17](https://github.com/wjyi0615/Justick_AI/pull/17) | `5eda9f3` | Onion shown as special grade only |
| [#18](https://github.com/wjyi0615/Justick_AI/pull/18) | `46af763` | MLflow tracking (SQLite on `mlflow-data`) |
| [#19](https://github.com/wjyi0615/Justick_AI/pull/19) | `bbafc2a` | Promotion gate and registry `champion` alias |

## Site, model selection and explanations — merged

Same merge rule as above (squash, pinned to the PR head, all checks passed).

| PR | Commit | Change |
| --- | --- | --- |
| [#20](https://github.com/wjyi0615/Justick_AI/pull/20) | `fe6f2ee` | README leads with the live pipeline, numbers and operating fixes |
| [#21](https://github.com/wjyi0615/Justick_AI/pull/21) | `091d4ef` | Numbers after the 2022–2024 backfill |
| [#22](https://github.com/wjyi0615/Justick_AI/pull/22), [#23](https://github.com/wjyi0615/Justick_AI/pull/23) | `8d5da28`, `642bbab` | Repository renamed to `nongsan-forecast` and back; links restored |
| [#24](https://github.com/wjyi0615/Justick_AI/pull/24) | `f887415` | Daily/weekly/monthly price table under the chart |
| [#25](https://github.com/wjyi0615/Justick_AI/pull/25) | `3ba3b46` | Thin trading days flagged (intake ≤ 50% of the usual) |
| [#26](https://github.com/wjyi0615/Justick_AI/pull/26) | `94c1cd6` | Live weather (Open-Meteo) and wrapping price cards |
| [#27](https://github.com/wjyi0615/Justick_AI/pull/27) | `b640ca2` | Prices on the first screen; placeholders removed |
| [#28](https://github.com/wjyi0615/Justick_AI/pull/28) | `6fd64e7` | 7-day forecast and 30-day sparkline on the home cards |
| [#29](https://github.com/wjyi0615/Justick_AI/pull/29) | `20f92a6` | Visible reason when a card's forecast is withheld |
| [#30](https://github.com/wjyi0615/Justick_AI/pull/30) | `10ecb9e` | Logo inside a slim header bar |
| [#31](https://github.com/wjyi0615/Justick_AI/pull/31) | `cbe8cff` | Stock-style chart (Lightweight Charts): ranges, candles, intake pane, forecast fan; `/api/history` |
| [#32](https://github.com/wjyi0615/Justick_AI/pull/32) | `dbb196a` | Published model chosen per horizon |
| [#33](https://github.com/wjyi0615/Justick_AI/pull/33) | `51925da` | DLinear and LSTM candidates through the same gate |
| [#34](https://github.com/wjyi0615/Justick_AI/pull/34) | `1ac290e` | [Decision 0001](decisions/0001-model-candidates.md): candidates, EWC and the April–June window not reproduced |
| [#35](https://github.com/wjyi0615/Justick_AI/pull/35) | `47ae223` | LSTM kept out of the daily run (training about 30 s → 11 min) |
| [#36](https://github.com/wjyi0615/Justick_AI/pull/36) | `5ce0ae6` | Horizons 1–7, 14 and 28 days, gated per block (1–7, 14, 28) |
| [#37](https://github.com/wjyi0615/Justick_AI/pull/37) | `a1fe986` | Forecast explanations by input group (tree SHAP, exact DLinear terms) |
| [#38](https://github.com/wjyi0615/Justick_AI/pull/38) | `664eac0` | Unused recharts graph removed; docs refreshed |
| [#39](https://github.com/wjyi0615/Justick_AI/pull/39) | `4cbe2ba` | Forecast log on `forecast-log`, `/api/performance`, "예측 실적" section (backtest and live apart) |
| [#40](https://github.com/wjyi0615/Justick_AI/pull/40) | `9f03509` | Walk-forward windows and a recent-window veto ([decision 0002](decisions/0002-walk-forward.md)) |
| [#41](https://github.com/wjyi0615/Justick_AI/pull/41) | `43fc655` | Data quality per series; forecast log rows point to MLflow runs |
| [#42](https://github.com/wjyi0615/Justick_AI/pull/42) | `c8620f0` | GitHub issue alerts on the Garak market calendar; ingest failure no longer blocks deploy; `watchdog.yml` |
| [#43](https://github.com/wjyi0615/Justick_AI/pull/43) | `5af49da` | The latest week is fetched again (settlement corrections) |
| [#44](https://github.com/wjyi0615/Justick_AI/pull/44) | `b10c36a` | 2026-12-12 recorded as a near-closure day, not a partial fetch |
| [#45](https://github.com/wjyi0615/Justick_AI/pull/45) | `0d15cc8` | Near-closure days left out of training and forecasts ([decision 0003](decisions/0003-near-closure-days.md)) |
| [#46](https://github.com/wjyi0615/Justick_AI/pull/46) | `2ec5858` | `item-survey.yml`: every Garak item surveyed to choose crops to add |
| [#47](https://github.com/wjyi0615/Justick_AI/pull/47) | `4eb7015` | 대파·양배추·풋고추·상추 fetched into `market-data` (not trained) |
| [#49](https://github.com/wjyi0615/Justick_AI/pull/49) | `ea2eba8` | Unified produce icons, four new ones (Codex) |
| [#50](https://github.com/wjyi0615/Justick_AI/pull/50) | `228ecab` | Icons at 256 px |
| [#51](https://github.com/wjyi0615/Justick_AI/pull/51) | `6667823` | Crop registry `rebuild/crops.py`; the site builds its lists from `/api/catalog` (outputs and screenshots identical to main) |
| [#52](https://github.com/wjyi0615/Justick_AI/pull/52) | `937e523` | 대파·양배추·상추 (특) and 풋고추 (상·특) trained and shown; near closures judged over all ten crops |
| [#54](https://github.com/wjyi0615/Justick_AI/pull/54) | `b0308e0` | `rebuild/justick.py` split into `data`, `models`, `evaluate`, `record` and the runner (outputs identical to main) |
| [#55](https://github.com/wjyi0615/Justick_AI/pull/55) | `4fdaed1` | Alerts, data quality and the market calendar moved to `app/ops` |
| [#56](https://github.com/wjyi0615/Justick_AI/pull/56) | `9c89015` | A failed katSale fetch alerts only on the second failure in a row |
| [#57](https://github.com/wjyi0615/Justick_AI/pull/57) | `4d168e1` | Main page: group filter (잎채소·뿌리채소·열매채소) in place of the icon row; icons on each card and the detail title |
| [#58](https://github.com/wjyi0615/Justick_AI/pull/58) | `0bbe9d7` | Link previews: description and Open Graph tags, `og.png` (1200×630) |
| [#59](https://github.com/wjyi0615/Justick_AI/pull/59) | `d276758` | 특 is the default grade on the main page, in search and in links |
| [#60](https://github.com/wjyi0615/Justick_AI/pull/60) | `6bdb539` | A katSale request retries for about 10 minutes (was 2.5) |
| [#61](https://github.com/wjyi0615/Justick_AI/pull/61) | `4088c18` | One styling system: plain CSS per component; Bootstrap, react-bootstrap and styled-components removed (CSS 241 KB → 15 KB) |
| [#63](https://github.com/wjyi0615/Justick_AI/pull/63) | `ea2821c` | README rewritten for 10 crops; operations detail moved to `docs/operations.md`, the 2025 original to `docs/capstone-2025.md` |
| [#66](https://github.com/wjyi0615/Justick_AI/pull/66) | `b0b8943` | MLflow store moved from the `mlflow-data` branch to S3 (`infra/mlflow-store.yaml`, Sydney, scoped IAM user key; [decision 0004](decisions/0004-mlflow-store-s3.md)) with 7-day candidate-run retention. Credentials and the one-time seed from `mlflow-data` verified in [run 50093628579](https://github.com/wjyi0615/Justick_AI/actions/runs/50093628579) (publish off); first upload comes with the next training run |
| [#68](https://github.com/wjyi0615/Justick_AI/pull/68) | `4cd6c5a` | Old candidate runs are archived to `mlflow/archive/` in S3 instead of deleted; first S3 upload verified in [run 50196465009](https://github.com/wjyi0615/Justick_AI/actions/runs/50196465009) (34.4 MB) |
| [#69](https://github.com/wjyi0615/Justick_AI/pull/69) | `119d35d` | Fetch checks reachability first and retries on a new runner (some runner IPs never reach katSale; [decision 0005](decisions/0005-blocked-runners.md)) |
| [#80](https://github.com/wjyi0615/Justick_AI/pull/80) | `ea1a451` | Usual price for the season (`/api/usual`): a line on the main cards when the gap is over 20%, one summary with a column per year on the detail page. Deployed in [run 51937629091](https://github.com/wjyi0615/Justick_AI/actions/runs/51937629091) (data through 2026-12-25) and checked on the live site |
| [#82](https://github.com/wjyi0615/Justick_AI/pull/82) | `ba21733` | A page file per crop and grade with its own title, and `sitemap.xml`, so detail addresses no longer answer 404 on Pages. Deployed in [run 51942263084](https://github.com/wjyi0615/Justick_AI/actions/runs/51942263084) |
| [#84](https://github.com/wjyi0615/Justick_AI/pull/84) | `db5e08a` | Google Search Console ownership file. Deployed in [run 51947703209](https://github.com/wjyi0615/Justick_AI/actions/runs/51947703209) |
| [#85](https://github.com/wjyi0615/Justick_AI/pull/85) | `92b0088` | Prices as plain HTML in the item pages and the home page, for search engines that do not run the app. Deployed in [run 51955613327](https://github.com/wjyi0615/Justick_AI/actions/runs/51955613327) (data through 2026-12-25) and checked on the live site |
| [#88](https://github.com/wjyi0615/Justick_AI/pull/88) | `38b9893` | Announcements of the Ministry of Agriculture about the crops: collected daily into `policies.json` on `market-data`, a `/policy` page, and the latest two on the home and crop pages. Deployed in [run 52060506384](https://github.com/wjyi0615/Justick_AI/actions/runs/52060506384) (17 announcements, 2026-10-13 to 12-23) and checked on the live site. The [first run](https://github.com/wjyi0615/Justick_AI/actions/runs/52060293250) got a runner that cannot reach data.go.kr and handed over to a new one |
| [#92](https://github.com/wjyi0615/Justick_AI/pull/92) | `1fd3618` | Home page: nothing overflows or misaligns between phone and desktop widths |
| [#93](https://github.com/wjyi0615/Justick_AI/pull/93) | `e76a380` | Phones show crops as a one-row list |
| [#94](https://github.com/wjyi0615/Justick_AI/pull/94) | `691f170` | Font as WOFF2, 6.2 MB → 0.2 MB (`app/frontend/fonts.py`) |
| [#95](https://github.com/wjyi0615/Justick_AI/pull/95) | `316c7ab` | 7-day forecast at the top of the crop page; a forecast's change is measured from the latest price |
| [#96](https://github.com/wjyi0615/Justick_AI/pull/96) | `2316235` | Visit counts at GoatCounter (`justick`), no cookies |
| [#97](https://github.com/wjyi0615/Justick_AI/pull/97) | `040529e` | The site keeps updating without the experiment store; separate alert |
| [#91](https://github.com/wjyi0615/Justick_AI/pull/91) | `944344f` | "최근 5일" named beside the usual price; near-closure days left out of the live record |
| [#90](https://github.com/wjyi0615/Justick_AI/pull/90) | `30323cc` | Price and tariff announcements from the finance ministry |
| [#99](https://github.com/wjyi0615/Justick_AI/pull/99) | `c53af4f` | Main page loads one data file (`/api/home/{grade}`): 32 files and 168 KB → 3 files and 13 KB. Not checked on the live site yet |
| [#98](https://github.com/wjyi0615/Justick_AI/pull/98) | `7a07295` | From 13 crops on, a day is fetched whole and split by crop ([decision 0006](decisions/0006-fetch-by-day.md)); 10 crops are fetched as before. Checks: [integrated](https://github.com/wjyi0615/Justick_AI/actions/runs/52942936824), [ML pipeline](https://github.com/wjyi0615/Justick_AI/actions/runs/52942936816), [model comparison](https://github.com/wjyi0615/Justick_AI/actions/runs/52942936767) |
| [#101](https://github.com/wjyi0615/Justick_AI/pull/101) | `441d60b` | `compare` runs the 10-minute historical comparison only when `rebuild/`, `data/` or its workflow changed; the job and its unit tests still run on every PR. [Full run on the PR](https://github.com/wjyi0615/Justick_AI/actions/runs/52946592505) |

Latest verified deploy: [run 49577928018](https://github.com/wjyi0615/Justick_AI/actions/runs/49577928018) at `5af49da` (scheduled; data through 2026-12-15, 54 crop-days fetched including the refetched week), site https://wjyi0615.github.io/Justick_AI/

- 11 of 12 series published; onion/HIGH skipped (1 test sample in the latest 90 days).
- 33 blocks (11 series × 1–7, 14, 28). Registry champions: XGBoost 11, HGB 10, DLinear 5, persistence 7 (7 blocks re-decided under walk-forward).
- Training and evaluation with three candidates and five walk-forward windows: 61 s in Actions ("Train and publish" step), about 25 s before walk-forward.
- `forecast-log` branch created by this run: 352 rows as of 2026-12-14.
- `mlflow.db` is about 13 MB (2.7 MB gzipped); the `mlflow-data` branch pack is about 4 MB after 23 commits.
- Registry names are `justick-{crop}-{grade}-h{1-7|14|28}`. The earlier `justick-{crop}-{grade}`, `-h1` and `-h7` names are kept as history and no longer updated.

## Data state

`market-data` holds 2018-01-03 to 2026-12-16 without gaps for all ten crops (the four new ones backfilled 2026-12-16..17, [run 49946818931](https://github.com/wjyi0615/Justick_AI/actions/runs/49946818931)). Onion HIGH is sparse and skipped; radish HIGH has fewer trading days than the other series. katSale values differ from the 2025 NongNet snapshot in `data/Data_250610`, so the two sources are not mixed.

## Next steps

- Alerts: the first scheduled run ([49577928018](https://github.com/wjyi0615/Justick_AI/actions/runs/49577928018)) and a manual watchdog ([49580740514](https://github.com/wjyi0615/Justick_AI/actions/runs/49580740514)) ran with every alert quiet; no issue opened yet.
- Near-closure days left out of training and forecasts: in progress ([decision 0003](decisions/0003-near-closure-days.md)).
- Automatic hold on live error: [#87](https://github.com/wjyi0615/Justick_AI/pull/87) is open and deliberately not merged. Replayed on the first nine as-of days, every rule that held anything would have made the site worse; run it again in mid-January 2027 and merge or close it then.
- As of 2026-12-29 the site is left running as it is: no new features planned. Next look in mid-January 2027, for #87 and the live record.
- More crops: before adding them, show crops without a forecast (price only). The home page's data is one file since #99. Announcement tagging already keeps overlapping names apart (배/배추, 고추/풋고추).
- katSale returned `504 SERVICETIMEOUT_ERROR` for every settlement query from 2026-12-18 ~19:00 KST (probe on 2026-12-19: gateway answers, provider does not); runs kept deploying on stored data. Recovered; #70 closed on 2026-12-21.
- Scheduled runs often start hours late; manual dispatch is still used.
- MLflow store in S3 since #66: check the first upload and file size after the next training run; delete the `mlflow-data` branch only after the S3 store has run for a while (needs owner approval). Rotate the S3 key by 2027-03-18.

Known limits: no original Spring/MySQL deployment; daily retraining from scratch, no EWC; no original checkpoint reproduction. Model files are not stored; registry versions point to a model configuration plus the recorded data and code commits.
