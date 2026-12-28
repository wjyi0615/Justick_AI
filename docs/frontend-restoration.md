# Original React + Vite frontend

The UI is adapted from the team's [Cha-nu/Justick_front](https://github.com/Cha-nu/Justick_front/tree/f2a2d37b2ba0b5f41f856779318c5d165fc1bc1e) at `f2a2d37b2ba0b5f41f856779318c5d165fc1bc1e`, with the project owner's permission. The original repository is unchanged.

## Preserved appearance

- Original NotoSansKR Medium font (since 2026-12 as two WOFF2 files, split by `app/frontend/fonts.py`), logo, six produce images and auction image. Font copyright and SIL OFL 1.1 are included in `app/frontend/public/fonts/OFL.txt`.
- Original layout rules (first written as styled-components, now plain CSS beside each component: `MainPage.css`, `PriceCard.css`, `DetailPage.css`, `NavigationBar.css`; Bootstrap, react-bootstrap and styled-components were removed in 2026-12) for the centered introduction/search, 100px produce icons, two-row horizontally scrolling 192×150px price cards, gray market container and two 232px side panels.
- Original detail layout: three 220×280px cards, blue selected border, daily/weekly/monthly buttons, 250px Recharts graph with blue observations and orange predictions.
- Original detail URLs, including `/detail/sweetPotato/high`. Components, API helpers and produce metadata are separated into `components/`, `lib/` and `data/`.

## Integration differences

- Uses the existing same-origin FastAPI `/api` endpoints instead of legacy Spring APIs. No original credentials or weather API key are copied.
- Historical data is labeled by its observation date. The home selector says `최근` rather than implying today's prices. Date labels also remain visible on mobile.
- Weather and retail keep their original positions but explicitly show unavailable data. Unsupported produce cards say service preparation rather than displaying invented prices.
- Intake uses the source data unit; it is not relabeled as tonnes without a verified conversion. Price units retain the original team's crop mapping.
- Daily predictions show only the published 1/7/28 calendar-day targets. Weekly/monthly charts show observations only; no synthetic weekly/monthly forecasts are generated.
- ML evaluation and provenance remain accessible in an expandable panel below the detail graph.
- Links and cards support keyboard access. Small screens retain horizontal category/card scrolling without document overflow. Loading, missing data, request failure/retry and invalid routes have explicit states.

## Run locally

```sh
python3 -m venv .venv
.venv/bin/pip install -r app/requirements.txt
OMP_NUM_THREADS=2 .venv/bin/python -m app.backend.batch
.venv/bin/python -m uvicorn app.backend.api:app_factory --factory --host 127.0.0.1 --port 8000
# In another terminal:
cd app/frontend
npm ci
npm run dev -- --host 127.0.0.1
```

The Vite development proxy forwards `/api` to `127.0.0.1:8000`. Production continues to use the existing Docker Compose/Nginx setup. `npm run build` builds the app; Vite preview alone does not include the backend proxy.

## Verification

`app/tests/browser_smoke.py` uses the real historical API and exercises home/search, both grades, detail links and direct reload, history navigation, price/intake/retail cards, period controls, experiment details, request failure/retry, empty data and invalid routes. It captures desktop (1440px) and mobile (390px) evidence and checks for page errors and mobile overflow.

For visual comparison, the original source was also rendered at 1440px with local historical API fixtures and external requests intercepted. The original's title/search/icon/market geometry was compared with the new screenshots; the difference in unavailable weather and historical labels is intentional. This is visual UI parity, not restoration of the old live backend.
