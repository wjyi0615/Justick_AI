# 0005 — Retry the fetch on a new runner, not on the same one

Status: accepted, 2026-12-18

## Context

From 2026-12-16 the katSale fetch failed in about half the daily runs with `httpx.ConnectTimeout`.
Two fixes followed the guess that the API drops connections for a few minutes: #56 raised an
alert only after two failed runs, and #60 stretched retries to about 10 minutes per request.
Neither helped. Fetch durations in the step logs (measured, 15 runs) showed the pattern:

- a run either finished in under a minute or used every retry and failed; a 10-minute retry
  never recovered once inside a run;
- the time of day did not matter; on 2026-12-17 a run failed at 19:26 KST and the next one,
  13 minutes later, succeeded in 26 seconds.

That pointed at the runner, not the clock. Every run gets a new hosted runner with a new public IP.

## Experiment

A temporary workflow started 12 runners twice (24 in all). Each logged its public IP and Azure
region, then tried to connect to `apis.data.go.kr` three times, 20 seconds apart, with no API key.

| Runner | Count | Result |
| --- | --- | --- |
| Azure US regions (eastus, centralus, westus2, ...) | 21 | 20 connected every time in 0.2–0.8 s; 1 (52.173.178.1, centralus) never |
| 3.41.x / 3.42.x, no Azure metadata | 3 | never connected |

Every runner behaved the same on all three attempts. So some runner IPs are never accepted by
katSale (4 of 24, about 17%); the 3.4x.x runners were refused every time. Why they are refused
is on the API's side and not known; the 3.x range is probably not Azure (guess: AWS).

## Decision

- Before fetching, check the connection for 10 seconds and log the runner IP and region. A refused
  runner fails the step at once instead of retrying for 10 minutes.
- If the fetch fails, the run skips training and a `retry` job dispatches the workflow again; the
  new run gets a new runner. At most two retries; the last attempt trains on stored data even if
  its fetch fails, so the site never waits on katSale.
- Requests retry three times (20 and 40 seconds) for genuine server errors.
- The `ingest-failed` alert opens after three failures in a row: one run and both retries.

At 17% per runner, two retries leave about 0.5% of slots without fresh data (estimate, if runners
are independent).

## Consequences

- A refused runner costs about two minutes instead of ten, plus a queued rerun.
- The IP log in every run shows whether the blocked ranges change; if retries start failing
  together, the cause is something else and the alert says so.
- Not chosen: a fixed-IP self-hosted runner or a Korean-region proxy (cost and upkeep for a
  free project), and longer retries (shown not to help).
