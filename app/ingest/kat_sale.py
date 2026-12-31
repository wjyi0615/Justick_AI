"""Daily Garak market prices from the aT settlement API (katSale) into *_separated.csv files.

With few crops each is asked for by itself; from WHOLE_DAY_CROPS on, a day is fetched whole and
split by crop, which costs the same however many crops there are (docs/decisions/0006).
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import httpx
import pandas as pd

from rebuild.crops import BY_KEY

API_URL = "https://apis.data.go.kr/B552845/katSale/trades"
GARAK = "110001"
GRADES = {"특": "SPECIAL", "상": "HIGH"}
COLUMNS = ["year", "month", "day", "intake", "avg_price", "gap", "rate"]
KST = timezone(timedelta(hours=9))
FIRST_DAY = date(2018, 1, 1)
LOOKBACK = timedelta(days=7)
# Measured 2026-12-29: eight days took 19.9 s for 10 crops one by one and 25.5 s whole, so the
# whole day wins from 13 crops.
WHOLE_DAY_CROPS = 13
FLUSH_DAYS = 30


Fetch = Callable[[dict], dict]


# Long retries did not help: the failures on 2026-12-16..18 were runners whose IP katSale never
# accepts, which the workflow now detects up front and retries on a new runner. Three attempts
# (waits of 20 and 40 s) cover brief server errors.
def http_fetch(service_key: str, transport: httpx.BaseTransport | None = None,
               attempts: int = 3, backoff: float = 20) -> Fetch:
    client = httpx.Client(timeout=30, transport=transport)

    def get(params: dict) -> httpx.Response:
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = client.get(API_URL, params={"serviceKey": service_key, "returnType": "json", **params})
            except httpx.TransportError:
                if last:
                    raise
            else:
                if response.status_code < 500 or last:
                    return response
            time.sleep(backoff * 2 ** attempt)

    def fetch(params: dict) -> dict:
        response = get(params)
        response.raise_for_status()
        payload = response.json()["response"]
        if payload["header"]["resultCode"] != "0":
            raise RuntimeError(f"katSale error {payload['header']['resultCode']}: {payload['header']['resultMsg']}")
        return payload["body"]

    return fetch


def fetch_day(fetch: Fetch, day: date, crop: str | None = None, page_size: int = 1000) -> list[dict]:
    """One day's Garak settlements: every item, or one crop's."""
    item = BY_KEY[crop] if crop else None
    only = {"cond[gds_lclsf_cd::EQ]": item.large, "cond[gds_mclsf_cd::EQ]": item.medium} if item else {}
    rows, page = [], 1
    while True:
        body = fetch({"pageNo": page, "numOfRows": page_size,
                      "cond[whsl_mrkt_cd::EQ]": GARAK, "cond[trd_clcln_ymd::EQ]": day.isoformat(), **only})
        batch = body["items"]["item"] if body.get("items") else []
        rows += batch
        if not batch or len(rows) >= int(body["totalCount"]):
            return rows
        page += 1


def fetch_crops(fetch: Fetch, day: date, crops: list[str]) -> dict[str, list[dict]]:
    """One day's settlements for each of `crops`, the faster way for that many."""
    if len(crops) < WHOLE_DAY_CROPS:
        return {crop: fetch_day(fetch, day, crop) for crop in crops}
    by_code: dict[tuple[str, str], list[dict]] = {}
    for row in fetch_day(fetch, day):
        by_code.setdefault((row["gds_lclsf_cd"], row["gds_mclsf_cd"]), []).append(row)
    return {crop: by_code.get((BY_KEY[crop].large, BY_KEY[crop].medium), []) for crop in crops}


def daily_prices(rows: list[dict], crop: str, day: date) -> list[dict]:
    """Volume-weighted price per the crop's display unit and traded tonnes, per grade.

    Settlement corrections (nonpositive quantity or amount) are left out.
    """
    unit_kg = BY_KEY[crop].unit_kg
    out = []
    for grade_name, rate in GRADES.items():
        trades = [r for r in rows if r["grd_nm"] == grade_name and r["unit_nm"] == "kg"
                  and float(r["unit_tot_qty"]) > 0 and float(r["totprc"]) > 0]
        kg = sum(float(r["unit_tot_qty"]) for r in trades)
        if kg <= 0:
            continue
        won = sum(float(r["totprc"]) for r in trades)
        out.append({"year": day.year, "month": day.month, "day": day.day,
                    "intake": round(kg / 1000, 3), "avg_price": round(won / kg * unit_kg), "rate": rate})
    return out


def merge_csv(path: Path, rows: list[dict]) -> None:
    frames = [pd.read_csv(path)] if path.exists() else []
    data = pd.concat([*frames, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    data["rate"] = data["rate"].str.upper()
    data = data.drop_duplicates(["year", "month", "day", "rate"], keep="last")
    data = data.sort_values(["rate", "year", "month", "day"]).reset_index(drop=True)
    data["gap"] = data.groupby("rate")["avg_price"].diff().fillna(0).astype(int)
    tmp = path.with_suffix(".tmp")
    data[COLUMNS].to_csv(tmp, index=False)
    tmp.replace(path)


def known_days(path: Path) -> set[date]:
    if not path.exists():
        return set()
    data = pd.read_csv(path, usecols=["year", "month", "day"])
    return {date(y, m, d) for y, m, d in data.itertuples(index=False)}


def ingest(fetch: Fetch, out_dir: Path, start: date | None, end: date, crops=tuple(BY_KEY)) -> int:
    """Fetch each (crop, day) that is missing or recent and merge it. Returns the number of crop-days fetched.

    Days within a week of the latest stored day are fetched again even if stored: a day
    fetched while its night auction was still settling, or later corrected, would otherwise
    stay partial (2026-12-12). Without a start, each crop resumes at that week, or FIRST_DAY.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    needed: dict[str, list[date]] = {}
    for crop in crops:
        done = known_days(out_dir / f"{crop}_separated.csv")
        recent = max(done) - LOOKBACK if done else FIRST_DAY
        first = start or recent
        days = [first + timedelta(days=i) for i in range((end - first).days + 1)]
        needed[crop] = [day for day in days if day not in done or day >= recent]
    # Crops with a long past to fill come last: if that runs into the daily request limit, the
    # others already have today's prices.
    long_ago = end - timedelta(days=30)
    behind = [crop for crop in needed if needed[crop] and needed[crop][0] < long_ago]
    return sum(_ingest_days(fetch, out_dir, {crop: needed[crop] for crop in group})
               for group in ([crop for crop in needed if crop not in behind], behind))


def _ingest_days(fetch: Fetch, out_dir: Path, needed: dict[str, list[date]]) -> int:
    """Oldest day first, so a run that stops halfway leaves no gap before the latest stored day."""
    by_day: dict[date, list[str]] = {}
    for crop, days in needed.items():
        for day in days:
            by_day.setdefault(day, []).append(crop)
    prices: dict[str, list[dict]] = {}

    def save():
        for crop, rows in prices.items():
            merge_csv(out_dir / f"{crop}_separated.csv", rows)
        prices.clear()

    try:
        for count, day in enumerate(sorted(by_day), start=1):
            for crop, rows in fetch_crops(fetch, day, by_day[day]).items():
                found = daily_prices(rows, crop, day)
                if found:
                    prices.setdefault(crop, []).extend(found)
            if count % FLUSH_DAYS == 0:
                save()
    finally:
        save()  # also what was fetched before a failure
    return sum(map(len, needed.values()))


def main():
    yesterday = datetime.now(KST).date() - timedelta(days=1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat, default=yesterday)
    parser.add_argument("--crop", choices=BY_KEY, action="append")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(os.getenv("JUSTICK_STATE", "app-state")) / "market")
    args = parser.parse_args()
    key = os.environ.get("DATA_GO_KR_KEY")
    if not key:
        parser.error("Set DATA_GO_KR_KEY to the data.go.kr service key")
    count = ingest(http_fetch(key), args.out_dir, args.start, args.end, tuple(args.crop or BY_KEY))
    print(f"Fetched {count} crop-days into {args.out_dir}")


if __name__ == "__main__":
    main()
