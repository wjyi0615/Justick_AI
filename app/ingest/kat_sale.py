"""Daily Garak market prices from the aT settlement API (katSale) into *_separated.csv files."""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import httpx
import pandas as pd

API_URL = "https://apis.data.go.kr/B552845/katSale/trades"
GARAK = "110001"
GRADES = {"특": "SPECIAL", "상": "HIGH"}
COLUMNS = ["year", "month", "day", "intake", "avg_price", "gap", "rate"]
KST = timezone(timedelta(hours=9))
FIRST_DAY = date(2018, 1, 1)
LOOKBACK = timedelta(days=7)


@dataclass(frozen=True)
class Item:
    large: str
    medium: str
    unit_kg: int


ITEMS = {
    "cabbage": Item("10", "01", 10),
    "onion": Item("12", "01", 1),
    "potato": Item("05", "01", 20),
    "radish": Item("11", "01", 20),
    "sweetpotato": Item("05", "02", 10),
    "tomato": Item("08", "03", 5),
    # Chosen from the Garak item survey (item-survey.yml, 2025-12-30..2026-12-15): traded on
    # every sampled day, one package size for 95%+ of volume. Fetched before they are trained.
    "greenonion": Item("12", "02", 10),   # 대파
    "headcabbage": Item("10", "04", 8),   # 양배추
    "pepper": Item("12", "05", 10),       # 풋고추
    "lettuce": Item("10", "05", 4),       # 상추
}

Fetch = Callable[[dict], dict]


def http_fetch(service_key: str, transport: httpx.BaseTransport | None = None,
               attempts: int = 4, backoff: float = 5) -> Fetch:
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


def fetch_day(fetch: Fetch, crop: str, day: date, page_size: int = 1000) -> list[dict]:
    item = ITEMS[crop]
    rows, page = [], 1
    while True:
        body = fetch({"pageNo": page, "numOfRows": page_size,
                      "cond[whsl_mrkt_cd::EQ]": GARAK, "cond[trd_clcln_ymd::EQ]": day.isoformat(),
                      "cond[gds_lclsf_cd::EQ]": item.large, "cond[gds_mclsf_cd::EQ]": item.medium})
        batch = body["items"]["item"]
        rows += batch
        if not batch or len(rows) >= int(body["totalCount"]):
            return rows
        page += 1


def daily_prices(rows: list[dict], crop: str, day: date) -> list[dict]:
    """Volume-weighted price per the crop's display unit and traded tonnes, per grade.

    Settlement corrections (nonpositive quantity or amount) are left out.
    """
    unit_kg = ITEMS[crop].unit_kg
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


def ingest(fetch: Fetch, out_dir: Path, start: date | None, end: date, crops=tuple(ITEMS)) -> int:
    """Fetch each (crop, day) that is missing or recent and merge it. Returns the number of days fetched.

    Days within a week of the latest stored day are fetched again even if stored: a day
    fetched while its night auction was still settling, or later corrected, would otherwise
    stay partial (2026-12-12). Without a start, each crop resumes at that week, or FIRST_DAY.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for crop in crops:
        path = out_dir / f"{crop}_separated.csv"
        done = known_days(path)
        recent = max(done) - LOOKBACK if done else FIRST_DAY
        day = start or recent
        while day <= end:
            if day not in done or day >= recent:
                rows = daily_prices(fetch_day(fetch, crop, day), crop, day)
                if rows:
                    merge_csv(path, rows)
                fetched += 1
            day += timedelta(days=1)
    return fetched


def main():
    yesterday = datetime.now(KST).date() - timedelta(days=1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat, default=yesterday)
    parser.add_argument("--crop", choices=ITEMS, action="append")
    parser.add_argument("--out-dir", type=Path,
                        default=Path(os.getenv("JUSTICK_STATE", "app-state")) / "market")
    args = parser.parse_args()
    key = os.environ.get("DATA_GO_KR_KEY")
    if not key:
        parser.error("Set DATA_GO_KR_KEY to the data.go.kr service key")
    count = ingest(http_fetch(key), args.out_dir, args.start, args.end, tuple(args.crop or ITEMS))
    print(f"Fetched {count} crop-days into {args.out_dir}")


if __name__ == "__main__":
    main()
