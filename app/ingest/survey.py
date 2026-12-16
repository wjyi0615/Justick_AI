"""Survey every item traded at Garak to choose which crops to add.

Samples trading days back from `--end`, fetches all Garak settlements on each (no item
filter) and ranks items by volume, with how often they trade, the 특/상 share and how
consistent their package size is. Run by `.github/workflows/item-survey.yml`.
"""
from __future__ import annotations

import argparse
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from app.backend.market_calendar import is_trading_day
from app.ingest.kat_sale import GARAK, Fetch, http_fetch


def sample_days(end: date, count: int = 26, step_days: int = 14) -> list[date]:
    """`count` days `step_days` apart ending at `end`, each moved back to a trading day."""
    days = []
    for i in range(count):
        day = end - timedelta(days=i * step_days)
        while not is_trading_day(day):
            day -= timedelta(days=1)
        days.append(day)
    return sorted(days)


def fetch_all(fetch: Fetch, day: date, page_size: int = 1000) -> list[dict]:
    rows, page = [], 1
    while True:
        body = fetch({"pageNo": page, "numOfRows": page_size,
                      "cond[whsl_mrkt_cd::EQ]": GARAK, "cond[trd_clcln_ymd::EQ]": day.isoformat()})
        batch = body["items"]["item"] if body.get("items") else []
        rows += batch
        if not batch or len(rows) >= int(body["totalCount"]):
            return rows
        page += 1


def summarize(rows: list[dict], sampled: int) -> pd.DataFrame:
    """One row per item (large-medium code), most traded first."""
    data = pd.DataFrame(rows)
    data["kg"] = pd.to_numeric(data["unit_tot_qty"])
    data["unit"] = pd.to_numeric(data["unit_qty"])
    data["code"] = data["gds_lclsf_cd"] + "-" + data["gds_mclsf_cd"]
    out = []
    for (code, name), item in data.groupby(["code", "gds_mclsf_nm"]):
        total = item["kg"].sum()
        units = item.groupby("unit")["kg"].sum()
        out.append({
            "code": code, "name": name, "days_share": item["trd_clcln_ymd"].nunique() / sampled,
            "tonnes_per_day": total / 1000 / sampled,
            "special_share": item.loc[item["grd_nm"] == "특", "kg"].sum() / total,
            "high_share": item.loc[item["grd_nm"] == "상", "kg"].sum() / total,
            "unit_kg": float(units.idxmax()), "unit_share": units.max() / total,
            "varieties": ", ".join(sorted(item["gds_sclsf_nm"].dropna().unique())[:5]) if "gds_sclsf_nm" in item else ""})
    return pd.DataFrame(out).sort_values("tonnes_per_day", ascending=False, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", type=date.fromisoformat, default=date.today() - timedelta(days=1))
    parser.add_argument("--count", type=int, default=26)
    parser.add_argument("--step-days", type=int, default=14)
    parser.add_argument("--out", type=Path, default=Path("item_survey.csv"))
    args = parser.parse_args()
    fetch = http_fetch(os.environ["DATA_GO_KR_KEY"])
    days = sample_days(args.end, args.count, args.step_days)
    rows = [row for day in days for row in fetch_all(fetch, day)]
    table = summarize(rows, len(days))
    table.to_csv(args.out, index=False)
    print(f"{len(rows)} rows over {len(days)} days ({days[0]}..{days[-1]})")
    print(table.head(40).to_string())


if __name__ == "__main__":
    main()
