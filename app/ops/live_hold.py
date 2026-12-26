"""Shadow record of the live hold: which published blocks a live-error rule would have held.

Nothing here changes what the site publishes. For every past as-of day the replay looks only
at forecasts whose target day had already traded, scores the published model of each block
against the last observed price, and later compares the forecasts a rule would have held with
the last price that would have been shown instead. The file is rebuilt from the forecast log
and the stored prices on every run, so it keeps no state of its own.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from app.backend.monitoring import read_log
from app.backend.promotion import PERSISTENCE
from rebuild.data import load_series, near_closures, source_csv
from rebuild.evaluate import BLOCKS, block_label

WINDOW = 20  # as-of days of live record a decision looks back on, so a held block can return
# (minimum as-of days with a result, hold above this model/last-price MAE ratio)
RULES = [(days, ratio) for days in (3, 5, 10) for ratio in (1.0, 1.1, 1.2)]
PROVISIONAL = (5, 1.1)  # marks would_hold; not chosen from data yet
SERIES = ["crop", "grade", "block", "model_key"]
COLUMNS = ["as_of", *SERIES, "live_days", "live_ratio", "would_hold", "scored", "model_error", "last_price_error"]


def scored_log(log: pd.DataFrame, source_dir: Path) -> pd.DataFrame:
    """Model forecasts with the last price shown instead (`base`) and the traded price (`actual`,
    missing until the target day trades). Near-closure days have no usable price."""
    closures = near_closures(source_dir)
    prices = pd.concat([load_series(source_csv(crop, source_dir), grade).assign(crop=crop, grade=grade)
                        for crop, grade in log[["crop", "grade"]].drop_duplicates().itertuples(index=False)])
    prices = prices[~prices["date"].isin(closures)]
    prices = prices.assign(target_date=prices["date"].dt.strftime("%Y-%m-%d")).rename(columns={"avg_price": "actual"})
    key = ["as_of", "crop", "grade", "horizon"]
    base = log[log["model_key"] == PERSISTENCE].rename(columns={"price": "base"})[[*key, "base"]]
    rows = (log[log["model_key"] != PERSISTENCE].merge(base, on=key)
            .merge(prices[["crop", "grade", "target_date", "actual"]], on=["crop", "grade", "target_date"], how="left"))
    blocks = {h: block_label(block) for block in BLOCKS for h in block}
    return rows.assign(block=rows["horizon"].map(blocks),
                       model_miss=(rows["price"] - rows["actual"]).abs(),
                       base_miss=(rows["base"] - rows["actual"]).abs())


def holds(days: pd.Series, ratio: pd.Series, rule: tuple[int, float]) -> pd.Series:
    return (days >= rule[0]) & (ratio > rule[1])


def replay(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per as-of day and published block: the live record known that day, and how the
    block's own forecasts turned out since (mean error as a share of the traded price)."""
    history = {key: group.dropna(subset=["actual"]) for key, group in rows.groupby(SERIES)}
    out = []
    for (as_of, *key), shown in rows[rows["published"] == 1].groupby(["as_of", *SERIES]):
        known = history[tuple(key)]
        known = known[known["target_date"] <= as_of]
        known = known[known["as_of"].isin(sorted(known["as_of"].unique())[-WINDOW:])]
        base_miss = known["base_miss"].sum()
        done = shown.dropna(subset=["actual"])
        out.append([as_of, *key, known["as_of"].nunique(),
                    known["model_miss"].sum() / base_miss if base_miss else None, False, len(done),
                    (done["model_miss"] / done["actual"]).mean(), (done["base_miss"] / done["actual"]).mean()])
    table = pd.DataFrame(out, columns=COLUMNS).astype({"live_ratio": float})
    return table.assign(would_hold=holds(table["live_days"], table["live_ratio"], PROVISIONAL).astype(int))


def compare(table: pd.DataFrame) -> pd.DataFrame:
    """Per rule: error of the forecasts it would have held against the last price shown instead.
    Holding helped only where the last price was closer."""
    out = []
    for rule in RULES:
        held = table[holds(table["live_days"], table["live_ratio"], rule)]
        done = held[held["scored"] > 0]
        n = done["scored"].sum()
        mean = lambda column: (done[column] * done["scored"]).sum() / n if n else None
        out.append([*rule, len(held), n, mean("model_error"), mean("last_price_error")])
    return pd.DataFrame(out, columns=["min_days", "max_ratio", "held", "scored", "model_error", "last_price_error"])


def summary(table: pd.DataFrame) -> str:
    percent = lambda value: "-" if pd.isna(value) else f"{value:.1%}"
    lines = ["### Live hold (shadow, not applied)", "",
             "| Results for at least | Hold above | Blocks held | Forecasts scored | Model error | Last price error | Holding |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in compare(table).itertuples():
        verdict = "-" if not r.scored else "helps" if r.last_price_error < r.model_error else "hurts"
        lines.append(f"| {r.min_days} days | {r.max_ratio:.0%} | {r.held} | {r.scored} | {percent(r.model_error)} "
                     f"| {percent(r.last_price_error)} | {verdict} |")
    today = table[(table["as_of"] == table["as_of"].max()) & (table["would_hold"] == 1)]
    names = ", ".join(f"{r.crop}/{r.grade} {r.block}" for r in today.itertuples()) or "none"
    lines += ["", f"As of {table['as_of'].max()}, the provisional rule {PROVISIONAL} would hold: {names}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--forecast-log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = replay(scored_log(read_log(args.forecast_log), args.source_dir))
    table.to_csv(args.out, index=False, float_format="%.4f")
    print(summary(table))


if __name__ == "__main__":
    main()
