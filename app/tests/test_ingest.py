import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from app.ingest import kat_sale
from app.ingest.kat_sale import GARAK, daily_prices, fetch_day, ingest
from rebuild.crops import BY_KEY
from rebuild.data import load_series

# Real katSale response for Garak radish on 2025-06-10, trimmed to the fields ingestion reads.
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "katsale_radish_2025-06-10.json")
                     .read_text(encoding="utf-8"))["response"]["body"]
DAY = date(2025, 6, 10)


def paged(body, size):
    calls = []

    def fetch(params):
        calls.append(params)
        items = body["items"]["item"]
        start = (params["pageNo"] - 1) * size
        return {**body, "items": {"item": items[start:start + size]}}

    return fetch, calls


def test_daily_price_is_volume_weighted_per_display_unit():
    rows = daily_prices(FIXTURE["items"]["item"], "radish", DAY)
    by_rate = {r["rate"]: r for r in rows}
    assert by_rate["SPECIAL"]["avg_price"] == round(245_673_800 / 485_960 * 20)
    assert by_rate["SPECIAL"]["intake"] == 485.96
    assert by_rate["HIGH"]["avg_price"] == round(29_574_200 / 80_280 * 20)
    assert by_rate["HIGH"]["intake"] == 80.28


def test_fetch_day_follows_pages_for_one_market_crop_and_date():
    fetch, calls = paged(FIXTURE, 7)
    rows = fetch_day(fetch, DAY, "radish", page_size=7)
    assert len(rows) == 18
    assert [c["pageNo"] for c in calls] == [1, 2, 3]
    assert {(c["cond[whsl_mrkt_cd::EQ]"], c["cond[trd_clcln_ymd::EQ]"],
             c["cond[gds_lclsf_cd::EQ]"], c["cond[gds_mclsf_cd::EQ]"]) for c in calls} == {
        (GARAK, "2025-06-10", "11", "01")}


def test_a_recent_day_fetched_while_still_settling_is_fetched_again(tmp_path):
    # 2026-12-12: fetched at 03:51 the next morning, the night auction was still settling,
    # and the partial day was never fetched again. Recent days are now fetched again.
    partial = {**FIXTURE, "items": {"item": [r for r in FIXTURE["items"]["item"] if r["grd_nm"] != "상"][:2]}}
    responses = {"2025-06-10": partial}

    def fetch(params):
        return responses.get(params["cond[trd_clcln_ymd::EQ]"], {"items": {"item": []}, "totalCount": 0})

    ingest(fetch, tmp_path, DAY, DAY, crops=("radish",))
    assert set(pd.read_csv(tmp_path / "radish_separated.csv")["rate"]) == {"SPECIAL"}
    responses["2025-06-10"] = FIXTURE
    ingest(fetch, tmp_path, None, DAY + timedelta(days=1), crops=("radish",))
    series = load_series(tmp_path / "radish_separated.csv", "SPECIAL")
    assert series["avg_price"].tolist() == [10111]
    assert set(pd.read_csv(tmp_path / "radish_separated.csv")["rate"]) == {"SPECIAL", "HIGH"}


def test_ingest_writes_a_series_the_pipeline_reads_and_skips_settled_days(tmp_path):
    def fetch(params):
        if params["cond[trd_clcln_ymd::EQ]"] == "2025-06-10":
            return FIXTURE
        return {"items": {"item": []}, "totalCount": 0}

    assert ingest(fetch, tmp_path, date(2025, 6, 9), DAY, crops=("radish",)) == 2
    series = load_series(tmp_path / "radish_separated.csv", "SPECIAL")
    assert series["date"].tolist() == [pd.Timestamp(DAY)]
    assert series["avg_price"].tolist() == [10111]

    # The stored day is recent, so it is fetched again. Once a day more than a week later is
    # stored, it counts as settled and an explicit request for it is skipped.
    assert ingest(fetch, tmp_path, DAY, DAY, crops=("radish",)) == 1
    stored = pd.read_csv(tmp_path / "radish_separated.csv")
    later = DAY + timedelta(days=8)
    pd.concat([stored, stored.assign(day=later.day)]).to_csv(tmp_path / "radish_separated.csv", index=False)
    assert ingest(fetch, tmp_path, DAY, DAY, crops=("radish",)) == 0
    csv = pd.read_csv(tmp_path / "radish_separated.csv")
    csv = csv[csv["day"] == DAY.day]

    assert sorted(csv["rate"]) == ["HIGH", "SPECIAL"]
    assert csv["gap"].tolist() == [0, 0]


def test_ingest_without_start_resumes_a_week_before_the_latest_stored_day_and_fetches_it_again(tmp_path):
    requested = []

    def fetch(params):
        requested.append(params["cond[trd_clcln_ymd::EQ]"])
        if params["cond[trd_clcln_ymd::EQ]"] == "2025-06-10":
            return FIXTURE
        return {"items": {"item": []}, "totalCount": 0}

    ingest(fetch, tmp_path, DAY, DAY, crops=("radish",))
    requested.clear()
    assert ingest(fetch, tmp_path, None, date(2025, 6, 12), crops=("radish",)) == 10
    assert requested[0] == "2025-06-03" and requested[-1] == "2025-06-12"
    assert "2025-06-10" in requested  # stored, but recent


def test_http_fetch_retries_a_read_timeout():
    import httpx
    from app.ingest.kat_sale import http_fetch

    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"response": {"header": {"resultCode": "0"}, "body": FIXTURE}})

    fetch = http_fetch("key", transport=httpx.MockTransport(handler), backoff=0)
    assert fetch({"pageNo": 1})["totalCount"] == 18
    assert len(attempts) == 2


def test_correction_trades_do_not_produce_nonpositive_prices():
    correction = {**FIXTURE["items"]["item"][-1], "unit_tot_qty": "4880.000", "totprc": "-60000000.000"}
    rows = daily_prices([correction, *FIXTURE["items"]["item"]], "radish", DAY)
    assert {r["rate"]: r["avg_price"] for r in rows}["HIGH"] == round(29_574_200 / 80_280 * 20)
    assert daily_prices([correction], "radish", DAY) == []


def test_surveyed_items_are_fetched_with_their_codes_and_package_size(tmp_path):
    seen = []

    def fetch(params):
        seen.append((params["cond[gds_lclsf_cd::EQ]"], params["cond[gds_mclsf_cd::EQ]"]))
        row = {**FIXTURE["items"]["item"][0], "gds_lclsf_cd": "12", "gds_mclsf_cd": "02", "grd_nm": "특",
               "unit_tot_qty": "1000.000", "totprc": "2500000.000"}
        return {"items": {"item": [row]}, "totalCount": 1}

    ingest(fetch, tmp_path, DAY, DAY, crops=("greenonion",))
    assert seen == [("12", "02")]
    # 2,500 won per kg, shown per 10 kg box.
    assert load_series(tmp_path / "greenonion_separated.csv", "SPECIAL")["avg_price"].tolist() == [25000]


def market(days, size=1000):
    """katSale stand-in: every crop trades on each of `days`, at a price that tells crops apart."""
    template, calls = FIXTURE["items"]["item"][0], []

    def fetch(params):
        calls.append(params)
        if date.fromisoformat(params["cond[trd_clcln_ymd::EQ]"]) not in days:
            return {"items": {"item": []}, "totalCount": 0}
        rows = [{**template, "gds_lclsf_cd": crop.large, "gds_mclsf_cd": crop.medium, "grd_nm": grade,
                 "unit_tot_qty": "1000.000", "totprc": f"{(index + 1) * 100000}.000"}
                for index, crop in enumerate(BY_KEY.values()) for grade in ("특", "상")
                if params.get("cond[gds_lclsf_cd::EQ]", crop.large) == crop.large
                and params.get("cond[gds_mclsf_cd::EQ]", crop.medium) == crop.medium]
        start = (params["pageNo"] - 1) * size
        return {"items": {"item": rows[start:start + size]}, "totalCount": len(rows)}

    return fetch, calls


def test_from_enough_crops_a_day_is_fetched_once_with_the_same_prices(tmp_path, monkeypatch):
    monkeypatch.setattr(kat_sale, "WHOLE_DAY_CROPS", len(BY_KEY))
    days = [DAY, DAY + timedelta(days=1)]
    fetch, calls = market(days)
    assert ingest(fetch, tmp_path / "together", days[0], days[1]) == 2 * len(BY_KEY)
    assert len(calls) == 2
    assert not any("cond[gds_lclsf_cd::EQ]" in call for call in calls)
    for crop in BY_KEY:
        calls.clear()
        ingest(fetch, tmp_path / "alone", days[0], days[1], crops=(crop,))
        assert all("cond[gds_lclsf_cd::EQ]" in call for call in calls)
        name = f"{crop}_separated.csv"
        assert (tmp_path / "together" / name).read_bytes() == (tmp_path / "alone" / name).read_bytes()


def test_a_crop_with_its_past_to_fill_waits_until_the_others_are_up_to_date(tmp_path):
    fetch, _ = market([DAY])
    *known, new = BY_KEY
    ingest(fetch, tmp_path, DAY, DAY, crops=known)
    day = DAY + timedelta(days=1)
    fetch, calls = market([date(2018, 1, 2), day])

    def limited(params):
        if len(calls) == 100:
            raise RuntimeError("daily request limit")
        return fetch(params)

    with pytest.raises(RuntimeError):
        ingest(limited, tmp_path, None, day, crops=(new, *known))
    for crop in known:
        assert len(pd.read_csv(tmp_path / f"{crop}_separated.csv")) == 4  # both days, both grades
    # What the new crop got before the failure is kept, and the next run goes on from there.
    assert pd.read_csv(tmp_path / f"{new}_separated.csv")["year"].tolist() == [2018, 2018]
