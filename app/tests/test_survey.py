from datetime import date

from app.ingest.survey import sample_days, summarize


def row(day, large, medium, name, grade, unit, total_kg):
    return {"trd_clcln_ymd": day, "gds_lclsf_cd": large, "gds_mclsf_cd": medium, "gds_mclsf_nm": name,
            "grd_nm": grade, "unit_qty": f"{unit:.3f}", "unit_tot_qty": f"{total_kg:.3f}", "totprc": "1000.000"}


def test_sample_days_skip_closures_and_go_back_from_the_end():
    days = sample_days(date(2026, 12, 15), count=3, step_days=14)
    assert days == [date(2026, 11, 17), date(2026, 12, 1), date(2026, 12, 15)]
    # 2026-09-25 is Chuseok: the nearest earlier trading day is used instead.
    assert sample_days(date(2026, 9, 25), count=1, step_days=14) == [date(2026, 9, 24)]


def test_summarize_ranks_items_by_volume_with_coverage_grades_and_unit():
    rows = [row("2026-12-01", "12", "02", "대파", "특", 1, 6000), row("2026-12-01", "12", "02", "대파", "상", 1, 3000),
            row("2026-12-01", "12", "02", "대파", "보통", 10, 1000), row("2026-12-15", "12", "02", "대파", "특", 1, 5000),
            row("2026-12-15", "09", "01", "애호박", "특", 8, 200)]
    table = summarize(rows, sampled=2).set_index("name")
    assert list(table.index) == ["대파", "애호박"]  # by volume
    leek = table.loc["대파"]
    assert leek["code"] == "12-02" and leek["days_share"] == 1.0 and leek["tonnes_per_day"] == 7.5
    assert leek["special_share"] == 11000 / 15000 and leek["high_share"] == 3000 / 15000
    assert leek["unit_kg"] == 1 and leek["unit_share"] == 14000 / 15000
    assert table.loc["애호박", "days_share"] == 0.5
