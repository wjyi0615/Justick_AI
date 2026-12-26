"""Real browser + API checks against the running Compose demo; export evidence."""
import csv
import json
import math
import os
from datetime import date, timedelta
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

CROPS = ("sweetpotato", "onion", "cabbage", "potato", "radish", "tomato")
GRADES = ("HIGH", "SPECIAL")
BASE = os.getenv("JUSTICK_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
OUT = Path(os.getenv("JUSTICK_EVIDENCE", "evidence"))


def verify_api(request):
    def get(path):
        r = request.get(BASE + path)
        assert r.ok, (path, r.status)
        return r.json()

    assert get("/api/health")["published_series"] == 12
    catalog = [{"crop": crop["key"], **grade} for crop in get("/api/catalog") for grade in crop["grades"]]
    assert {(r["crop"], r["grade"]) for r in catalog} == {(c, g) for c in CROPS for g in GRADES}
    rows, records = [], []
    for entry in catalog:
        crop, grade = entry["crop"], entry["grade"]
        key = f"{crop}/{grade}"
        result = get("/api/forecast/" + key)
        assert result["run_id"] == entry["run_id"]
        assert result["as_of"] == "2025-06-10"
        assert len(result["dataset_sha256"]) == len(result["training_code_sha256"]) == 64
        assert result["versions"]["python"]
        # 1–7, 14 and 28 days ahead; a horizon landing on a Sunday (no auction) has no forecast.
        as_of = date.fromisoformat(result["as_of"])
        expected = [h for h in (1, 2, 3, 4, 5, 6, 7, 14, 28) if (as_of + timedelta(days=h)).weekday() != 6]
        assert [p["horizon"] for p in result["forecasts"]] == expected
        for p in result["forecasts"]:
            assert date.fromisoformat(p["date"]) == date.fromisoformat(result["as_of"]) + timedelta(days=p["horizon"])
            assert math.isfinite(p["price"]) and p["price"] >= 0
        # Backtest per block is ready at once; the live record starts with this as-of day.
        record = get("/api/performance/" + key)
        assert [b["block"] for b in record["blocks"]] == ["1-7", "14", "28"]
        assert all(b["backtest"]["n"] > 0 and b["live"]["n"] == 0 for b in record["blocks"])
        assert record["live"]["first_as_of"] == result["as_of"] and record["live"]["matured"] == 0
        for period in ("daily", "weekly", "monthly"):
            history = get("/api/series/" + key + "?period=" + period + "&limit=12")
            assert history and history == sorted(history, key=lambda r: r["label"])
        assert [e["horizon_days"] for e in result["evaluation"]] == [1, 2, 3, 4, 5, 6, 7, 14, 28]
        for e in result["evaluation"]:
            assert e["train_last_target"] <= result["cutoff"] < e["test_first_origin"]
            assert e["test_samples"] >= 2
            row = {"crop": crop, "grade": grade, "horizon_days": e["horizon_days"],
                   "run_id": result["run_id"], "test_samples": e["test_samples"]}
            for kind in ("baseline", "model"):
                for metric in ("mae", "rmse", "r2"):
                    v = e[kind][metric]
                    assert v is None or math.isfinite(v)
                    row[f"{kind}_{metric}"] = v
            rows.append(row)
        records.append({"crop": crop, "grade": grade, **result})
    assert len(rows) == 12 * 9  # 12 series x horizons 1-7, 14, 28
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "forecast-evidence.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    improved = sum(r["model_mae"] < r["baseline_mae"] for r in rows)
    summary = ("## Historical replay evidence\n\n"
               f"- Published series: {len(catalog)}\n"
               f"- Evaluated crop/grade/horizon combinations: {len(rows)}\n"
               f"- Gradient boosting lower MAE than persistence: {improved}/{len(rows)}\n"
               "- Metrics are historical walk-forward results (pooled selection windows), not live accuracy.\n")
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


def verify_browser(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    # Weather comes from Open-Meteo in the browser; a fixed reply keeps this hermetic.
    page.route("https://api.open-meteo.com/**", lambda route: route.fulfill(json={"current": {
        "time": "2025-06-10T15:00", "temperature_2m": 24.3, "relative_humidity_2m": 55,
        "wind_speed_10m": 2.1, "weather_code": 61}}))
    page.goto(BASE, wait_until="networkidle")
    expect(page.get_by_role("heading", name='농산물 예측서비스 "딱대"')).to_be_visible()
    weather = page.get_by_role("region", name="날씨 정보")
    expect(weather.get_by_text("송파 가락시장: 24.3℃", exact=True)).to_be_visible()
    expect(weather.get_by_text("날씨 정보 · 비", exact=True)).to_be_visible()
    expect(page.get_by_text("기준일(2025.06.10)", exact=True)).to_be_visible(timeout=30000)
    expect(page.get_by_role("link", name="상세 보기", exact=False)).to_have_count(6)
    expect(page.get_by_text("준비중", exact=False)).to_have_count(0)
    # Each card ends with the 7-day forecast, or says it is withheld when persistence was published.
    expect(page.locator(".card-forecast")).to_have_count(6)
    expect(page.locator(".sparkline")).to_have_count(6)
    for withheld in page.locator(".card-forecast:has(.withheld)").all():
        expect(withheld.locator(".withheld-reason")).to_be_visible()
    assert page.evaluate("Array.from(document.images).every(img => img.complete && img.naturalWidth > 0)")
    page.evaluate("document.fonts.ready")
    page.screenshot(path=str(OUT / "dashboard-desktop.png"), full_page=True)

    page.get_by_label("등급", exact=True).select_option("special")
    page.get_by_role("button", name="뿌리채소", exact=False).click()
    expect(page.get_by_role("link", name="양파 상세 보기", exact=True)).to_have_attribute("href", "/detail/onion/special")
    page.get_by_role("link", name="양파 상세 보기", exact=True).click()
    expect(page.get_by_role("heading", name="양파(특) 거래 가격 바로 보기")).to_be_visible()
    expect(page.get_by_role("figure", name="해마다 이맘때 가격", exact=False)).to_be_visible()
    expect(page.get_by_role("figure", name="가격 차트", exact=False)).to_be_visible()
    expect(page.get_by_text("1~7일·14일·28일 후 예측을 이은 선", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="3개월", exact=True)).to_have_attribute("aria-pressed", "true")
    expect(page.get_by_role("figure", name="가격 차트", exact=False).get_by_role("link", name="Charting by TradingView", exact=False)).to_have_count(1)
    table = page.get_by_role("region", name="일자별 가격")
    # On the snapshot, onion special publishes a model for 14 and 28 days and withholds the 1~7 day block.
    expect(table.get_by_text("14일 후 예측", exact=True)).to_be_visible()
    expect(table.get_by_text("7일 후 예측", exact=True)).to_have_count(0)
    expect(page.get_by_text("1~7일 예측 보류", exact=False)).to_be_visible()
    # The withheld block is a gray band over the chart, with the gate's reason above it.
    expect(page.locator(".withheld-band")).to_have_count(1)
    reasons = page.get_by_role("note").get_by_role("listitem")
    expect(reasons).to_have_count(1)
    expect(reasons.first).to_contain_text("1~7일")
    expect(reasons.first).to_contain_text("직전 가격")
    reason = page.get_by_role("region", name="예측 근거")
    expect(reason.get_by_role("button", name="14일 후", exact=True)).to_have_attribute("aria-pressed", "true")
    expect(reason.get_by_text("출발점: 2018년~ 평균 예측", exact=False)).to_be_visible()
    expect(reason.get_by_text("실제 원인을 뜻하지는 않습니다", exact=False)).to_be_visible()
    record = page.get_by_role("region", name="예측 실적")
    expect(record.get_by_text("최근 60일 확인 (과거 재현)", exact=True)).to_be_visible()
    expect(record.get_by_text("첫 결과는 6/11에 나옵니다", exact=False)).to_be_visible()
    backtest = record.get_by_role("figure", name="최근 60일 확인 7일 예측과 실제 가격")
    expect(backtest).to_be_visible()
    expect(backtest.get_by_role("link", name="Charting by TradingView", exact=False)).to_have_count(1)
    expect(record.get_by_text("실제로 게시했던 예측이 아닙니다", exact=False)).to_be_visible()
    assert table.locator("tbody tr:not(.forecast-row)").count() == 10
    table.get_by_role("button", name="더 보기", exact=False).click()
    assert table.locator("tbody tr:not(.forecast-row)").count() > 10
    page.screenshot(path=str(OUT / "detail-desktop.png"), full_page=True)
    page.get_by_label("등급", exact=True).select_option("high")
    expect(page.get_by_role("heading", name="양파(상) 거래 가격 바로 보기")).to_be_visible()
    for period, label, unit in (("weekly", "주봉", "주"), ("monthly", "월봉", "월")):
        with page.expect_response(lambda r: f"/api/series/onion/HIGH?period={period}" in r.url and r.ok):
            page.get_by_role("button", name=label, exact=True).click()
        expect(page.get_by_role("button", name=label, exact=True)).to_have_attribute("aria-pressed", "true")
        expect(page.get_by_role("figure", name=f"가격 차트 ({label})", exact=False)).to_be_visible()
        expect(page.get_by_text(f"{unit}봉의 시가·종가는", exact=False)).to_be_visible()
    page.get_by_role("button", name="전체", exact=True).click()
    expect(page.get_by_role("button", name="전체", exact=True)).to_have_attribute("aria-pressed", "true")
    page.screenshot(path=str(OUT / "dashboard-onion-monthly.png"), full_page=True)

    expect(page.get_by_role("figure", name="아래는 반입량", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="소매가격", exact=False)).to_have_count(0)
    page.get_by_text("ML 실험 및 모델 성능", exact=True).first.click()
    expect(page.get_by_role("heading", name="ML 실험 및 모델 성능")).to_be_visible()
    expect(page.get_by_text("Training code SHA-256:", exact=False)).to_be_visible()

    page.get_by_label("품목 검색").fill("고구마 특")
    page.get_by_role("button", name="검색", exact=True).click()
    expect(page).to_have_url(BASE + "/detail/sweetpotato/special")
    expect(page.get_by_role("heading", name="고구마(특) 거래 가격 바로 보기")).to_be_visible()
    page.reload(wait_until="networkidle")
    expect(page.get_by_role("figure", name="가격 차트", exact=False)).to_be_visible()
    page.go_back(wait_until="networkidle")
    expect(page.get_by_role("heading", name="양파(상) 거래 가격 바로 보기")).to_be_visible()
    page.get_by_role("link", name="딱대 홈", exact=True).click()
    page.get_by_label("품목 검색").fill("없는품목")
    page.get_by_label("품목 검색").press("Enter")
    expect(page.get_by_role("alert")).to_contain_text("품목을 확인해 주세요")
    page.get_by_label("품목 검색").fill("배추 상")
    page.get_by_label("품목 검색").press("Enter")
    expect(page).to_have_url(BASE + "/detail/cabbage/high")

    # A failed price request must offer recovery without blocking navigation.
    page.route("**/api/series/onion/HIGH**", lambda route: route.fulfill(status=503, json={"detail": "unavailable"}))
    page.goto(BASE + "/detail/onion/high", wait_until="networkidle")
    expect(page.get_by_role("alert").first).to_contain_text("데이터를 불러오지 못했습니다")
    page.unroute("**/api/series/onion/HIGH**")
    for retry in reversed(page.get_by_role("button", name="다시 시도").all()):
        retry.click()
    expect(page.get_by_role("figure", name="가격 차트", exact=False)).to_be_visible()
    expect(page.get_by_role("alert")).to_have_count(0)
    page.route("**/api/series/onion/HIGH**", lambda route: route.fulfill(json=[]))
    page.reload(wait_until="networkidle")
    expect(page.get_by_text("표시할 데이터가 없습니다.", exact=True)).to_be_visible()
    page.unroute("**/api/series/onion/HIGH**")
    page.goto(BASE + "/detail/missing/high", wait_until="networkidle")
    expect(page.get_by_role("heading", name="품목을 찾을 수 없습니다.")).to_be_visible()
    assert not errors, errors
    page.close()

    mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1, is_mobile=True, has_touch=True)
    mobile.on("pageerror", lambda err: errors.append(str(err)))
    mobile.route("https://api.open-meteo.com/**", lambda route: route.fulfill(status=503))
    mobile.goto(BASE, wait_until="networkidle")
    expect(mobile.get_by_text("날씨를 불러오지 못했습니다", exact=True)).to_be_visible()
    expect(mobile.get_by_text("기준일(2025.06.10)", exact=True)).to_be_visible()
    assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    mobile.screenshot(path=str(OUT / "dashboard-mobile.png"), full_page=True)
    mobile.get_by_label("품목 검색").fill("토마토 특")
    mobile.get_by_label("품목 검색").press("Enter")
    expect(mobile.get_by_role("heading", name="토마토(특) 거래 가격 바로 보기")).to_be_visible()
    expect(mobile.get_by_role("figure", name="가격 차트", exact=False)).to_be_visible()
    assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    mobile.screenshot(path=str(OUT / "detail-mobile.png"), full_page=True)
    mobile.get_by_role("button", name="검색 메뉴").click()
    mobile.get_by_label("품목 검색").fill("무")
    mobile.get_by_role("button", name="검색", exact=True).click()
    expect(mobile.get_by_role("heading", name="무(특) 거래 가격 바로 보기")).to_be_visible()
    assert not errors, errors
    mobile.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        request = p.request.new_context()
        try:
            verify_api(request)
        finally:
            request.dispose()
        browser = p.chromium.launch()
        try:
            verify_browser(browser)
        finally:
            browser.close()
    print("Browser and API evidence verified.")
