"""Real browser + API checks against the running Compose demo; export evidence."""
import csv
import json
import math
import os
from datetime import date, timedelta
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

CROPS = ("cabbage", "onion", "potato", "radish", "sweetpotato", "tomato")
GRADES = ("HIGH", "SPECIAL")
BASE = os.getenv("JUSTICK_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
OUT = Path(os.getenv("JUSTICK_EVIDENCE", "evidence"))


def verify_api(request):
    def get(path):
        r = request.get(BASE + path)
        assert r.ok, (path, r.status)
        return r.json()

    assert get("/api/health")["published_series"] == 12
    catalog = get("/api/catalog")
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
        assert [p["horizon"] for p in result["forecasts"]] == [1, 7, 28]
        for p in result["forecasts"]:
            assert date.fromisoformat(p["date"]) == date.fromisoformat(result["as_of"]) + timedelta(days=p["horizon"])
            assert math.isfinite(p["price"]) and p["price"] >= 0
        for period in ("daily", "weekly", "monthly"):
            history = get("/api/series/" + key + "?period=" + period + "&limit=12")
            assert history and history == sorted(history, key=lambda r: r["label"])
        assert [e["horizon_days"] for e in result["evaluation"]] == [1, 7, 28]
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
    assert len(rows) == 36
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
               "- Metrics are historical, fixed-model rolling-origin holdout results, not live accuracy.\n")
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


def verify_browser(browser):
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(BASE, wait_until="domcontentloaded")
    expect(page.get_by_role("heading", name='농산물 예측서비스 "딱대"')).to_be_visible()
    expect(page.locator(".price-card")).to_have_count(6, timeout=30000)
    assert page.locator(".category img").evaluate_all("(imgs) => imgs.every(i => i.complete && i.naturalWidth > 0)")
    page.screenshot(path=str(OUT / "dashboard-home.png"), full_page=True)

    page.get_by_label("품목 검색").fill("배추")
    page.get_by_role("button", name="검색").click()
    expect(page).to_have_url(BASE + "/detail/cabbage/high")
    heading = page.get_by_role("heading", name="ML 실험 및 모델 성능")
    expect(heading).to_be_visible(timeout=30000)
    expect(page.get_by_role("img", name="도매가격 추이")).to_be_visible()
    expect(page.get_by_text("Training code SHA-256:", exact=False)).to_be_visible()
    page.screenshot(path=str(OUT / "dashboard-desktop.png"), full_page=True)
    page.get_by_role("button", name="가락시장 반입량", exact=False).click()
    expect(page.get_by_role("img", name="반입량 추이")).to_be_visible()
    page.get_by_role("button", name="가락시장 도매가격", exact=False).click()
    page.get_by_label("품목 검색").fill("양파특")
    page.get_by_role("button", name="검색").click()
    expect(page).to_have_url(BASE + "/detail/onion/special")
    expect(page.get_by_role("heading", name="양파 · 특 등급 도매가격 추이")).to_be_visible(timeout=30000)
    for period, label in (("weekly", "주"), ("monthly", "월")):
        with page.expect_response(lambda r: "/api/series/onion/SPECIAL?period="+period in r.url and r.ok):
            page.get_by_role("button", name=label, exact=True).click()
        expect(page.get_by_role("button", name=label, exact=True)).to_have_attribute("aria-pressed", "true")
        expect(heading).to_be_visible()
    page.screenshot(path=str(OUT / "dashboard-onion-monthly.png"), full_page=True)
    assert not errors, errors
    page.close()
    mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1, is_mobile=True, has_touch=True)
    mobile.goto(BASE, wait_until="domcontentloaded")
    expect(mobile.locator(".price-card")).to_have_count(6, timeout=30000)
    assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    mobile.locator(".category").filter(has_text="배추").click()
    expect(mobile.get_by_role("heading", name="ML 실험 및 모델 성능")).to_be_visible(timeout=30000)
    assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
    mobile.screenshot(path=str(OUT / "dashboard-mobile.png"), full_page=True)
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
