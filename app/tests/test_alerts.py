import json

import httpx
import pytest

from app.backend.alerts import Alert, evaluate, sync

QUALITY = {"checked_on": "2026-12-16", "series": {
    "cabbage.HIGH": {"latest_date": "2026-12-15", "stale_days": 0},
    "onion.HIGH": {"latest_date": "2026-11-02", "stale_days": 37}}}


def test_a_failed_step_opens_a_pipeline_alert_and_a_thin_series_alone_is_not_stale():
    alerts = evaluate(outcomes={"ingest": "failure", "train": "success", "deploy": "success"}, quality=QUALITY)
    assert alerts["pipeline-failed"].active and "ingest" in alerts["pipeline-failed"].body
    assert "저장된 데이터" in alerts["pipeline-failed"].body
    # The market traded yesterday; one sparse series is not a data delay.
    assert not alerts["data-stale"].active and "onion.HIGH" in alerts["data-stale"].body


def test_the_whole_market_two_trading_days_behind_is_stale():
    quality = {"series": {k: {**v, "stale_days": v["stale_days"] + 2} for k, v in QUALITY["series"].items()}}
    assert evaluate(outcomes={"train": "success"}, quality=quality)["data-stale"].active
    one_day = {"series": {k: {**v, "stale_days": v["stale_days"] + 1} for k, v in QUALITY["series"].items()}}
    assert not evaluate(outcomes={"train": "success"}, quality=one_day)["data-stale"].active


def test_only_what_was_checked_is_reported():
    assert set(evaluate(outcomes={"train": "failure"}, quality=None)) == {"pipeline-failed"}
    assert set(evaluate(hours_since_success=40.0)) == {"schedule-missed"}
    assert evaluate(hours_since_success=40.0)["schedule-missed"].active
    assert not evaluate(hours_since_success=10.0)["schedule-missed"].active
    # Skipped or cancelled steps are not failures.
    assert not evaluate(outcomes={"train": "skipped", "deploy": "cancelled"})["pipeline-failed"].active


class FakeGitHub:
    def __init__(self, issues=(), label=True):
        self.issues = {i["number"]: i for i in issues}
        self.label, self.calls = label, []

    def __call__(self, request: httpx.Request):
        path, body = request.url.path, json.loads(request.content or b"{}")
        self.calls.append((request.method, path, body))
        if path.endswith("/labels/alert"):
            return httpx.Response(200 if self.label else 404, json={})
        if path.endswith("/labels"):
            self.label = True
            return httpx.Response(201, json={})
        if request.method == "GET" and path.endswith("/issues"):
            return httpx.Response(200, json=[i for i in self.issues.values() if i["state"] == "open"])
        if request.method == "POST" and path.endswith("/issues"):
            number = len(self.issues) + 1
            self.issues[number] = {"number": number, "state": "open", **body}
            return httpx.Response(201, json=self.issues[number])
        number = int(path.split("/")[5])
        if path.endswith("/comments"):
            return httpx.Response(201, json={})
        self.issues[number].update(body)
        return httpx.Response(200, json=self.issues[number])


def client(fake):
    return httpx.Client(base_url="https://api.github.com", transport=httpx.MockTransport(fake))


def test_sync_opens_updates_and_closes_one_issue_per_alert():
    fake = FakeGitHub(label=False)
    alerts = {"pipeline-failed": Alert("pipeline-failed", True, "실행 실패", "train failed")}
    assert sync(client(fake), "o/r", alerts) == {"pipeline-failed": "opened #1"}
    assert fake.issues[1]["labels"] == ["alert"] and "<!-- alert:pipeline-failed -->" in fake.issues[1]["body"]
    alerts["pipeline-failed"] = Alert("pipeline-failed", True, "실행 실패", "deploy failed")
    assert sync(client(fake), "o/r", alerts) == {"pipeline-failed": "updated #1"}
    assert len(fake.issues) == 1 and "deploy failed" in fake.issues[1]["body"]
    alerts["pipeline-failed"] = Alert("pipeline-failed", False, "실행 실패", "all steps passed")
    assert sync(client(fake), "o/r", alerts) == {"pipeline-failed": "closed #1"}
    assert fake.issues[1]["state"] == "closed"
    assert any(m == "POST" and p.endswith("/issues/1/comments") for m, p, _ in fake.calls)


def test_sync_leaves_other_alerts_alone_and_does_nothing_when_quiet():
    other = {"number": 7, "state": "open", "title": "x", "body": "<!-- alert:data-stale -->"}
    fake = FakeGitHub([other])
    result = sync(client(fake), "o/r", {"schedule-missed": Alert("schedule-missed", False, "실행 누락", "ok")})
    assert result == {"schedule-missed": "quiet"} and fake.issues[7]["state"] == "open"
