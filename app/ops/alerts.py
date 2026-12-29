"""Operational alerts as GitHub issues: one open issue per alert while it lasts.

`evaluate` turns what one workflow run knows into alerts; only checked keys are returned,
so a run never closes an alert it did not check. `sync` opens an issue for a new alert,
updates its body while it lasts (no notification) and comments and closes it once resolved.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx

LABEL = "alert"
STALE_DAYS = 2          # trading days the newest stored day may lag before the data counts as delayed
MISSED_HOURS = 36       # hours without a successful daily run
INGEST_FAILURES = 3     # failed fetches in a row; a run plus its two retries on new runners


@dataclass(frozen=True)
class Alert:
    key: str
    active: bool
    title: str
    body: str


def _marker(key: str) -> str:
    return f"<!-- alert:{key} -->"


def record_ingest(path: Path, outcome: str, now: str) -> dict:
    """Update the fetch record kept on market-data: failures in a row and the last success."""
    status = json.loads(path.read_text()) if path.exists() else {"consecutive_failures": 0, "last_success": None}
    if outcome == "success":
        status = {"consecutive_failures": 0, "last_success": now}
    elif outcome == "failure":
        status["consecutive_failures"] += 1
    path.write_text(json.dumps(status, indent=2) + "\n")
    return status


def evaluate(outcomes: dict[str, str] | None = None, quality: dict | None = None,
             hours_since_success: float | None = None, ingest: dict | None = None) -> dict[str, Alert]:
    alerts = {}
    if outcomes is not None:
        # Neither stops the run: a failed fetch is judged by `ingest`, the experiment store below.
        failed = [step for step, outcome in outcomes.items()
                  if outcome == "failure" and step not in ("ingest", "mlflow")]
        lines = [f"- `{step}`: {outcome}" for step, outcome in outcomes.items()]
        alerts["pipeline-failed"] = Alert("pipeline-failed", bool(failed), "[알림] 일일 실행 실패",
                                          "단계별 결과:\n" + "\n".join(lines))
        if outcomes.get("mlflow") in ("success", "failure"):
            alerts["mlflow-failed"] = Alert(
                "mlflow-failed", outcomes["mlflow"] == "failure", "[알림] 실험 기록 저장 실패",
                f"MLflow 기록을 S3에서 받거나 올린 결과: {outcomes['mlflow']}.\n\n학습과 배포는 계속하지만 실패한 실행의 "
                "실험 기록은 남지 않습니다. AWS 플랜 만료, IAM 사용자 키, 버킷을 확인하세요.")
    if ingest is not None:
        alerts["ingest-failed"] = Alert(
            "ingest-failed", ingest["consecutive_failures"] >= INGEST_FAILURES, "[알림] 가락시장 수집 실패",
            f"katSale 수집이 {ingest['consecutive_failures']}번 연속 실패했습니다 (기준 {INGEST_FAILURES}번). "
            f"마지막 성공: {ingest['last_success'] or '기록 없음'}.\n\n학습과 배포는 저장된 데이터로 계속합니다. "
            "API 키, 공공데이터포털 장애, 호출 한도를 확인하세요.")
    if quality is not None:
        series = quality["series"]
        # The market as a whole: a single thinly traded series lagging is not a delay.
        market_lag = min(q["stale_days"] for q in series.values())
        newest = max(q["latest_date"] for q in series.values())
        lines = [f"- `{name}`: 최신 거래일 {q['latest_date']}, 밀린 거래일 {q['stale_days']}"
                 for name, q in sorted(series.items())]
        alerts["data-stale"] = Alert(
            "data-stale", market_lag >= STALE_DAYS, "[알림] 시장 데이터 지연",
            f"가장 최근 거래일 {newest}, 그 뒤로 들어오지 않은 거래일 {market_lag}일 (기준 {STALE_DAYS}일 이상, "
            "가락시장 휴장일 제외).\n\n시리즈별:\n" + "\n".join(lines))
    if hours_since_success is not None:
        alerts["schedule-missed"] = Alert(
            "schedule-missed", hours_since_success > MISSED_HOURS, "[알림] 일일 실행 누락",
            f"마지막 성공 실행 이후 {hours_since_success:.1f}시간 (기준 {MISSED_HOURS}시간).")
    return alerts


def sync(client: httpx.Client, repo: str, alerts: dict[str, Alert]) -> dict[str, str]:
    """Bring the repo's open alert issues in line with `alerts`; returns what was done per key."""
    if client.get(f"/repos/{repo}/labels/{LABEL}").status_code == 404:
        client.post(f"/repos/{repo}/labels", json={"name": LABEL, "color": "d93f0b",
                                                    "description": "Automated operational alert"}).raise_for_status()
    response = client.get(f"/repos/{repo}/issues", params={"labels": LABEL, "state": "open", "per_page": 100})
    response.raise_for_status()
    open_issues = {key: issue for issue in response.json() for key in alerts if _marker(key) in (issue.get("body") or "")}
    done = {}
    for key, alert in alerts.items():
        issue, body = open_issues.get(key), f"{alert.body}\n\n{_marker(key)}"
        if alert.active and issue is None:
            created = client.post(f"/repos/{repo}/issues", json={"title": alert.title, "body": body, "labels": [LABEL]})
            created.raise_for_status()
            done[key] = f"opened #{created.json()['number']}"
        elif alert.active:
            client.patch(f"/repos/{repo}/issues/{issue['number']}", json={"body": body}).raise_for_status()
            done[key] = f"updated #{issue['number']}"
        elif issue is not None:
            client.post(f"/repos/{repo}/issues/{issue['number']}/comments",
                        json={"body": f"해결됨: {alert.body}"}).raise_for_status()
            client.patch(f"/repos/{repo}/issues/{issue['number']}", json={"state": "closed"}).raise_for_status()
            done[key] = f"closed #{issue['number']}"
        else:
            done[key] = "quiet"
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", action="append", default=[], metavar="STEP=RESULT",
                        help="Step or job result (success, failure, skipped, cancelled)")
    parser.add_argument("--quality", type=Path, help="quality.json from the batch; skipped if missing")
    parser.add_argument("--hours-since-success", type=float)
    parser.add_argument("--ingest-status", type=Path, help="ingest-status.json from market-data; skipped if missing")
    parser.add_argument("--record-ingest", metavar="OUTCOME",
                        help="Only update --ingest-status with this fetch outcome, then exit")
    parser.add_argument("--dry-run", action="store_true", help="Print alerts without touching issues")
    args = parser.parse_args()
    if args.record_ingest:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(record_ingest(args.ingest_status, args.record_ingest, now))
        return
    ingest = json.loads(args.ingest_status.read_text()) if args.ingest_status and args.ingest_status.exists() else None
    quality = json.loads(args.quality.read_text()) if args.quality and args.quality.exists() else None
    outcomes = dict(o.split("=", 1) for o in args.outcome) or None
    alerts = evaluate(outcomes, quality, args.hours_since_success, ingest)
    for alert in alerts.values():
        print(f"{alert.key}: {'ACTIVE' if alert.active else 'ok'}")
    if args.dry_run or not alerts:
        return
    headers = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28"}
    with httpx.Client(base_url=os.getenv("GITHUB_API_URL", "https://api.github.com"), headers=headers,
                      timeout=30) as client:
        print(sync(client, os.environ["GITHUB_REPOSITORY"], alerts))


if __name__ == "__main__":
    main()
