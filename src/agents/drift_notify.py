import argparse
import os
import re
from datetime import datetime, timedelta, timezone

import requests

MARKER = "<!-- agentweather-drift-incident:v1 -->"
TITLE = "AgentWeather: persistent model or data drift"
MAX_AGE = timedelta(hours=3)


def candidate(db, now):
    forecast = db["forecasts"].find_one(
        {}, {"graph_state.status": 1}, sort=[("_id", -1)]
    )
    if not forecast or forecast.get("graph_state", {}).get("status") != "success":
        return None
    hour = forecast["_id"]
    if not isinstance(hour, datetime) or hour.utcoffset() is None:
        raise ValueError("Invalid forecast timestamp")
    if not timedelta(0) <= now - hour <= MAX_AGE:
        return None
    drift = db["drift_logs"].find_one({"_id": hour}, {"decision": 1})
    if not drift or drift.get("decision", {}).get("retraining_recommended") is not True:
        return None
    notification = db["drift_notifications"].find_one({"_id": hour})
    if not notification:
        raise RuntimeError("Missing drift notification record")
    return notification


def issue_body(notification):
    hour = notification["_id"].astimezone(timezone.utc).isoformat()
    return (
        f"{MARKER}\n"
        "The hourly AgentWeather drift assessment recommends retraining "
        "because persistent drift was detected.\n\n"
        f"Observation hour (UTC): {hour}\n\n"
        "Review Model Monitoring in the dashboard and the latest retraining "
        "decision. A recommendation does not mean that a model was retrained "
        "or promoted: fresh-data and validation safeguards still apply.\n\n"
        "Keep this issue open while investigating the incident. Close it "
        "after the drift has been resolved or reviewed by the team."
    )


class GitHubIssues:
    def __init__(self, repository, token, session=None):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
            raise ValueError("Invalid GitHub repository")
        if not token:
            raise ValueError("Missing GitHub token")
        self.repository = repository
        self.url = f"https://api.github.com/repos/{repository}/issues"
        self.session = session or requests.Session()
        self.headers = {"Authorization": f"Bearer {token}",
                        "Accept": "application/vnd.github+json",
                        "User-Agent": "AgentWeather-drift-notifier"}

    def find_open(self):
        for page in range(1, 11):
            response = self.session.get(self.url, headers=self.headers,
                params={"state": "open", "per_page": 100, "page": page},
                timeout=(5, 15), allow_redirects=False)
            if response.status_code != 200:
                raise RuntimeError(f"Issue lookup HTTP {response.status_code}")
            issues = response.json()
            if not isinstance(issues, list):
                raise ValueError("Invalid issue list")
            for issue in issues:
                if "pull_request" not in issue and MARKER in (issue.get("body") or ""):
                    return self.number(issue)
            if len(issues) < 100:
                return None
        raise RuntimeError("Issue lookup exceeded page limit")

    @staticmethod
    def number(issue):
        number = issue.get("number")
        if type(number) is not int or number <= 0:
            raise ValueError("Invalid issue number")
        return number

    def create(self, notification):
        response = self.session.post(self.url, headers=self.headers,
            json={"title": TITLE, "body": issue_body(notification)},
            timeout=(5, 15), allow_redirects=False)
        if response.status_code != 201:
            raise RuntimeError(f"Issue creation HTTP {response.status_code}")
        return self.number(response.json())


def notify(db, apply=False, github=None, now=None):
    now = now or datetime.now(timezone.utc)
    notification = candidate(db, now)
    if notification is None:
        print("No recent successful forecast with a persistent drift recommendation.")
        return "not_required"
    hour = notification["_id"]
    if not apply:
        print("Dry run: notification candidate", hour.isoformat())
        print(issue_body(notification))
        print("No GitHub calls or database writes.")
        return "pending"
    previous = notification.get("delivery", {})
    if previous.get("status") in {"created", "reused"}:
        print("Notification already recorded for this hour.")
        return "already_recorded"

    def record(status, **fields):
        db["drift_notifications"].update_one(
            {"_id": hour}, {"$set": {"delivery": {
                "channel": "github_issue", "status": status,
                "updated_at": datetime.now(timezone.utc), **fields}}}
        )

    try:
        github = github or GitHubIssues(os.environ.get("GITHUB_REPOSITORY", ""),
                                        os.environ.get("GITHUB_TOKEN", ""))
        number = github.find_open()
    except Exception as error:
        record("creation_uncertain" if previous.get("status") in
               {"creating", "creation_uncertain"} else "lookup_failed",
               error_type=type(error).__name__)
        print("Drift issue lookup failed:", type(error).__name__)
        return "failed"
    if number is not None:
        status = "reused"
    elif previous.get("status") in {"creating", "creation_uncertain"}:
        print("Previous creation uncertain; not repeating POST for this hour.")
        return "uncertain"
    else:
        # The hourly workflow is serialized. Do not run another writer in parallel.
        record("creating")
        try:
            number = github.create(notification)
        except Exception as error:
            record("creation_uncertain", error_type=type(error).__name__)
            print("Drift issue creation uncertain:", type(error).__name__)
            return "uncertain"
        status = "created"
    url = f"https://github.com/{github.repository}/issues/{number}"
    record(status, issue_number=number, issue_url=url)
    print(f"Drift notification {status}: {url}")
    return status


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    from src.database.storage import connect
    client, db = connect()
    try:
        status = notify(db, apply=args.apply)
        if status in {"failed", "uncertain"}:
            raise SystemExit(1)
    finally:
        client.close()


if __name__ == "__main__":
    main()
