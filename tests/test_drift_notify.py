import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from src.agents.drift_notify import GitHubIssues, MARKER, notify


class NotificationTests(unittest.TestCase):
    def setUp(self):
        self.hour = datetime(2026, 12, 12, 12, tzinfo=timezone.utc)
        self.now = self.hour + timedelta(hours=1)
        self.db = {name: MagicMock() for name in
                   ("forecasts", "drift_logs", "drift_notifications")}
        self.db["forecasts"].find_one.return_value = {
            "_id": self.hour, "graph_state": {"status": "success"}}
        self.db["drift_logs"].find_one.return_value = {
            "decision": {"retraining_recommended": True}}
        self.notification = {"_id": self.hour}
        self.db["drift_notifications"].find_one.return_value = self.notification
        self.github = MagicMock()
        self.github.repository = "owner/repo"
        self.github.find_open.return_value = None
        self.github.create.return_value = 7

    def run_notify(self, apply=True):
        return notify(self.db, apply=apply, github=self.github, now=self.now)

    def test_dry_run(self):
        self.assertEqual(self.run_notify(False), "pending")
        self.github.find_open.assert_not_called()
        self.db["drift_notifications"].update_one.assert_not_called()

    def test_stale(self):
        self.now += timedelta(hours=4)
        self.assertEqual(self.run_notify(), "not_required")
        self.github.find_open.assert_not_called()

    def test_failed_graph(self):
        self.db["forecasts"].find_one.return_value["graph_state"]["status"] = "failed"
        self.assertEqual(self.run_notify(), "not_required")
        self.github.find_open.assert_not_called()

    def test_no_recommendation(self):
        self.db["drift_logs"].find_one.return_value["decision"]["retraining_recommended"] = False
        self.assertEqual(self.run_notify(), "not_required")
        self.github.find_open.assert_not_called()

    def test_create(self):
        self.assertEqual(self.run_notify(), "created")
        self.github.create.assert_called_once_with(self.notification)
        update = self.db["drift_notifications"].update_one.call_args.args[1]
        self.assertEqual(update["$set"]["delivery"]["issue_number"], 7)

    def test_reuse(self):
        self.github.find_open.return_value = 5
        self.assertEqual(self.run_notify(), "reused")
        self.github.create.assert_not_called()

    def test_already_recorded(self):
        self.notification["delivery"] = {"status": "created"}
        self.assertEqual(self.run_notify(), "already_recorded")
        self.github.find_open.assert_not_called()

    def test_lookup_failure(self):
        self.github.find_open.side_effect = RuntimeError()
        self.assertEqual(self.run_notify(), "failed")
        self.github.create.assert_not_called()

    def test_uncertain_creation(self):
        self.github.create.side_effect = TimeoutError()
        self.assertEqual(self.run_notify(), "uncertain")
        self.notification["delivery"] = {"status": "creation_uncertain"}
        self.assertEqual(self.run_notify(), "uncertain")
        self.github.create.assert_called_once()

    def test_uncertain_lookup_preserves_guard(self):
        self.notification["delivery"] = {"status": "creating"}
        self.github.find_open.side_effect = RuntimeError()
        self.assertEqual(self.run_notify(), "failed")
        update = self.db["drift_notifications"].update_one.call_args.args[1]
        self.assertEqual(update["$set"]["delivery"]["status"], "creation_uncertain")

    def test_api_ignores_pull_requests(self):
        session = MagicMock()
        session.get.return_value.status_code = 200
        session.get.return_value.json.return_value = [
            {"number": 1, "body": MARKER, "pull_request": {}},
            {"number": 2, "body": MARKER}]
        github = GitHubIssues("owner/repo", "test-token", session)
        self.assertEqual(github.find_open(), 2)

    def test_api_lookup_failure(self):
        session = MagicMock()
        session.get.return_value.status_code = 403
        github = GitHubIssues("owner/repo", "test-token", session)
        with self.assertRaises(RuntimeError):
            github.find_open()


if __name__ == "__main__":
    unittest.main(verbosity=2)
