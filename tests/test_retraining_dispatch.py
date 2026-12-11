import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import requests
import pandas as pd
from pymongo.errors import DuplicateKeyError

from src.agents import retraining_dispatch as dispatch


class RetrainingDispatchTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 12, 1, 10, tzinfo=timezone.utc)
        self.hour = self.now.replace(minute=0) - timedelta(hours=1)
        self.assessment = {
            "_id": self.hour,
            "observation_time": self.hour,
            "model_versions": {"target_us_aqi_24h": "model-1"},
            "decision": {
                "retraining_recommended": True,
                "persistent_data_drift": [{"reference_id": "run-1:1.0"}],
                "persistent_model_drift": []
            }
        }
        self.collection = MagicMock()
        self.collection.find_one.return_value = None
        self.control = MagicMock()
        self.control.find_one.return_value = None
        self.db = {dispatch.REQUESTS: self.collection, dispatch.CONTROL: self.control}
        self.fresh = {"eligible_targets": ["target_us_aqi_24h"]}

    def readiness(self):
        return dispatch.evaluate_readiness(self.db, self.assessment, "test-token", self.now)

    def test_not_recommended(self):
        self.assessment["decision"]["retraining_recommended"] = False
        self.assertEqual(self.readiness()["status"], "not_recommended")

    def test_stale_assessment(self):
        self.assessment["observation_time"] -= timedelta(hours=3)
        self.assertEqual(self.readiness()["status"], "stale_assessment")

    @patch.object(dispatch, "active_cutoffs", return_value=None)
    def test_changed_models(self, _):
        self.assertEqual(self.readiness()["status"], "active_models_changed")

    @patch.object(dispatch, "active_cutoffs", return_value={"target_us_aqi_24h": "cutoff"})
    @patch.object(dispatch, "fresh_readiness", return_value={"eligible_targets": []})
    def test_insufficient_data(self, _, __):
        self.assertEqual(self.readiness()["status"], "insufficient_fresh_data")

    @patch.object(dispatch, "active_cutoffs", return_value={"target_us_aqi_24h": "cutoff"})
    @patch.object(dispatch, "fresh_readiness", return_value={"eligible_targets": ["target_us_aqi_24h"]})
    def test_cooldown(self, _, __):
        self.control.find_one.return_value = {"last_attempt_at": self.now - timedelta(hours=2)}
        self.assertEqual(self.readiness()["status"], "dispatch_cooldown")

    @patch.object(dispatch, "active_cutoffs", return_value={"target_us_aqi_24h": "cutoff"})
    @patch.object(dispatch, "fresh_readiness", return_value={"eligible_targets": ["target_us_aqi_24h"]})
    def test_missing_token(self, _, __):
        result = dispatch.evaluate_readiness(self.db, self.assessment, "", self.now)
        self.assertEqual(result["status"], "missing_token")

    @patch.object(dispatch.requests, "get")
    def test_active_workflow(self, get):
        get.return_value.json.return_value = {"workflow_runs": [{"status": "queued"}]}
        self.assertEqual(dispatch.workflow_status("test-token", self.now), "workflow_active")

    @patch.object(dispatch.requests, "get")
    def test_recent_workflow(self, get):
        get.return_value.json.return_value = {"workflow_runs": [{
            "status": "completed", "head_branch": "main", "created_at": self.now.isoformat()
        }]}
        self.assertEqual(dispatch.workflow_status("test-token", self.now), "workflow_cooldown")

    @patch.object(dispatch.requests, "get")
    def test_old_workflow(self, get):
        get.return_value.json.return_value = {"workflow_runs": [{
            "status": "completed", "head_branch": "main",
            "created_at": (self.now - timedelta(hours=25)).isoformat()
        }]}
        self.assertEqual(dispatch.workflow_status("test-token", self.now), "ready")

    @patch.object(dispatch.requests, "get")
    def test_daily_run_does_not_block_full_day(self, get):
        get.return_value.json.return_value = {"workflow_runs": [{
            "status": "completed", "head_branch": "main",
            "created_at": (self.now - timedelta(hours=7)).isoformat()
        }]}
        self.assertEqual(dispatch.workflow_status("test-token", self.now), "ready")

    def test_fresh_upper_bound(self):
        target = "target_us_aqi_24h"
        cutoffs = {target: self.hour - timedelta(hours=100)}
        result = dispatch.fresh_readiness(self.db, self.assessment, cutoffs)
        self.assertEqual(result["fresh_row_upper_bounds"][target], 76)
        self.assertEqual(result["eligible_targets"], [])

    def test_exact_fresh_eligibility(self):
        target = "target_us_aqi_24h"
        cutoff = self.hour - timedelta(hours=250)
        stamps = pd.date_range(cutoff + timedelta(hours=1), periods=226, freq="h")
        raw = pd.DataFrame({target: 100.0}, index=stamps)
        data = {"raw": raw, "test": raw, "features": []}
        with (
            patch("src.models.training_data.prepare_training_data", return_value=data),
            patch("src.pipelines.training_pipeline.eligible_rows", return_value=raw)
        ):
            result = dispatch.fresh_readiness(self.db, self.assessment, {target: cutoff})
        self.assertEqual(result["fresh_rows_checked"][target], 226)
        self.assertEqual(result["eligible_targets"], [target])

    def execute(self, save, status="ready"):
        with patch.object(dispatch, "evaluate_readiness", return_value={"status": status}):
            return dispatch.handle_retraining(self.db, self.assessment, save=save, token="test-token", now=self.now)

    @patch.object(dispatch, "request_workflow")
    def test_dry_run(self, post):
        self.assertEqual(self.execute(False)["status"], "ready")
        self.collection.insert_one.assert_not_called()
        self.control.update_one.assert_not_called()
        post.assert_not_called()

    @patch.object(dispatch, "request_workflow")
    def test_blocked_request_saved(self, post):
        self.assertEqual(self.execute(True, "insufficient_fresh_data")["status"], "insufficient_fresh_data")
        self.collection.insert_one.assert_called_once()
        post.assert_not_called()

    @patch.object(dispatch, "request_workflow", return_value=204)
    @patch.object(dispatch, "claim_dispatch", return_value=True)
    def test_successful_dispatch(self, claim, post):
        self.assertEqual(self.execute(True)["status"], "dispatched")
        claim.assert_called_once()
        post.assert_called_once_with("test-token")
        self.collection.update_one.assert_called_once()

    @patch.object(dispatch, "request_workflow")
    @patch.object(dispatch, "claim_dispatch", return_value=False)
    def test_concurrent_dispatch_blocked(self, _, post):
        self.assertEqual(self.execute(True)["status"], "dispatch_cooldown")
        post.assert_not_called()

    @patch.object(dispatch, "request_workflow", side_effect=requests.Timeout)
    @patch.object(dispatch, "claim_dispatch", return_value=True)
    def test_uncertain_dispatch(self, _, post):
        self.assertEqual(self.execute(True)["status"], "dispatch_unconfirmed")
        post.assert_called_once()

    @patch.object(dispatch, "request_workflow")
    def test_duplicate_assessment(self, post):
        self.collection.find_one.return_value = {"status": "dispatched"}
        self.assertEqual(self.execute(True)["status"], "dispatched")
        self.collection.insert_one.assert_not_called()
        post.assert_not_called()

    def test_atomic_claim(self):
        self.control.update_one.return_value.matched_count = 1
        self.assertTrue(dispatch.claim_dispatch(self.db, self.hour, self.now))
        self.control.update_one.side_effect = DuplicateKeyError("already claimed")
        self.assertFalse(dispatch.claim_dispatch(self.db, self.hour, self.now))

    @patch.object(dispatch.requests, "post")
    def test_dispatch_payload(self, post):
        post.return_value.status_code = 204
        self.assertEqual(dispatch.request_workflow("test-token"), 204)
        self.assertEqual(post.call_args.kwargs["json"], {"ref": "main", "inputs": {"apply": "true"}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
