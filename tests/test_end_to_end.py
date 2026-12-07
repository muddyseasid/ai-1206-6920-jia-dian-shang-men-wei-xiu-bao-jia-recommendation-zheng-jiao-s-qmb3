"""End-to-end integration tests across all 8 repair_quote_ab subsystems, CLI, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from repair_quote_ab.ab_engine import RepairQuoteABEngine
from repair_quote_ab.cli import main as cli_main
from repair_quote_ab.http_api import serve_http


class TestEndToEndRepairQuoteAB(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e_repair_ab.sqlite3"
        self.engine = RepairQuoteABEngine(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_demo_scenario_produces_verified_ledger_and_export(self) -> None:
        export_path = Path(self.tmp_dir.name) / "demo_export.json"
        res = self.engine.run_demo_scenario(export_path=export_path)
        self.assertEqual(len(res["decisions"]), 3)
        self.assertFalse(res["srm"]["is_srm_detected"])
        self.assertTrue(res["ledger_verification"]["all_valid"])
        self.assertTrue(export_path.is_file())

    def test_degraded_scenario_isolates_ood_detects_overlap_and_trips_breaker(self) -> None:
        export_path = Path(self.tmp_dir.name) / "degraded_export.json"
        res = self.engine.run_degraded_scenario(export_path=export_path)
        ood_decs = res["ood_and_dirty_decisions"]
        self.assertTrue(all(d["fallback_used"] for d in ood_decs))
        self.assertEqual(len(res["overlapping_window_audit"]), 1)
        self.assertTrue(res["srm_skew"]["is_srm_detected"])
        self.assertEqual(res["welford_zero_variance"]["diagnostic_code"], "ZERO_VARIANCE_BUCKET")
        self.assertTrue(res["breaker_auto_rollback"]["evaluation"]["tripped"])
        self.assertEqual(res["empty_bucket_uplift"]["status_code"], "EMPTY_BUCKET")
        self.assertTrue(res["ledger_verification"]["all_valid"])

    def test_breaker_rollback_broadcast_invalidates_downstream_caches(self) -> None:
        # Prime matrix and ledger caches with initial v1 config_hash
        sample_req = {
            "ticket_id": "WO-CACHE-001",
            "appliance_type": "空调",
            "fault_category": "压缩机不启动",
            "city_code": "SH-021",
            "city_tier": "T1",
            "warranty_status": "保外",
            "estimated_parts_cents": 42000,
            "base_quote_cents": 65000,
            "request_ts_utc": "2026-11-18T10:00:00+08:00",
            "feature_logits": [3.5, 1.2, 0.1, -1.0],
        }
        first_dec = self.engine.decide_quote(sample_req)
        v1_hash = first_dec["config_hash"]
        self.engine.ledger.get_summary()
        prev_matrix_inv = self.engine.matrix.invalidation_count
        prev_breaker_inv = self.engine.breaker.invalidation_count
        prev_ledger_inv = self.engine.ledger.invalidation_count

        # Trigger 7-day rework rate spike -> automatic registry rollback & cache invalidation
        trip_res = self.engine.evaluate_guardrail_and_maybe_rollback(
            {
                "experiment_id": "exp_tiered_flat_quote_v2",
                "variant_id": "treatment_tiered_flat",
                "window_days": 7,
                "sample_count": 200,
                "rework_count_7d": 32,
                "complaint_count_7d": 2,
                "observed_at_utc": "2026-11-18T12:00:00Z",
            }
        )
        rb = trip_res["rollback_receipt"]
        self.assertIsNotNone(rb)
        self.assertNotEqual(rb["config_hash"], v1_hash)
        self.assertEqual(
            set(rb["invalidated_modules"]),
            {"quote_ortho_matrix", "rework_breaker_gate", "repair_ab_ledger"},
        )
        self.assertEqual(self.engine.matrix.invalidation_count, prev_matrix_inv + 1)
        self.assertEqual(self.engine.breaker.invalidation_count, prev_breaker_inv + 1)
        self.assertEqual(self.engine.ledger.invalidation_count, prev_ledger_inv + 1)

        second_dec = self.engine.decide_quote(sample_req)
        self.assertEqual(second_dec["config_hash"], rb["config_hash"])
        self.assertTrue(second_dec["arbitration"]["cache_rebuilt"])
        self.assertNotEqual(second_dec["arbitration"]["primary_experiment_id"], "exp_tiered_flat_quote_v2")

    def test_http_api_healthz_decide_and_stale_publish_conflict(self) -> None:
        server = serve_http("127.0.0.1", 0, self.engine)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["active_version"], 1)

            req_body = json.dumps(
                {
                    "ticket_id": "WO-HTTP-1",
                    "appliance_type": "REFRIGERATOR",
                    "fault_category": "REFRIGERANT_LEAK",
                    "city_code": "CD-028",
                    "city_tier": "T2",
                    "warranty_status": "OUT_OF_WARRANTY",
                    "estimated_parts_cents": 28000,
                    "base_quote_cents": 45000,
                    "request_ts_utc": "2026-11-18T08:00:00Z",
                    "feature_logits": [3.4, 1.0, -0.2, -1.0],
                }
            ).encode("utf-8")
            http_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/ab/decide",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(http_req, timeout=3) as resp:
                dec = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(dec["status_code"], "DECISION_ISSUED")

            stale_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/registry/publish",
                data=json.dumps({"expected_version": 0, "reason": "stale"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(err_ctx.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_demo_and_degraded_commands_exit_zero(self) -> None:
        self.assertEqual(cli_main(["demo"]), 0)
        self.assertEqual(cli_main(["degraded"]), 0)

    def test_global_emergency_stop_overrides_all_experiments(self) -> None:
        res = self.engine.decide_quote(
            {
                "ticket_id": "WO-STOP-1",
                "appliance_type": "AIR_CONDITIONER",
                "fault_category": "COMPRESSOR_FAILURE",
                "city_code": "SH-021",
                "city_tier": "T1",
                "warranty_status": "OUT_OF_WARRANTY",
                "estimated_parts_cents": 45000,
                "base_quote_cents": 68000,
                "request_ts_utc": "2026-11-18T02:15:00Z",
                "feature_logits": [3.6, 1.2, 0.2, -1.1],
            },
            force_emergency_stop=True,
        )
        self.assertTrue(res["fallback_used"])
        self.assertEqual(res["quote_strategy"], "STANDARD_LABOR_PLUS_PARTS")
        self.assertEqual(res["arbitration"]["primary_domain_type"], "GLOBAL_EMERGENCY_STOP")

    def test_stale_legacy_revision_sample_never_rolls_back_live_experiment(self) -> None:
        rev_before = self.engine.registry.get_active_revision()
        assert rev_before is not None
        states_before = len(self.engine.store.list_breaker_states())
        vouchers_before = len(self.engine.ledger.list_breaker_vouchers(limit=10000))

        rejected = self.engine.evaluate_guardrail_and_maybe_rollback(
            {
                "experiment_id": "exp_tiered_flat_quote_v2",
                "variant_id": "treatment_tiered_flat",
                "window_days": 7,
                "sample_count": 200,
                "rework_count_7d": 60,
                "complaint_count_7d": 20,
                "sample_config_hash": "cfg_superseded_old_revision",
                "observed_at_utc": "2026-11-19T08:00:00Z",
            }
        )
        evaluation = rejected["evaluation"]
        self.assertTrue(rejected["rejected"])
        self.assertFalse(evaluation["accepted"])
        self.assertEqual(evaluation["reason_code"], "STALE_REVISION_SAMPLE_REJECTED")
        self.assertFalse(evaluation["tripped"])
        self.assertIsNone(rejected["rollback_receipt"])
        self.assertIsNone(rejected["breaker_voucher"])
        self.assertTrue(evaluation["disposition_basis"]["stale_sample"])

        # No state row written, no revision advanced, no voucher chained.
        self.assertEqual(len(self.engine.store.list_breaker_states()), states_before)
        self.assertEqual(
            self.engine.registry.get_active_revision().version, rev_before.version
        )
        self.assertEqual(
            len(self.engine.ledger.list_breaker_vouchers(limit=10000)), vouchers_before
        )

    def test_control_comovement_mean_breach_observes_without_rollback(self) -> None:
        rev_before = self.engine.registry.get_active_revision().version
        res = self.engine.evaluate_guardrail_and_maybe_rollback(
            {
                "experiment_id": "exp_tiered_flat_quote_v2",
                "variant_id": "treatment_tiered_flat",
                "window_days": 7,
                "sample_count": 40,
                "rework_count_7d": 4,  # 10% mean over 8% threshold, weak evidence
                "complaint_count_7d": 0,
                "control": {
                    "variant_id": "control_standard_quote",
                    "sample_count": 400,
                    "rework_count_7d": 40,  # identical 10% systemic rise
                    "complaint_count_7d": 0,
                },
                "observed_at_utc": "2026-11-19T08:00:00Z",
            }
        )
        evaluation = res["evaluation"]
        self.assertFalse(evaluation["tripped"])
        self.assertEqual(evaluation["current_state"], "WARNING")
        self.assertEqual(evaluation["reason_code"], "CONTROL_COMOVEMENT_WARNING_HOLD")
        self.assertIsNone(res["rollback_receipt"])
        self.assertIsNone(res["breaker_voucher"])
        # Warning state is persisted but no revision is advanced.
        self.assertEqual(self.engine.registry.get_active_revision().version, rev_before)
        row = next(
            r
            for r in self.engine.store.list_breaker_states()
            if r["experiment_id"] == "exp_tiered_flat_quote_v2"
        )
        self.assertEqual(row["state"], "WARNING")

    def test_srm_skew_isolation_bypasses_routing_and_records_evidence_voucher(self) -> None:
        # A request that would normally land on the experiment rule pre-isolation.
        req = {
            "ticket_id": "WO-SRM-BYPASS-1",
            "appliance_type": "AIR_CONDITIONER",
            "fault_category": "COMPRESSOR_FAILURE",
            "city_code": "SH-021",
            "city_tier": "T1",
            "warranty_status": "OUT_OF_WARRANTY",
            "estimated_parts_cents": 42000,
            "base_quote_cents": 65000,
            "request_ts_utc": "2026-11-18T10:00:00+08:00",
            "feature_logits": [3.5, 1.2, 0.1, -1.0],
        }
        before = self.engine.decide_quote(req)
        pre_rollback_hash = self.engine.breaker.active_config_hash
        target_exp = "exp_tiered_flat_quote_v2"

        trip = self.engine.evaluate_guardrail_and_maybe_rollback(
            {
                "experiment_id": target_exp,
                "variant_id": "treatment_tiered_flat",
                "window_days": 7,
                "sample_count": 1000,
                "rework_count_7d": 10,
                "complaint_count_7d": 1,
                "traffic_buckets": [
                    {"variant_id": "control_standard_quote", "observed_count": 680, "expected_ratio": 0.5},
                    {"variant_id": "treatment_tiered_flat", "observed_count": 320, "expected_ratio": 0.5},
                ],
                "observed_at_utc": "2026-11-19T08:00:00Z",
            }
        )
        evaluation = trip["evaluation"]
        self.assertTrue(evaluation["tripped"])
        self.assertTrue(evaluation["bypass_routing"])
        self.assertEqual(evaluation["reason_code"], "SRM_TRAFFIC_CONTAMINATION_TRIP")
        self.assertIn(target_exp, self.engine.breaker.list_tripped_experiments())
        self.assertIsNotNone(trip["rollback_receipt"])

        voucher = trip["breaker_voucher"]
        self.assertIsNotNone(voucher)
        basis = voucher["disposition_basis"]
        self.assertEqual(basis["reason_code"], "SRM_TRAFFIC_CONTAMINATION_TRIP")
        self.assertTrue(basis["srm_skewed"])
        self.assertTrue(basis["srm_evidence"]["significant"])
        # The voucher captures the config_hash that was live when the evidence was judged.
        self.assertEqual(basis["active_config_hash"], pre_rollback_hash)
        self.assertEqual(voucher["config_hash"], trip["rollback_receipt"]["config_hash"])

        # Subsequent tickets bypass the isolated experiment (its rules are disabled).
        after = self.engine.decide_quote(req)
        self.assertNotEqual(
            after["arbitration"]["primary_experiment_id"], target_exp
        )
        active_rev = self.engine.registry.get_active_revision()
        target_rules = [
            r
            for r in active_rev.layers.get("rules", [])
            if r.get("experiment_id") == target_exp
        ]
        self.assertTrue(target_rules)
        self.assertTrue(all(not r.get("enabled", True) for r in target_rules))
        self.assertNotEqual(before["config_hash"], after["config_hash"])

        # Voucher hash chain still verifies with the disposition basis embedded.
        self.assertTrue(self.engine.ledger.verify_chains().all_valid)


if __name__ == "__main__":
    unittest.main()
