"""Unit tests for rework_breaker_gate evidence-aware 7-day rework circuit breaker."""

from __future__ import annotations

import unittest

from repair_quote_ab.rework_breaker_gate import (
    BREAKER_ARMED,
    BREAKER_COOLDOWN,
    BREAKER_TRIPPED,
    BREAKER_WARNING,
    BreakerPolicy,
    ControlGroupSample,
    ExperimentHealthSample,
    REASON_CONTROL_COMOVEMENT_HOLD,
    REASON_INSUFFICIENT_SAMPLES,
    REASON_REWORK_BREACH,
    REASON_SRM_TRIP,
    REASON_STALE_SAMPLE_REJECTED,
    REASON_WEAK_EVIDENCE_HOLD,
    ReworkBreakerGateService,
    TrafficSplitBucket,
    two_proportion_z_test,
)


def _sample(**overrides) -> ExperimentHealthSample:
    base = dict(
        experiment_id="exp_flat",
        variant_id="treatment",
        window_days=7,
        sample_count=200,
        rework_count_7d=6,
        complaint_count_7d=2,
        observed_at_utc="2026-11-18T08:00:00Z",
    )
    base.update(overrides)
    return ExperimentHealthSample(**base)


class TestReworkBreakerGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = BreakerPolicy(
            max_rework_rate_7d=0.08,
            max_complaint_rate_7d=0.035,
            warning_ratio=0.75,
            min_samples_to_trip=30,
            cooldown_seconds=3600,
            srm_alpha=0.001,
            difference_alpha=0.01,
        )
        self.gate = ReworkBreakerGateService(policy=self.policy)

    # ------------------------------------------------------------------
    # Baseline state transitions
    # ------------------------------------------------------------------
    def test_healthy_sample_remains_armed(self) -> None:
        res = self.gate.evaluate(_sample())
        self.assertEqual(res.current_state, BREAKER_ARMED)
        self.assertFalse(res.tripped)
        self.assertTrue(res.accepted)
        self.assertFalse(res.bypass_routing)
        self.assertIsNone(res.rollback_directive)
        self.assertIsNotNone(res.disposition_basis)
        self.assertEqual(res.disposition_basis.decision, "HOLD_HEALTHY")

    def test_warning_band_before_trip(self) -> None:
        res = self.gate.evaluate(_sample(rework_count_7d=13))  # 6.5% >= 6% warning line
        self.assertEqual(res.current_state, BREAKER_WARNING)
        self.assertFalse(res.tripped)
        self.assertFalse(res.bypass_routing)

    def test_insufficient_samples_do_not_false_trip(self) -> None:
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_small",
                sample_count=5,
                rework_count_7d=2,
                complaint_count_7d=1,
            )
        )
        self.assertFalse(res.tripped)
        self.assertEqual(res.reason_code, REASON_INSUFFICIENT_SAMPLES)
        self.assertTrue(res.accepted)

    # ------------------------------------------------------------------
    # Observe vs isolate: mean breach alone must NOT isolate
    # ------------------------------------------------------------------
    def test_mean_breach_with_wilson_low_below_threshold_only_warns(self) -> None:
        # 14% mean > 8% threshold, but with n=200 the Wilson lower bound (~9.8%? no):
        # 28/200 = 0.14, Wilson low ~ 0.0981 which still exceeds 0.08, so use a smaller,
        # noisier sample whose mean crosses but lower bound does not.
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_weak",
                sample_count=40,
                rework_count_7d=4,  # 10% mean > 8%, Wilson low ~ 0.040 < 8%
                complaint_count_7d=0,
            )
        )
        self.assertGreater(res.rework_rate_7d, 0.08)
        self.assertLess(res.rework_wilson_low, 0.08)
        self.assertFalse(res.tripped)
        self.assertEqual(res.current_state, BREAKER_WARNING)
        self.assertEqual(res.reason_code, REASON_WEAK_EVIDENCE_HOLD)
        self.assertFalse(res.bypass_routing)
        self.assertIn("rework_rate_7d", res.disposition_basis.mean_breach_metrics)
        self.assertEqual(res.disposition_basis.wilson_breach_metrics, ())

    def test_wilson_lower_bound_breach_trips_and_emits_rollback(self) -> None:
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_strong",
                sample_count=200,
                rework_count_7d=28,  # 14% > 8%, Wilson low ~9.8% > 8%
                complaint_count_7d=3,
            )
        )
        self.assertGreater(res.rework_wilson_low, 0.08)
        self.assertEqual(res.current_state, BREAKER_TRIPPED)
        self.assertTrue(res.tripped)
        self.assertTrue(res.bypass_routing)
        self.assertIsNotNone(res.rollback_directive)
        assert res.rollback_directive is not None
        self.assertEqual(res.rollback_directive.target_strategy, "BASELINE_FALLBACK")
        self.assertEqual(res.rollback_directive.reason_code, REASON_REWORK_BREACH)
        self.assertIn("exp_strong", self.gate.list_tripped_experiments())
        # The disposition basis records the strong evidence behind isolation.
        basis = res.disposition_basis
        self.assertEqual(basis.decision, "ISOLATE_RATE_BREACH")
        self.assertIn("rework_rate_7d", basis.wilson_breach_metrics)

    def test_complaint_rate_strong_breach_trips_breaker(self) -> None:
        # 10/100 = 10% complaint, Wilson low ~5.5% > 3.5%.
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_care",
                sample_count=100,
                rework_count_7d=4,
                complaint_count_7d=10,
            )
        )
        self.assertTrue(res.tripped)
        self.assertGreater(res.complaint_wilson_low, 0.035)

    def test_complaint_mean_breach_alone_only_warns(self) -> None:
        # 4/100 = 4% > 3.5%, Wilson low ~1.6% < 3.5%.
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_care_weak",
                sample_count=100,
                rework_count_7d=2,
                complaint_count_7d=4,
            )
        )
        self.assertFalse(res.tripped)
        self.assertEqual(res.current_state, BREAKER_WARNING)
        self.assertEqual(res.reason_code, REASON_WEAK_EVIDENCE_HOLD)

    # ------------------------------------------------------------------
    # Contemporaneous control group rising in lock-step suppresses rollback
    # ------------------------------------------------------------------
    def test_control_comovement_holds_rollback_when_arms_inseparable(self) -> None:
        # Treatment 10% > 8%; control 10% too, identical rates -> z = 0, not significant.
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_comove",
                sample_count=40,
                rework_count_7d=4,
                complaint_count_7d=0,
                control=ControlGroupSample(
                    sample_count=400,
                    rework_count_7d=40,
                    complaint_count_7d=0,
                ),
            )
        )
        self.assertFalse(res.tripped)
        self.assertEqual(res.current_state, BREAKER_WARNING)
        self.assertEqual(res.reason_code, REASON_CONTROL_COMOVEMENT_HOLD)
        self.assertIn("rework_rate_7d", res.disposition_basis.held_back_metrics)
        self.assertIsNotNone(res.disposition_basis.rework_comovement)
        self.assertFalse(res.disposition_basis.rework_comovement.significant)

    def test_control_elevated_but_separable_treatment_still_trips(self) -> None:
        # Treatment 30/100 = 30% (Wilson low ~21.9% > 8%); control 10/200 = 5%.
        # Control is below the 6% warning line anyway, and the arms separate clearly.
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_sep",
                sample_count=100,
                rework_count_7d=30,
                complaint_count_7d=0,
                control=ControlGroupSample(
                    sample_count=200,
                    rework_count_7d=10,
                    complaint_count_7d=0,
                ),
            )
        )
        self.assertTrue(res.tripped)
        self.assertEqual(res.reason_code, REASON_REWORK_BREACH)
        self.assertTrue(res.disposition_basis.rework_comovement.significant)
        self.assertEqual(res.disposition_basis.held_back_metrics, ())

    def test_control_comovement_even_with_wilson_breach_is_held(self) -> None:
        # Both arms show statistically identical elevated rates: a systemic shock must
        # not be blamed on the treatment experiment.
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_systemic",
                sample_count=300,
                rework_count_7d=60,  # 20%, Wilson low ~15.8% > 8%
                complaint_count_7d=0,
                control=ControlGroupSample(
                    sample_count=300,
                    rework_count_7d=60,  # identical 20%
                    complaint_count_7d=0,
                ),
            )
        )
        self.assertFalse(res.tripped)
        self.assertEqual(res.reason_code, REASON_CONTROL_COMOVEMENT_HOLD)
        self.assertIn("rework_rate_7d", res.disposition_basis.held_back_metrics)

    # ------------------------------------------------------------------
    # SRM proportion test confirmed skew isolates and forces routing bypass
    # ------------------------------------------------------------------
    def test_srm_proportion_test_confirmed_skew_trips_even_with_healthy_rates(self) -> None:
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_srm",
                sample_count=1000,
                rework_count_7d=10,
                complaint_count_7d=1,
                traffic_buckets=(
                    TrafficSplitBucket("control", 680, 0.5),
                    TrafficSplitBucket("treatment", 320, 0.5),
                ),
            )
        )
        self.assertTrue(res.tripped)
        self.assertTrue(res.bypass_routing)
        self.assertEqual(res.reason_code, REASON_SRM_TRIP)
        basis = res.disposition_basis
        self.assertTrue(basis.srm_skewed)
        self.assertIsNotNone(basis.srm_evidence)
        self.assertTrue(basis.srm_evidence.significant)
        self.assertIn("exp_srm", self.gate.list_tripped_experiments())

    def test_balanced_traffic_passes_srm_and_does_not_trip(self) -> None:
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_balanced",
                traffic_buckets=(
                    TrafficSplitBucket("control", 502, 0.5),
                    TrafficSplitBucket("treatment", 498, 0.5),
                ),
            )
        )
        self.assertFalse(res.tripped)
        self.assertFalse(res.disposition_basis.srm_skewed)
        self.assertFalse(res.disposition_basis.srm_evidence.significant)

    def test_explicit_srm_skewed_flag_also_isolates(self) -> None:
        res = self.gate.evaluate(
            _sample(experiment_id="exp_flag", srm_skewed=True)
        )
        self.assertTrue(res.tripped)
        self.assertEqual(res.reason_code, REASON_SRM_TRIP)

    # ------------------------------------------------------------------
    # Late legacy-revision samples never trigger a new-revision rollback
    # ------------------------------------------------------------------
    def test_stale_config_hash_sample_is_rejected_without_state_change(self) -> None:
        # First establish a healthy state under the active hash.
        first = self.gate.evaluate(_sample(experiment_id="exp_versioned"))
        self.assertEqual(first.current_state, BREAKER_ARMED)

        stale = self.gate.evaluate(
            _sample(
                experiment_id="exp_versioned",
                sample_count=200,
                rework_count_7d=60,  # would otherwise trip hard
                sample_config_hash="cfg_old_revision",
            )
        )
        self.assertFalse(stale.accepted)
        self.assertEqual(stale.reason_code, REASON_STALE_SAMPLE_REJECTED)
        self.assertFalse(stale.tripped)
        self.assertIsNone(stale.rollback_directive)
        # State machine untouched; the experiment keeps serving traffic.
        self.assertEqual(self.gate.get_state("exp_versioned"), BREAKER_ARMED)
        self.assertNotIn("exp_versioned", self.gate.list_tripped_experiments())
        self.assertTrue(stale.disposition_basis.stale_sample)

    def test_sample_matching_active_hash_is_accepted(self) -> None:
        self.gate.invalidate_config("cfg_live", new_policy=self.policy)
        res = self.gate.evaluate(
            _sample(experiment_id="exp_live", sample_config_hash="cfg_live")
        )
        self.assertTrue(res.accepted)

    def test_blank_sample_hash_treated_as_legacy_compatible(self) -> None:
        # Samples without a hash (older producers) must keep working as before.
        res = self.gate.evaluate(_sample(experiment_id="exp_nohash"))
        self.assertTrue(res.accepted)

    # ------------------------------------------------------------------
    # State lifecycle
    # ------------------------------------------------------------------
    def test_cooldown_and_reset_after_elapsed_window(self) -> None:
        self.gate.evaluate(
            _sample(
                experiment_id="exp_reset",
                sample_count=100,
                rework_count_7d=15,
                complaint_count_7d=1,
            )
        )
        state_cool = self.gate.force_cooldown("exp_reset", observed_at_utc="2026-11-18T08:00:00Z")
        self.assertEqual(state_cool, BREAKER_COOLDOWN)
        ok_early, st_early = self.gate.attempt_reset("exp_reset", "2026-11-18T08:30:00Z")
        self.assertFalse(ok_early)
        self.assertEqual(st_early, BREAKER_COOLDOWN)
        ok_ready, st_ready = self.gate.attempt_reset("exp_reset", "2026-11-18T09:05:00Z")
        self.assertTrue(ok_ready)
        self.assertEqual(st_ready, BREAKER_ARMED)

    def test_config_invalidation_updates_policy_thresholds(self) -> None:
        self.gate.invalidate_config(
            "cfg_v2_tight",
            new_policy={"max_rework_rate_7d": 0.04, "min_samples_to_trip": 20},
        )
        self.assertEqual(self.gate.active_config_hash, "cfg_v2_tight")
        self.assertEqual(self.gate.invalidation_count, 1)
        res = self.gate.evaluate(
            _sample(
                experiment_id="exp_tight",
                sample_count=200,
                rework_count_7d=20,  # 10% with Wilson low ~6.5% > 4%
                complaint_count_7d=0,
            )
        )
        self.assertTrue(res.tripped)

    def test_already_tripped_experiment_stays_isolated(self) -> None:
        self.gate.evaluate(
            _sample(
                experiment_id="exp_locked",
                sample_count=200,
                rework_count_7d=28,
                complaint_count_7d=0,
            )
        )
        follow = self.gate.evaluate(
            _sample(
                experiment_id="exp_locked",
                sample_count=200,
                rework_count_7d=1,
                complaint_count_7d=0,
            )
        )
        self.assertEqual(follow.current_state, BREAKER_TRIPPED)
        self.assertTrue(follow.bypass_routing)
        self.assertIsNone(follow.rollback_directive)

    # ------------------------------------------------------------------
    # Two-proportion z-test math
    # ------------------------------------------------------------------
    def test_two_proportion_z_test_detects_real_difference(self) -> None:
        evidence = two_proportion_z_test(
            treatment_successes=30,
            treatment_total=100,
            control_successes=10,
            control_total=200,
            alpha=0.01,
            metric_name="rework_rate_7d",
        )
        self.assertIsNotNone(evidence)
        self.assertTrue(evidence.significant)
        self.assertGreater(evidence.statistic, 0.0)

    def test_two_proportion_z_test_equal_rates_not_significant(self) -> None:
        evidence = two_proportion_z_test(
            treatment_successes=20,
            treatment_total=100,
            control_successes=40,
            control_total=200,
            alpha=0.01,
            metric_name="rework_rate_7d",
        )
        self.assertIsNotNone(evidence)
        self.assertFalse(evidence.significant)
        self.assertAlmostEqual(evidence.statistic, 0.0, places=6)

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.gate.evaluate(_sample(rework_count_7d=-1))
        with self.assertRaises(ValueError):
            self.gate.evaluate(
                _sample(
                    control=ControlGroupSample(
                        sample_count=10, rework_count_7d=-1, complaint_count_7d=0
                    )
                )
            )


if __name__ == "__main__":
    unittest.main()
