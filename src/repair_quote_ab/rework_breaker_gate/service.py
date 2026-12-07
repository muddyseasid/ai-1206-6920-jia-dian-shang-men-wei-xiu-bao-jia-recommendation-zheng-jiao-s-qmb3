"""7-day rework and complaint circuit breaker state machine with evidence-aware dispositions.

Decision philosophy
-------------------
Premature isolation kills healthy quote experiments, but waiting for bulletproof
evidence accumulates avoidable rework cost.  The breaker therefore separates weak
from strong statistical evidence:

* A treatment *mean* crossing the guardrail only produces a WARNING observation
  unless the Wilson lower confidence bound also crosses the same threshold.
* A contemporaneous control-group rise (shared/systemic shock) suppresses the
  treatment-only rollback when a two-proportion z-test cannot separate the arms.
* A sample-ratio proportion test (Pearson chi-squared, SRM) confirming severe
  traffic skew isolates the experiment regardless of rate evidence, because the
  rate comparison itself is no longer trustworthy.
* Samples tagged with an older ``sample_config_hash`` are rejected: legacy revision
  traffic can never trigger a rollback of the currently live revision.

Every accepted/rejected evaluation emits a :class:`DispositionBasis` describing the
exact evidence and thresholds behind the disposition, which the ledger folds into the
hash-chained breaker voucher.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from repair_quote_ab.srm_skew_monitor.service import chi2_survival_pvalue

from .contracts import (
    BREAKER_ARMED,
    BREAKER_COOLDOWN,
    BREAKER_TRIPPED,
    BREAKER_WARNING,
    REASON_ALREADY_ISOLATED,
    REASON_COMPLAINT_BREACH,
    REASON_CONTROL_COMOVEMENT_HOLD,
    REASON_HEALTHY,
    REASON_INSUFFICIENT_SAMPLES,
    REASON_REWORK_BREACH,
    REASON_SRM_TRIP,
    REASON_STALE_SAMPLE_REJECTED,
    REASON_WARNING,
    REASON_WEAK_EVIDENCE_HOLD,
    REASON_ZERO_SAMPLE,
    BreakerEvaluation,
    BreakerPolicy,
    ControlGroupSample,
    DispositionBasis,
    ExperimentHealthSample,
    ProportionTestEvidence,
    RollbackDirective,
    TrafficSplitBucket,
)


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """Compute Wilson score interval lower bound safely when total or successes are zero."""
    if total <= 0:
        return 0.0
    p = min(1.0, max(0.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denom)


def two_proportion_z_test(
    treatment_successes: int,
    treatment_total: int,
    control_successes: int,
    control_total: int,
    alpha: float,
    metric_name: str,
) -> ProportionTestEvidence | None:
    """Pooled two-proportion one-sided z-test: is the treatment rate above control?

    Returns ``None`` when either arm lacks data or the pooled variance degenerates.
    The squared z statistic is chi-squared distributed with one degree of freedom,
    so the upper-tail p-value is reused from the SRM chi-squared implementation.
    """
    if treatment_total <= 0 or control_total <= 0:
        return None
    p_t = treatment_successes / treatment_total
    p_c = control_successes / control_total
    pooled = (treatment_successes + control_successes) / (treatment_total + control_total)
    se_sq = pooled * (1.0 - pooled) * (1.0 / treatment_total + 1.0 / control_total)
    if se_sq <= 0.0:
        # Degenerate pooled rate (all-zero or all-one) => difference is zero by construction.
        return ProportionTestEvidence(
            test_name=f"two_proportion_z:{metric_name}",
            statistic=0.0,
            p_value=1.0,
            alpha=alpha,
            significant=False,
            detail="degenerate_pooled_variance",
        )
    z_stat = (p_t - p_c) / math.sqrt(se_sq)
    chi2_stat = z_stat * z_stat
    # One-sided test (treatment > control): halve the two-sided chi2 tail, clamped.
    p_value = min(1.0, chi2_survival_pvalue(chi2_stat, df=1) / 2.0)
    return ProportionTestEvidence(
        test_name=f"two_proportion_z:{metric_name}",
        statistic=round(z_stat, 6),
        p_value=round(p_value, 8),
        alpha=alpha,
        significant=p_value < alpha and z_stat > 0.0,
        detail=f"p_t={p_t:.6f},p_c={p_c:.6f},pooled={pooled:.6f}",
    )


def srm_proportion_test(
    buckets: tuple[TrafficSplitBucket, ...],
    alpha: float,
) -> ProportionTestEvidence | None:
    """Pearson chi-squared proportion test on observed vs expected traffic allocation."""
    if len(buckets) < 2:
        return None
    total = sum(b.observed_count for b in buckets)
    ratio_total = sum(b.expected_ratio for b in buckets)
    if total <= 0 or ratio_total <= 0.0:
        return None
    chi2_stat = 0.0
    max_dev = 0.0
    for bucket in buckets:
        expected = total * (bucket.expected_ratio / ratio_total)
        if expected <= 0.0:
            continue
        diff = bucket.observed_count - expected
        chi2_stat += (diff * diff) / expected
        max_dev = max(max_dev, abs(diff / expected))
    p_value = chi2_survival_pvalue(chi2_stat, df=len(buckets) - 1)
    return ProportionTestEvidence(
        test_name="pearson_chi2_srm",
        statistic=round(chi2_stat, 6),
        p_value=round(p_value, 8),
        alpha=alpha,
        significant=p_value < alpha,
        detail=f"df={len(buckets) - 1},max_relative_deviation={max_dev:.6f}",
    )


def _parse_epoch_or_none(ts: str) -> float | None:
    text = (ts or "").strip()
    if not text:
        return None
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


class ReworkBreakerGateService:
    """Tracks per-experiment breaker states and emits automatic baseline rollback directives."""

    def __init__(self, policy: BreakerPolicy | None = None) -> None:
        self._policy = policy or BreakerPolicy()
        self._active_config_hash: str = "default"
        self._states: dict[str, str] = {}
        self._tripped_at_epoch: dict[str, float] = {}
        self._invalidation_count: int = 0

    @property
    def policy(self) -> BreakerPolicy:
        return self._policy

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_config(
        self,
        new_config_hash: str,
        new_policy: BreakerPolicy | dict | None = None,
    ) -> None:
        """Clear cached policy thresholds and bind to new config_hash on registry rollout."""
        if new_config_hash != self._active_config_hash:
            self._active_config_hash = new_config_hash
            self._invalidation_count += 1
            if new_policy is not None:
                self._policy = (
                    new_policy
                    if isinstance(new_policy, BreakerPolicy)
                    else BreakerPolicy.from_mapping(new_policy)
                )

    def get_state(self, experiment_id: str) -> str:
        return self._states.get(experiment_id, BREAKER_ARMED)

    def list_tripped_experiments(self) -> frozenset[str]:
        """Experiment IDs whose subsequent tickets must bypass experiment routing."""
        return frozenset(
            exp_id
            for exp_id, state in self._states.items()
            if state in {BREAKER_TRIPPED, BREAKER_COOLDOWN}
        )

    def force_cooldown(self, experiment_id: str, observed_at_utc: str = "") -> str:
        """Transition a tripped experiment into cooldown before potential re-arming."""
        current = self.get_state(experiment_id)
        if current != BREAKER_TRIPPED:
            return current
        self._states[experiment_id] = BREAKER_COOLDOWN
        ep = _parse_epoch_or_none(observed_at_utc)
        if ep is not None:
            self._tripped_at_epoch[experiment_id] = ep
        return BREAKER_COOLDOWN

    def attempt_reset(self, experiment_id: str, now_utc: str) -> tuple[bool, str]:
        """Reset experiment from COOLDOWN to ARMED once cooldown_seconds has elapsed."""
        current = self.get_state(experiment_id)
        if current == BREAKER_ARMED:
            return True, BREAKER_ARMED
        if current != BREAKER_COOLDOWN:
            return False, current
        tripped_ep = self._tripped_at_epoch.get(experiment_id)
        now_ep = _parse_epoch_or_none(now_utc)
        if tripped_ep is None or now_ep is None:
            return False, current
        if now_ep - tripped_ep >= self._policy.cooldown_seconds:
            self._states[experiment_id] = BREAKER_ARMED
            self._tripped_at_epoch.pop(experiment_id, None)
            return True, BREAKER_ARMED
        return False, current

    # ------------------------------------------------------------------
    # Evidence helpers
    # ------------------------------------------------------------------
    def _is_stale_sample(self, obs: ExperimentHealthSample) -> bool:
        """A non-empty sample hash differing from the active hash is a legacy-revision sample."""
        return bool(obs.sample_config_hash) and obs.sample_config_hash != self._active_config_hash

    def _build_basis(
        self,
        obs: ExperimentHealthSample,
        decision: str,
        reason_code: str,
        rework_rate: float,
        rework_low: float,
        complaint_rate: float,
        complaint_low: float,
        *,
        stale_sample: bool = False,
        srm_skewed: bool = False,
        srm_evidence: ProportionTestEvidence | None = None,
        rework_comovement: ProportionTestEvidence | None = None,
        complaint_comovement: ProportionTestEvidence | None = None,
        mean_breach_metrics: tuple[str, ...] = (),
        wilson_breach_metrics: tuple[str, ...] = (),
        held_back_metrics: tuple[str, ...] = (),
        notes: str = "",
    ) -> DispositionBasis:
        control: ControlGroupSample | None = obs.control
        return DispositionBasis(
            decision=decision,
            reason_code=reason_code,
            treatment_sample_count=obs.sample_count,
            treatment_rework_rate=round(rework_rate, 6),
            treatment_rework_wilson_low=round(rework_low, 6),
            treatment_complaint_rate=round(complaint_rate, 6),
            treatment_complaint_wilson_low=round(complaint_low, 6),
            rework_threshold=self._policy.max_rework_rate_7d,
            complaint_threshold=self._policy.max_complaint_rate_7d,
            active_config_hash=self._active_config_hash,
            sample_config_hash=obs.sample_config_hash,
            stale_sample=stale_sample,
            srm_skewed=srm_skewed,
            srm_evidence=srm_evidence,
            control_sample_count=control.sample_count if control else 0,
            control_rework_rate=(
                round(control.rework_count_7d / control.sample_count, 6)
                if control and control.sample_count > 0
                else 0.0
            ),
            control_complaint_rate=(
                round(control.complaint_count_7d / control.sample_count, 6)
                if control and control.sample_count > 0
                else 0.0
            ),
            rework_comovement=rework_comovement,
            complaint_comovement=complaint_comovement,
            mean_breach_metrics=tuple(mean_breach_metrics),
            wilson_breach_metrics=tuple(wilson_breach_metrics),
            held_back_metrics=tuple(held_back_metrics),
            notes=notes,
        )

    def _reject_stale(
        self,
        obs: ExperimentHealthSample,
        prev_state: str,
        rework_rate: float,
        rework_low: float,
        complaint_rate: float,
        complaint_low: float,
    ) -> BreakerEvaluation:
        basis = self._build_basis(
            obs,
            decision="REJECT_STALE_SAMPLE",
            reason_code=REASON_STALE_SAMPLE_REJECTED,
            rework_rate=rework_rate,
            rework_low=rework_low,
            complaint_rate=complaint_rate,
            complaint_low=complaint_low,
            stale_sample=True,
            notes=(
                "sample_config_hash does not match active config_hash; legacy revision "
                "sample must not trigger a rollback of the live revision"
            ),
        )
        return BreakerEvaluation(
            experiment_id=obs.experiment_id,
            variant_id=obs.variant_id,
            previous_state=prev_state,
            current_state=prev_state,
            sample_count=obs.sample_count,
            rework_rate_7d=round(rework_rate, 6),
            rework_wilson_low=round(rework_low, 6),
            complaint_rate_7d=round(complaint_rate, 6),
            complaint_wilson_low=round(complaint_low, 6),
            tripped=False,
            reason_code=REASON_STALE_SAMPLE_REJECTED,
            config_hash=self._active_config_hash,
            rollback_directive=None,
            accepted=False,
            bypass_routing=prev_state in {BREAKER_TRIPPED, BREAKER_COOLDOWN},
            disposition_basis=basis,
        )

    def evaluate(
        self,
        sample: ExperimentHealthSample | dict,
        policy_override: BreakerPolicy | None = None,
    ) -> BreakerEvaluation:
        obs = (
            sample
            if isinstance(sample, ExperimentHealthSample)
            else ExperimentHealthSample.from_mapping(sample)
        )
        pol = policy_override or self._policy
        prev_state = self.get_state(obs.experiment_id)

        if obs.sample_count < 0 or obs.rework_count_7d < 0 or obs.complaint_count_7d < 0:
            raise ValueError("Counts in ExperimentHealthSample cannot be negative")
        if obs.control is not None and (
            obs.control.sample_count < 0
            or obs.control.rework_count_7d < 0
            or obs.control.complaint_count_7d < 0
        ):
            raise ValueError("Control group counts cannot be negative")

        rework_rate = (
            obs.rework_count_7d / obs.sample_count if obs.sample_count > 0 else 0.0
        )
        complaint_rate = (
            obs.complaint_count_7d / obs.sample_count if obs.sample_count > 0 else 0.0
        )
        rework_low = wilson_lower_bound(obs.rework_count_7d, obs.sample_count)
        complaint_low = wilson_lower_bound(obs.complaint_count_7d, obs.sample_count)

        # Gate 0: stale legacy-revision samples never touch the live revision.
        if self._is_stale_sample(obs):
            return self._reject_stale(
                obs, prev_state, rework_rate, rework_low, complaint_rate, complaint_low
            )

        if obs.sample_count == 0:
            basis = self._build_basis(
                obs,
                decision="HOLD_NOOP",
                reason_code=REASON_ZERO_SAMPLE,
                rework_rate=rework_rate,
                rework_low=rework_low,
                complaint_rate=complaint_rate,
                complaint_low=complaint_low,
                notes="no observations within the 7-day window",
            )
            return BreakerEvaluation(
                experiment_id=obs.experiment_id,
                variant_id=obs.variant_id,
                previous_state=prev_state,
                current_state=prev_state,
                sample_count=0,
                rework_rate_7d=0.0,
                rework_wilson_low=0.0,
                complaint_rate_7d=0.0,
                complaint_wilson_low=0.0,
                tripped=prev_state == BREAKER_TRIPPED,
                reason_code=REASON_ZERO_SAMPLE,
                config_hash=self._active_config_hash,
                rollback_directive=None,
                bypass_routing=prev_state in {BREAKER_TRIPPED, BREAKER_COOLDOWN},
                disposition_basis=basis,
            )

        # Gate 1: SRM proportion test.  Severe, test-confirmed traffic skew invalidates
        # rate comparisons and isolates the experiment; subsequent tickets bypass it.
        srm_evidence = srm_proportion_test(obs.traffic_buckets, pol.srm_alpha)
        srm_confirmed = obs.srm_skewed or bool(
            srm_evidence is not None and srm_evidence.significant
        )
        if srm_confirmed:
            self._states[obs.experiment_id] = BREAKER_TRIPPED
            ep = _parse_epoch_or_none(obs.observed_at_utc)
            if ep is not None:
                self._tripped_at_epoch[obs.experiment_id] = ep
            directive = RollbackDirective(
                experiment_id=obs.experiment_id,
                target_strategy="BASELINE_FALLBACK",
                reason_code=REASON_SRM_TRIP,
                trigger_metric="srm_skew_guard",
                observed_value=round(srm_evidence.statistic, 6) if srm_evidence else 1.0,
                threshold=pol.srm_alpha,
                config_hash=self._active_config_hash,
            )
            basis = self._build_basis(
                obs,
                decision="ISOLATE_SRM_SKEW",
                reason_code=REASON_SRM_TRIP,
                rework_rate=rework_rate,
                rework_low=rework_low,
                complaint_rate=complaint_rate,
                complaint_low=complaint_low,
                srm_skewed=True,
                srm_evidence=srm_evidence,
                notes=(
                    "traffic split failed the SRM proportion test; rate comparison is "
                    "untrustworthy, routing bypasses the experiment"
                ),
            )
            return BreakerEvaluation(
                experiment_id=obs.experiment_id,
                variant_id=obs.variant_id,
                previous_state=prev_state,
                current_state=BREAKER_TRIPPED,
                sample_count=obs.sample_count,
                rework_rate_7d=round(rework_rate, 6),
                rework_wilson_low=round(rework_low, 6),
                complaint_rate_7d=round(complaint_rate, 6),
                complaint_wilson_low=round(complaint_low, 6),
                tripped=True,
                reason_code=REASON_SRM_TRIP,
                config_hash=self._active_config_hash,
                rollback_directive=directive,
                accepted=True,
                bypass_routing=True,
                disposition_basis=basis,
            )

        # Already isolated experiments stay isolated until explicit cooldown/reset.
        if prev_state in {BREAKER_TRIPPED, BREAKER_COOLDOWN}:
            basis = self._build_basis(
                obs,
                decision="HOLD_ALREADY_ISOLATED",
                reason_code=REASON_ALREADY_ISOLATED,
                rework_rate=rework_rate,
                rework_low=rework_low,
                complaint_rate=complaint_rate,
                complaint_low=complaint_low,
                notes="experiment remains isolated pending cooldown/reset",
            )
            return BreakerEvaluation(
                experiment_id=obs.experiment_id,
                variant_id=obs.variant_id,
                previous_state=prev_state,
                current_state=prev_state,
                sample_count=obs.sample_count,
                rework_rate_7d=round(rework_rate, 6),
                rework_wilson_low=round(rework_low, 6),
                complaint_rate_7d=round(complaint_rate, 6),
                complaint_wilson_low=round(complaint_low, 6),
                tripped=(prev_state == BREAKER_TRIPPED),
                reason_code=REASON_ALREADY_ISOLATED,
                config_hash=self._active_config_hash,
                rollback_directive=None,
                bypass_routing=True,
                disposition_basis=basis,
            )

        if obs.sample_count < pol.min_samples_to_trip:
            basis = self._build_basis(
                obs,
                decision="HOLD_INSUFFICIENT_SAMPLES",
                reason_code=REASON_INSUFFICIENT_SAMPLES,
                rework_rate=rework_rate,
                rework_low=rework_low,
                complaint_rate=complaint_rate,
                complaint_low=complaint_low,
                notes=(
                    f"sample_count={obs.sample_count} below min_samples_to_trip="
                    f"{pol.min_samples_to_trip}; not enough evidence to isolate"
                ),
            )
            return BreakerEvaluation(
                experiment_id=obs.experiment_id,
                variant_id=obs.variant_id,
                previous_state=prev_state,
                current_state=prev_state,
                sample_count=obs.sample_count,
                rework_rate_7d=round(rework_rate, 6),
                rework_wilson_low=round(rework_low, 6),
                complaint_rate_7d=round(complaint_rate, 6),
                complaint_wilson_low=round(complaint_low, 6),
                tripped=False,
                reason_code=REASON_INSUFFICIENT_SAMPLES,
                config_hash=self._active_config_hash,
                rollback_directive=None,
                disposition_basis=basis,
            )

        # Gate 2: rate evidence.  Mean breach = weak signal (observe); Wilson lower
        # bound breach = strong signal (isolate).
        rework_mean_breach = rework_rate > pol.max_rework_rate_7d
        complaint_mean_breach = complaint_rate > pol.max_complaint_rate_7d
        rework_wilson_breach = rework_low > pol.max_rework_rate_7d
        complaint_wilson_breach = complaint_low > pol.max_complaint_rate_7d

        mean_breach_metrics = tuple(
            name
            for name, hit in (
                ("rework_rate_7d", rework_mean_breach),
                ("complaint_rate_7d", complaint_mean_breach),
            )
            if hit
        )
        wilson_breach_metrics = tuple(
            name
            for name, hit in (
                ("rework_rate_7d", rework_wilson_breach),
                ("complaint_rate_7d", complaint_wilson_breach),
            )
            if hit
        )

        # Gate 3: contemporaneous control comparison.  When the control arm rises in
        # lock-step and a two-proportion test cannot separate the arms, the shock is
        # systemic and a treatment-only mean breach must not roll the experiment back.
        rework_comovement: ProportionTestEvidence | None = None
        complaint_comovement: ProportionTestEvidence | None = None
        control_rework_elevated = False
        control_complaint_elevated = False
        if obs.control is not None and obs.control.sample_count > 0:
            control_rework_rate = obs.control.rework_count_7d / obs.control.sample_count
            control_complaint_rate = (
                obs.control.complaint_count_7d / obs.control.sample_count
            )
            control_rework_elevated = control_rework_rate >= (
                pol.max_rework_rate_7d * pol.warning_ratio
            )
            control_complaint_elevated = control_complaint_rate >= (
                pol.max_complaint_rate_7d * pol.warning_ratio
            )
            rework_comovement = two_proportion_z_test(
                obs.rework_count_7d,
                obs.sample_count,
                obs.control.rework_count_7d,
                obs.control.sample_count,
                pol.difference_alpha,
                "rework_rate_7d",
            )
            complaint_comovement = two_proportion_z_test(
                obs.complaint_count_7d,
                obs.sample_count,
                obs.control.complaint_count_7d,
                obs.control.sample_count,
                pol.difference_alpha,
                "complaint_rate_7d",
            )

        def _arm_is_separated(evidence: ProportionTestEvidence | None) -> bool:
            return evidence is not None and evidence.significant

        # A metric is held back (not eligible to isolate) when the control rose too and
        # the treatment arm cannot be statistically separated from control.
        rework_held_back = (
            rework_mean_breach
            and control_rework_elevated
            and not _arm_is_separated(rework_comovement)
        )
        complaint_held_back = (
            complaint_mean_breach
            and control_complaint_elevated
            and not _arm_is_separated(complaint_comovement)
        )
        held_back_metrics = tuple(
            name
            for name, hold in (
                ("rework_rate_7d", rework_held_back),
                ("complaint_rate_7d", complaint_held_back),
            )
            if hold
        )

        # Strong, attributable evidence isolates.  Wilson breaches on held-back metrics
        # are also suppressed while the arms remain statistically inseparable.
        rework_can_trip = (rework_wilson_breach or rework_mean_breach) and not rework_held_back
        complaint_can_trip = (
            complaint_wilson_breach or complaint_mean_breach
        ) and not complaint_held_back
        # Require Wilson-level strength unless the arm is provably separated from an
        # elevated control (then even the mean breach is attributable to the treatment).
        rework_strong = rework_wilson_breach or (
            rework_mean_breach and _arm_is_separated(rework_comovement)
        )
        complaint_strong = complaint_wilson_breach or (
            complaint_mean_breach and _arm_is_separated(complaint_comovement)
        )

        if (rework_can_trip and rework_strong) or (complaint_can_trip and complaint_strong):
            if rework_can_trip and rework_strong:
                metric, observed, thresh, reason = (
                    "rework_rate_7d",
                    rework_rate,
                    pol.max_rework_rate_7d,
                    REASON_REWORK_BREACH,
                )
            else:
                metric, observed, thresh, reason = (
                    "complaint_rate_7d",
                    complaint_rate,
                    pol.max_complaint_rate_7d,
                    REASON_COMPLAINT_BREACH,
                )
            self._states[obs.experiment_id] = BREAKER_TRIPPED
            ep = _parse_epoch_or_none(obs.observed_at_utc)
            if ep is not None:
                self._tripped_at_epoch[obs.experiment_id] = ep
            directive = RollbackDirective(
                experiment_id=obs.experiment_id,
                target_strategy="BASELINE_FALLBACK",
                reason_code=reason,
                trigger_metric=metric,
                observed_value=round(observed, 6),
                threshold=thresh,
                config_hash=self._active_config_hash,
            )
            basis = self._build_basis(
                obs,
                decision="ISOLATE_RATE_BREACH",
                reason_code=reason,
                rework_rate=rework_rate,
                rework_low=rework_low,
                complaint_rate=complaint_rate,
                complaint_low=complaint_low,
                srm_evidence=srm_evidence,
                rework_comovement=rework_comovement,
                complaint_comovement=complaint_comovement,
                mean_breach_metrics=mean_breach_metrics,
                wilson_breach_metrics=wilson_breach_metrics,
                held_back_metrics=held_back_metrics,
                notes="strong attributable evidence: Wilson lower bound or separated arm crosses threshold",
            )
            return BreakerEvaluation(
                experiment_id=obs.experiment_id,
                variant_id=obs.variant_id,
                previous_state=prev_state,
                current_state=BREAKER_TRIPPED,
                sample_count=obs.sample_count,
                rework_rate_7d=round(rework_rate, 6),
                rework_wilson_low=round(rework_low, 6),
                complaint_rate_7d=round(complaint_rate, 6),
                complaint_wilson_low=round(complaint_low, 6),
                tripped=True,
                reason_code=reason,
                config_hash=self._active_config_hash,
                rollback_directive=directive,
                accepted=True,
                bypass_routing=True,
                disposition_basis=basis,
            )

        # Weak / shared evidence: observe (WARNING), never isolate.
        warn_rework = pol.max_rework_rate_7d * pol.warning_ratio
        warn_complaint = pol.max_complaint_rate_7d * pol.warning_ratio
        any_mean_breach = bool(mean_breach_metrics)
        in_warning_band = rework_rate >= warn_rework or complaint_rate >= warn_complaint

        if any_mean_breach or in_warning_band:
            self._states[obs.experiment_id] = BREAKER_WARNING
            if held_back_metrics:
                reason_code = REASON_CONTROL_COMOVEMENT_HOLD
                notes = (
                    "control group rose in lock-step and arms are not statistically "
                    "separable; treatment mean breach alone must not roll back"
                )
            else:
                reason_code = REASON_WEAK_EVIDENCE_HOLD if any_mean_breach else REASON_WARNING
                notes = (
                    "mean crossed threshold but Wilson lower bound did not; keep "
                    "observing to avoid false isolation"
                    if any_mean_breach
                    else "rate inside warning band below the hard threshold"
                )
            basis = self._build_basis(
                obs,
                decision="OBSERVE_WARNING",
                reason_code=reason_code,
                rework_rate=rework_rate,
                rework_low=rework_low,
                complaint_rate=complaint_rate,
                complaint_low=complaint_low,
                srm_evidence=srm_evidence,
                rework_comovement=rework_comovement,
                complaint_comovement=complaint_comovement,
                mean_breach_metrics=mean_breach_metrics,
                wilson_breach_metrics=wilson_breach_metrics,
                held_back_metrics=held_back_metrics,
                notes=notes,
            )
            return BreakerEvaluation(
                experiment_id=obs.experiment_id,
                variant_id=obs.variant_id,
                previous_state=prev_state,
                current_state=BREAKER_WARNING,
                sample_count=obs.sample_count,
                rework_rate_7d=round(rework_rate, 6),
                rework_wilson_low=round(rework_low, 6),
                complaint_rate_7d=round(complaint_rate, 6),
                complaint_wilson_low=round(complaint_low, 6),
                tripped=False,
                reason_code=reason_code,
                config_hash=self._active_config_hash,
                rollback_directive=None,
                accepted=True,
                bypass_routing=False,
                disposition_basis=basis,
            )

        self._states[obs.experiment_id] = BREAKER_ARMED
        basis = self._build_basis(
            obs,
            decision="HOLD_HEALTHY",
            reason_code=REASON_HEALTHY,
            rework_rate=rework_rate,
            rework_low=rework_low,
            complaint_rate=complaint_rate,
            complaint_low=complaint_low,
            srm_evidence=srm_evidence,
            rework_comovement=rework_comovement,
            complaint_comovement=complaint_comovement,
            notes="all metrics within guardrails",
        )
        return BreakerEvaluation(
            experiment_id=obs.experiment_id,
            variant_id=obs.variant_id,
            previous_state=prev_state,
            current_state=BREAKER_ARMED,
            sample_count=obs.sample_count,
            rework_rate_7d=round(rework_rate, 6),
            rework_wilson_low=round(rework_low, 6),
            complaint_rate_7d=round(complaint_rate, 6),
            complaint_wilson_low=round(complaint_low, 6),
            tripped=False,
            reason_code=REASON_HEALTHY,
            config_hash=self._active_config_hash,
            rollback_directive=None,
            accepted=True,
            bypass_routing=False,
            disposition_basis=basis,
        )
