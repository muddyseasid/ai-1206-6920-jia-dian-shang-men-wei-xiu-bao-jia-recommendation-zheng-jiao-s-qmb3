"""Data contracts for 7-day rework and complaint circuit breaker state transitions.

The breaker decides between *observing* (WARNING, experiment keeps serving traffic)
and *isolating* (TRIPPED, subsequent tickets bypass the experiment).  Every decision
carries an explicit :class:`DispositionBasis` so the hash-chained breaker voucher can
record the statistical evidence the disposition rests on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

BREAKER_ARMED = "ARMED"
BREAKER_WARNING = "WARNING"
BREAKER_TRIPPED = "TRIPPED"
BREAKER_COOLDOWN = "COOLDOWN"

# Reason code vocabulary (see docs/SPEC.md section 3).
REASON_ZERO_SAMPLE = "ZERO_SAMPLE_NOOP"
REASON_ALREADY_ISOLATED = "ALREADY_ISOLATED"
REASON_INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES_HOLD"
REASON_REWORK_BREACH = "REWORK_RATE_7D_BREACH"
REASON_COMPLAINT_BREACH = "COMPLAINT_RATE_7D_BREACH"
REASON_SRM_TRIP = "SRM_TRAFFIC_CONTAMINATION_TRIP"
REASON_WARNING = "ELEVATED_RATE_WARNING"
REASON_HEALTHY = "HEALTHY_WITHIN_GUARDRAIL"
# New disposition codes introduced by the evidence-aware breaker redesign.
REASON_STALE_SAMPLE_REJECTED = "STALE_REVISION_SAMPLE_REJECTED"
REASON_CONTROL_COMOVEMENT_HOLD = "CONTROL_COMOVEMENT_WARNING_HOLD"
REASON_WEAK_EVIDENCE_HOLD = "WEAK_EVIDENCE_WARNING_HOLD"


@dataclass(frozen=True)
class BreakerPolicy:
    """Guardrail thresholds governing 7-day rework and complaint circuit breaking."""

    max_rework_rate_7d: float = 0.08
    max_complaint_rate_7d: float = 0.035
    warning_ratio: float = 0.75
    min_samples_to_trip: int = 30
    cooldown_seconds: int = 3600
    # Significance level for the SRM proportion (chi-squared) test and the
    # treatment-vs-control two-proportion difference test.
    srm_alpha: float = 0.001
    difference_alpha: float = 0.01

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> BreakerPolicy:
        return cls(
            max_rework_rate_7d=float(raw.get("max_rework_rate_7d", 0.08)),
            max_complaint_rate_7d=float(raw.get("max_complaint_rate_7d", 0.035)),
            warning_ratio=float(raw.get("warning_ratio", 0.75)),
            min_samples_to_trip=int(raw.get("min_samples_to_trip", 30)),
            cooldown_seconds=int(raw.get("cooldown_seconds", 3600)),
            srm_alpha=float(raw.get("srm_alpha", 0.001)),
            difference_alpha=float(raw.get("difference_alpha", 0.01)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ControlGroupSample:
    """Contemporaneous control-arm counts used to detect shared (systemic) rework rises."""

    sample_count: int
    rework_count_7d: int
    complaint_count_7d: int
    variant_id: str = "control"

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> ControlGroupSample:
        return cls(
            sample_count=int(raw["sample_count"]),
            rework_count_7d=int(raw["rework_count_7d"]),
            complaint_count_7d=int(raw["complaint_count_7d"]),
            variant_id=str(raw.get("variant_id", "control")),
        )


@dataclass(frozen=True)
class TrafficSplitBucket:
    """Observed/expected traffic allocation for one variant, feeding the SRM proportion test."""

    variant_id: str
    observed_count: int
    expected_ratio: float

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> TrafficSplitBucket:
        return cls(
            variant_id=str(raw["variant_id"]),
            observed_count=int(raw["observed_count"]),
            expected_ratio=float(raw["expected_ratio"]),
        )


@dataclass(frozen=True)
class ExperimentHealthSample:
    """Observed 7-day rework and complaint counts for a single experiment variant."""

    experiment_id: str
    variant_id: str
    window_days: int
    sample_count: int
    rework_count_7d: int
    complaint_count_7d: int
    srm_skewed: bool = False
    observed_at_utc: str = ""
    # config_hash of the live revision the sample was measured against.  A sample
    # carrying a non-empty hash that differs from the breaker's active hash is a
    # late/legacy revision sample and must never trigger a rollback of the new revision.
    sample_config_hash: str = ""
    control: ControlGroupSample | None = None
    traffic_buckets: tuple[TrafficSplitBucket, ...] = ()

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> ExperimentHealthSample:
        control_raw = raw.get("control")
        traffic_raw = raw.get("traffic_buckets") or ()
        return cls(
            experiment_id=str(raw["experiment_id"]),
            variant_id=str(raw.get("variant_id", "unknown")),
            window_days=int(raw.get("window_days", 7)),
            sample_count=int(raw["sample_count"]),
            rework_count_7d=int(raw["rework_count_7d"]),
            complaint_count_7d=int(raw["complaint_count_7d"]),
            srm_skewed=bool(raw.get("srm_skewed", False)),
            observed_at_utc=str(raw.get("observed_at_utc", "")),
            sample_config_hash=str(raw.get("sample_config_hash", "")),
            control=(
                ControlGroupSample.from_mapping(control_raw)
                if isinstance(control_raw, dict)
                else None
            ),
            traffic_buckets=tuple(
                TrafficSplitBucket.from_mapping(item) for item in traffic_raw
            ),
        )


@dataclass(frozen=True)
class ProportionTestEvidence:
    """Result of a proportion-based significance test (SRM chi2 or two-proportion z)."""

    test_name: str
    statistic: float
    p_value: float
    alpha: float
    significant: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DispositionBasis:
    """Full evidence package explaining why the breaker observed, isolated, or rejected.

    The voucher persists this structure verbatim (canonical JSON) so auditors can
    reconstruct every guardrail decision without re-running the pipeline.
    """

    decision: str
    reason_code: str
    treatment_sample_count: int
    treatment_rework_rate: float
    treatment_rework_wilson_low: float
    treatment_complaint_rate: float
    treatment_complaint_wilson_low: float
    rework_threshold: float
    complaint_threshold: float
    active_config_hash: str
    sample_config_hash: str = ""
    stale_sample: bool = False
    srm_skewed: bool = False
    srm_evidence: ProportionTestEvidence | None = None
    control_sample_count: int = 0
    control_rework_rate: float = 0.0
    control_complaint_rate: float = 0.0
    rework_comovement: ProportionTestEvidence | None = None
    complaint_comovement: ProportionTestEvidence | None = None
    mean_breach_metrics: tuple[str, ...] = field(default_factory=tuple)
    wilson_breach_metrics: tuple[str, ...] = field(default_factory=tuple)
    held_back_metrics: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.srm_evidence is not None:
            payload["srm_evidence"] = self.srm_evidence.to_dict()
        if self.rework_comovement is not None:
            payload["rework_comovement"] = self.rework_comovement.to_dict()
        if self.complaint_comovement is not None:
            payload["complaint_comovement"] = self.complaint_comovement.to_dict()
        return payload


@dataclass(frozen=True)
class RollbackDirective:
    """Actionable rollback command emitted when a breaker trips."""

    experiment_id: str
    target_strategy: str
    reason_code: str
    trigger_metric: str
    observed_value: float
    threshold: float
    config_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BreakerEvaluation:
    """Result of evaluating a health sample against the circuit breaker state machine."""

    experiment_id: str
    variant_id: str
    previous_state: str
    current_state: str
    sample_count: int
    rework_rate_7d: float
    rework_wilson_low: float
    complaint_rate_7d: float
    complaint_wilson_low: float
    tripped: bool
    reason_code: str
    config_hash: str
    rollback_directive: RollbackDirective | None = None
    # False when the sample was refused before any state transition (e.g. stale revision).
    accepted: bool = True
    # True when subsequent tickets must bypass this experiment (hard trip or SRM isolation).
    bypass_routing: bool = False
    disposition_basis: DispositionBasis | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "variant_id": self.variant_id,
            "previous_state": self.previous_state,
            "current_state": self.current_state,
            "sample_count": self.sample_count,
            "rework_rate_7d": self.rework_rate_7d,
            "rework_wilson_low": self.rework_wilson_low,
            "complaint_rate_7d": self.complaint_rate_7d,
            "complaint_wilson_low": self.complaint_wilson_low,
            "tripped": self.tripped,
            "reason_code": self.reason_code,
            "config_hash": self.config_hash,
            "rollback_directive": (
                self.rollback_directive.to_dict() if self.rollback_directive else None
            ),
            "accepted": self.accepted,
            "bypass_routing": self.bypass_routing,
            "disposition_basis": (
                self.disposition_basis.to_dict() if self.disposition_basis else None
            ),
        }
