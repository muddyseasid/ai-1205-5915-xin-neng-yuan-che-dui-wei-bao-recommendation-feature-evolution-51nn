"""Public contracts for M5 maintenance recommendation feature vector assembly."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ev_maint_feats.ev_view_version_db.contracts import ViewVersionBinding
from ev_maint_feats.fleet_zscore_reducer.contracts import FleetStatsSnapshot, VehicleZScoreProfile
from ev_maint_feats.new_fleet_coldstart.contracts import ColdStartEstimate
from ev_maint_feats.soh_schema_adapter.contracts import AdaptedSohRecord

FEATURE_NAMES: tuple[str, ...] = (
    "soh_pct_norm",
    "soh_bin_norm",
    "dcir_mohm_norm",
    "fast_charge_ratio",
    "cell_temp_delta_norm",
    "daily_mileage_norm",
    "soh_zscore",
    "dcir_zscore",
    "coldstart_soh_delta",
    "coldstart_dcir_delta",
    "prior_workorder_severity",
    "coldstart_workorder_rate",
)


@dataclass(frozen=True)
class VehicleFeatureInput:
    """Joined per-vehicle input combining adapted SOH record and fleet z-score profile."""

    adapted_record: AdaptedSohRecord
    zscore_profile: VehicleZScoreProfile
    coldstart_estimate: ColdStartEstimate
    fleet_snapshot: FleetStatsSnapshot
    view_binding: ViewVersionBinding


@dataclass(frozen=True)
class FallbackFeatureInput:
    """Input for a vehicle without in-window telemetry (cold-start floor or silent reconnect).

    ``evidence`` carries the M8 classification; the fleet-level Welford baseline and cold-start
    estimate are shared with every other vehicle in the same cutoff pack so that single-vehicle
    and fleet-wide assembly use numerically identical fleet priors.
    """

    evidence: Any  # VehicleEvidence (M8 contract, kept as Any to avoid a hard import cycle at type level)
    coldstart_estimate: ColdStartEstimate
    fleet_snapshot: FleetStatsSnapshot
    view_binding: ViewVersionBinding


@dataclass(frozen=True)
class AssembledFeatureVector:
    """Fixed 12-dimensional recommendation feature vector and maintenance urgency score."""

    fleet_id: str
    canonical_vehicle_id: str
    view_version: str
    config_hash: str
    cutoff_ts: int
    feature_names: tuple[str, ...]
    values: tuple[float, ...]
    urgency_score: float
    priority_tier: str
    coldstart_fallback_used: bool
    coldstart_tier: str
    vector_digest: str
    # M8 evidence provenance and dispatcher-facing first-day scheduling advice.
    evidence_status: str = "telemetry_active"
    scheduling_recommendation: str = "feature_driven_scheduling"
    treat_as_new_vehicle: bool = False


@dataclass(frozen=True)
class AssembledFeaturePack:
    """Batch assembly output containing ordered vehicle feature vectors and parity diagnostics."""

    fleet_id: str
    view_version: str
    config_hash: str
    cutoff_ts: int
    vectors: tuple[AssembledFeatureVector, ...]
    batch_size: int
    max_single_batch_diff: float
    # Evidence-status counts and roster/telemetry mismatches carried through to the API/receipt.
    evidence_summary: dict = field(default_factory=dict)
    unregistered_vehicle_ids: tuple[str, ...] = ()
