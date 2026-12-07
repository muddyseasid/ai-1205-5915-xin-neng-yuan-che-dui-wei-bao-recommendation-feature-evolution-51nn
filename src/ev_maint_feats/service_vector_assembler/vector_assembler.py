"""Pure deterministic 12-dim vector math and batch=1 vs batch=N parity verification."""

from __future__ import annotations

import hashlib
import json
import math

from ev_maint_feats.service_vector_assembler.contracts import (
    FEATURE_NAMES,
    AssembledFeatureVector,
    FallbackFeatureInput,
    VehicleFeatureInput,
)

URGENCY_WEIGHTS: tuple[float, ...] = (
    -2.40,  # soh_pct_norm (lower SOH => higher urgency)
    -0.85,  # soh_bin_norm
    1.15,   # dcir_mohm_norm
    0.70,   # fast_charge_ratio
    0.95,   # cell_temp_delta_norm
    0.45,   # daily_mileage_norm
    -0.55,  # soh_zscore (negative z-score => worse than fleet)
    0.65,   # dcir_zscore
    -1.25,  # coldstart_soh_delta
    0.80,   # coldstart_dcir_delta
    1.35,   # prior_workorder_severity
    1.10,   # coldstart_workorder_rate
)
URGENCY_BIAS = 0.35


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _vector_digest(values: tuple[float, ...], config_hash: str) -> str:
    payload = {"config_hash": config_hash, "values": [round(v, 8) for v in values]}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _score_urgency(values: tuple[float, ...]) -> tuple[float, str]:
    """Shared deterministic urgency scoring used by active, cold-start, and silent vectors."""
    # Order-independent exact floating-point summation via math.fsum
    weighted_terms = [w * x for w, x in zip(URGENCY_WEIGHTS, values)]
    logit = math.fsum([URGENCY_BIAS, *weighted_terms])
    urgency = round(_sigmoid(logit), 8)
    if urgency >= 0.65:
        tier = "critical"
    elif urgency >= 0.42:
        tier = "elevated"
    else:
        tier = "routine"
    return urgency, tier


def build_single_vector(item: VehicleFeatureInput) -> AssembledFeatureVector:
    """Deterministically build a 12-dim vector for one vehicle independent of batch size."""
    rec = item.adapted_record
    zp = item.zscore_profile
    cs = item.coldstart_estimate
    snap = item.fleet_snapshot
    binding = item.view_binding

    num_bins = max(1, len(binding.soh_bin_edges) - 2)
    soh_pct_norm = round(rec.soh_pct_canonical / 100.0, 8)
    soh_bin_norm = round(rec.soh_bin_idx / num_bins, 8)
    dcir_mohm_norm = round(rec.dcir_mohm_canonical / 100.0, 8)
    fast_charge_ratio = round(rec.fast_charge_ratio_canonical, 8)
    cell_temp_delta_norm = round(min(2.5, rec.cell_temp_delta_c / 20.0), 8)
    daily_mileage_norm = round(min(2.5, rec.daily_mileage_km / 300.0), 8)
    soh_zscore = round(zp.soh_zscore, 8)
    dcir_zscore = round(zp.dcir_zscore, 8)
    coldstart_soh_delta = round((rec.soh_pct_canonical - cs.blended_soh_pct) / 100.0, 8)
    coldstart_dcir_delta = round((rec.dcir_mohm_canonical - cs.blended_dcir_mohm) / 50.0, 8)
    prior_wo_sev = round(min(1.0, zp.prior_workorder_severity_sum), 8)
    coldstart_wo_rate = round(min(1.0, cs.blended_workorder_rate), 8)

    values = (
        soh_pct_norm,
        soh_bin_norm,
        dcir_mohm_norm,
        fast_charge_ratio,
        cell_temp_delta_norm,
        daily_mileage_norm,
        soh_zscore,
        dcir_zscore,
        coldstart_soh_delta,
        coldstart_dcir_delta,
        prior_wo_sev,
        coldstart_wo_rate,
    )
    urgency, tier = _score_urgency(values)

    return AssembledFeatureVector(
        fleet_id=snap.fleet_id,
        canonical_vehicle_id=zp.canonical_vehicle_id,
        view_version=binding.version_tag,
        config_hash=binding.config_hash,
        cutoff_ts=snap.cutoff_ts,
        feature_names=FEATURE_NAMES,
        values=values,
        urgency_score=urgency,
        priority_tier=tier,
        coldstart_fallback_used=cs.coldstart_fallback_used,
        coldstart_tier=cs.selected_tier,
        vector_digest=_vector_digest(values, binding.config_hash),
        evidence_status="telemetry_active",
        scheduling_recommendation="feature_driven_scheduling",
        treat_as_new_vehicle=False,
    )


def build_fallback_vector(item: FallbackFeatureInput) -> AssembledFeatureVector:
    """Build a 12-dim vector for a vehicle without in-window telemetry.

    Two evidence states reach this path and are kept strictly distinct:

    * ``registered_never_reported`` -- a genuinely new vehicle.  It has no observed metrics, so
      every health coordinate is filled from the shared fleet cold-start baseline and the
      relative z-scores/deltas are clamped to neutral 0.0.  This is the cold-start *floor*.
    * ``reported_then_silent`` -- a vehicle with historical evidence that went silent.  Its last
      known metrics are reused from the fleet snapshot but it is never treated as new; an uplift
      term on the work-order rate coordinate reflects the reconnect-and-inspect priority.
    """
    evidence = item.evidence
    cs = item.coldstart_estimate
    snap = item.fleet_snapshot
    binding = item.view_binding

    num_bins = max(1, len(binding.soh_bin_edges) - 2)
    status = evidence.status
    is_new = status == "registered_never_reported"

    # Last-known profile (only present for a previously-reporting, now-silent vehicle).
    zp = next(
        (p for p in snap.vehicle_profiles if p.canonical_vehicle_id == evidence.canonical_vehicle_id),
        None,
    )

    if is_new or zp is None:
        # Cold-start floor: health coordinates come straight from the shared fleet prior.
        soh_pct = cs.blended_soh_pct
        dcir_mohm = cs.blended_dcir_mohm
        fc_ratio = cs.blended_fast_charge_ratio
        temp_delta = cs.blended_temp_delta_c
        daily_mile = cs.blended_daily_mileage_km
        soh_z = 0.0
        dcir_z = 0.0
        soh_delta = 0.0
        dcir_delta = 0.0
        prior_wo_sev = 0.0
    else:
        # Silent reconnect: reuse the vehicle's last observed telemetry (real evidence, not new).
        soh_pct = zp.soh_pct
        dcir_mohm = zp.dcir_mohm
        fc_ratio = zp.fast_charge_ratio
        temp_delta = zp.cell_temp_delta_c
        daily_mile = zp.daily_mileage_km
        soh_z = round(zp.soh_zscore, 8)
        dcir_z = round(zp.dcir_zscore, 8)
        soh_delta = round((zp.soh_pct - cs.blended_soh_pct) / 100.0, 8)
        dcir_delta = round((zp.dcir_mohm - cs.blended_dcir_mohm) / 50.0, 8)
        prior_wo_sev = round(min(1.0, zp.prior_workorder_severity_sum), 8)

    soh_pct_norm = round(soh_pct / 100.0, 8)
    # Bin the floor SOH through the active view edges so the coordinate stays on the same scale.
    bin_idx = 0
    for idx in range(len(binding.soh_bin_edges) - 1):
        lo, hi = binding.soh_bin_edges[idx], binding.soh_bin_edges[idx + 1]
        if lo <= soh_pct < hi:
            bin_idx = idx
            break
    soh_bin_norm = round(bin_idx / num_bins, 8)
    dcir_mohm_norm = round(dcir_mohm / 100.0, 8)
    fast_charge_ratio = round(fc_ratio, 8)
    cell_temp_delta_norm = round(min(2.5, temp_delta / 20.0), 8)
    daily_mileage_norm = round(min(2.5, daily_mile / 300.0), 8)

    # Silent vehicles get a reconnect uplift on the maintenance-rate coordinate; new vehicles do not.
    silent_uplift = 0.0 if is_new else min(0.25, 0.05 + 0.02 * evidence.silent_seconds / 86_400.0)
    coldstart_wo_rate = round(min(1.0, cs.blended_workorder_rate + silent_uplift), 8)

    values = (
        soh_pct_norm,
        soh_bin_norm,
        dcir_mohm_norm,
        fast_charge_ratio,
        cell_temp_delta_norm,
        daily_mileage_norm,
        soh_z,
        dcir_z,
        soh_delta,
        dcir_delta,
        prior_wo_sev,
        coldstart_wo_rate,
    )
    urgency, tier = _score_urgency(values)

    recommendation = (
        "coldstart_floor_inspection" if is_new else "priority_reconnect_and_inspect"
    )

    return AssembledFeatureVector(
        fleet_id=snap.fleet_id,
        canonical_vehicle_id=evidence.canonical_vehicle_id,
        view_version=binding.version_tag,
        config_hash=binding.config_hash,
        cutoff_ts=snap.cutoff_ts,
        feature_names=FEATURE_NAMES,
        values=values,
        urgency_score=urgency,
        priority_tier=tier,
        coldstart_fallback_used=is_new,
        coldstart_tier=cs.selected_tier,
        vector_digest=_vector_digest(values, binding.config_hash),
        evidence_status=status,
        scheduling_recommendation=recommendation,
        treat_as_new_vehicle=is_new,
    )


def max_vector_difference(lhs: AssembledFeatureVector, rhs: AssembledFeatureVector) -> float:
    """Compute Linf norm difference across vector coordinates and urgency score."""
    coord_diffs = [abs(a - b) for a, b in zip(lhs.values, rhs.values)]
    coord_diffs.append(abs(lhs.urgency_score - rhs.urgency_score))
    return max(coord_diffs) if coord_diffs else 0.0
