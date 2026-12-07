"""Pure, deterministic evidence classification logic (no I/O, no upper-module imports).

Classification rule at a fixed ``cutoff_ts``:

* ``telemetry_active``            -- registered vehicle with >=1 valid event inside the
                                     active lookback window.
* ``reported_then_silent``        -- vehicle with historical evidence at or before cutoff but
                                     no event inside the lookback window.  It is *not* new and
                                     must never receive the cold-start floor.
* ``registered_never_reported``   -- on the registration roster with zero historical events at
                                     or before cutoff; the only status eligible for the
                                     cold-start floor recommendation.
* ``unregistered_telemetry``      -- telemetry exists for an id absent from the roster; it is
                                     quarantined from first-day scheduling and reported back.

Order of telemetry and roster inputs never changes the result: every aggregate is keyed by
canonical vehicle id and emitted in sorted order.
"""

from __future__ import annotations

from typing import Iterable, Mapping

from ev_maint_feats.soh_schema_adapter.contracts import AdaptedSohRecord
from ev_maint_feats.vehicle_evidence_ledger.contracts import (
    EVIDENCE_STATUSES,
    RegisteredVehicle,
    STATUS_REGISTERED_NEVER_REPORTED,
    STATUS_REPORTED_THEN_SILENT,
    STATUS_TELEMETRY_ACTIVE,
    STATUS_UNREGISTERED_TELEMETRY,
    VehicleEvidence,
    FleetEvidenceLedger,
)


def _resolve_registered_id(raw_id: str, alias_map: Mapping[str, str]) -> str:
    token = raw_id.strip()
    if not token:
        return ""
    upper = token.upper()
    # Explicit alias resolution first (covers plate/pack/obd equivalence clusters).
    for key in (f"vin:{upper}", upper, token):
        if key in alias_map:
            return alias_map[key]
    # Fallback only when the telemetry side actually emitted a "vin:<UPPER>" canonical id.
    # We never invent a prefix that the data does not contain (that would hide an unregistered car).
    if f"vin:{upper}" in alias_map:
        return f"vin:{upper}"
    return token


def build_fleet_evidence(
    fleet_id: str,
    adapted_records: Iterable[AdaptedSohRecord],
    registered_vehicles: Iterable[RegisteredVehicle],
    cutoff_ts: int,
    window_start_ts: int,
    alias_map: Mapping[str, str] | None = None,
) -> FleetEvidenceLedger:
    """Classify every known/observed vehicle of ``fleet_id`` strictly at/before ``cutoff_ts``."""
    alias_map = alias_map or {}

    # --- Telemetry evidence (only valid adapted records, only at or before cutoff) ---
    hist_count: dict[str, int] = {}
    window_count: dict[str, int] = {}
    last_seen: dict[str, int] = {}
    sources: dict[str, set[str]] = {}

    for rec in adapted_records:
        if rec.fleet_id != fleet_id or rec.event_ts > cutoff_ts:
            continue
        vid = rec.canonical_vehicle_id
        hist_count[vid] = hist_count.get(vid, 0) + 1
        if rec.event_ts >= window_start_ts:
            window_count[vid] = window_count.get(vid, 0) + 1
        prev_ts = last_seen.get(vid)
        if prev_ts is None or rec.event_ts > prev_ts:
            last_seen[vid] = rec.event_ts
        sources.setdefault(vid, set()).add(f"telemetry:{rec.seq_id}")

    # --- Registration roster evidence ---
    roster: dict[str, RegisteredVehicle] = {}
    for rv in registered_vehicles:
        if rv.fleet_id != fleet_id or not rv.canonical_vehicle_id:
            continue
        canonical = _resolve_registered_id(rv.canonical_vehicle_id, alias_map)
        if not canonical:
            continue
        # Deterministic: keep the earliest registration if duplicate ids slip through.
        existing = roster.get(canonical)
        if existing is None or rv.registered_ts < existing.registered_ts:
            roster[canonical] = rv
        sources.setdefault(canonical, set()).add("registration_roster")

    all_ids = sorted(set(roster) | set(hist_count))
    vehicles: list[VehicleEvidence] = []
    unregistered: list[str] = []
    # Roster enforcement only applies when a roster is actually supplied. With no registration
    # book of record, telemetry-bearing vehicles cannot be deemed "unregistered"; they fall back
    # to active/silent classification (legacy telemetry-only workflow) and nothing is quarantined.
    roster_enforced = bool(roster)

    for vid in all_ids:
        is_registered = vid in roster
        n_hist = hist_count.get(vid, 0)
        n_window = window_count.get(vid, 0)
        seen_ts = last_seen.get(vid, 0)
        reg_ts = roster[vid].registered_ts if is_registered else 0

        if n_hist > 0 and roster_enforced and not is_registered:
            status = STATUS_UNREGISTERED_TELEMETRY
            unregistered.append(vid)
        elif n_window > 0:
            status = STATUS_TELEMETRY_ACTIVE
        elif n_hist > 0:
            # Has historical evidence at/before cutoff but nothing inside the lookback window.
            status = STATUS_REPORTED_THEN_SILENT
        else:
            # On roster, zero historical evidence: a genuinely new vehicle -> cold-start floor.
            status = STATUS_REGISTERED_NEVER_REPORTED

        silent_seconds = (cutoff_ts - seen_ts) if seen_ts > 0 else 0
        vehicles.append(
            VehicleEvidence(
                canonical_vehicle_id=vid,
                fleet_id=fleet_id,
                status=status,
                registered=is_registered,
                historical_event_count=n_hist,
                window_event_count=n_window,
                last_seen_ts=seen_ts,
                silent_seconds=max(0, silent_seconds),
                registered_ts=reg_ts,
                evidence_sources=tuple(sorted(sources.get(vid, ()))),
            )
        )

    return FleetEvidenceLedger(
        fleet_id=fleet_id,
        cutoff_ts=cutoff_ts,
        window_start_ts=window_start_ts,
        vehicles=tuple(vehicles),
        unregistered_vehicle_ids=tuple(sorted(unregistered)),
    )


__all__ = ["build_fleet_evidence", "EVIDENCE_STATUSES",
           "STATUS_TELEMETRY_ACTIVE", "STATUS_REGISTERED_NEVER_REPORTED",
           "STATUS_REPORTED_THEN_SILENT", "STATUS_UNREGISTERED_TELEMETRY"]
