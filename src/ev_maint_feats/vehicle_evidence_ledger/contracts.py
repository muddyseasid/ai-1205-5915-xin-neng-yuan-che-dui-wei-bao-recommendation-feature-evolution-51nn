"""Public contracts for M8 per-vehicle evidence ledger and first-day scheduling classification.

The ledger answers the dispatcher's core question: *which evidence may we trust before the
first valid telemetry arrives?*  It separates a genuinely new, registered-but-never-reported
vehicle (eligible for a cold-start floor recommendation) from a vehicle that reported in the
past and then went silent (which must never be re-scheduled as if it were new).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

# Evidence status constants (single source of truth shared by M8/M5/M7/server).
STATUS_TELEMETRY_ACTIVE = "telemetry_active"
STATUS_REGISTERED_NEVER_REPORTED = "registered_never_reported"
STATUS_REPORTED_THEN_SILENT = "reported_then_silent"
STATUS_UNREGISTERED_TELEMETRY = "unregistered_telemetry"

# A vehicle is only treated as new when it has *never* produced a valid event at or before
# the cutoff.  Any historical event inside the strict cutoff counts as prior evidence.
EVIDENCE_STATUSES: tuple[str, ...] = (
    STATUS_TELEMETRY_ACTIVE,
    STATUS_REGISTERED_NEVER_REPORTED,
    STATUS_REPORTED_THEN_SILENT,
    STATUS_UNREGISTERED_TELEMETRY,
)

# Statuses that receive a first-day maintenance scheduling recommendation.
SCHEDULABLE_STATUSES: tuple[str, ...] = (
    STATUS_TELEMETRY_ACTIVE,
    STATUS_REGISTERED_NEVER_REPORTED,
    STATUS_REPORTED_THEN_SILENT,
)

# Only a registered vehicle with zero historical evidence qualifies for the cold-start floor.
COLDSTART_FLOOR_STATUSES: tuple[str, ...] = (STATUS_REGISTERED_NEVER_REPORTED,)


@dataclass(frozen=True)
class RegisteredVehicle:
    """A vehicle present in the fleet registration roster (the dispatch book of record)."""

    canonical_vehicle_id: str
    fleet_id: str
    registered_ts: int = 0
    # Optional human-facing identifiers kept for audit/display only; never used for scoring.
    vin: str = ""
    plate: str = ""

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "RegisteredVehicle":
        ident = str(
            data.get("canonical_vehicle_id")
            or data.get("vehicle_id")
            or data.get("vin")
            or ""
        ).strip()
        fleet_id = str(data.get("fleet_id") or "FLT-UNKNOWN").strip()
        return cls(
            canonical_vehicle_id=ident,
            fleet_id=fleet_id,
            registered_ts=int(data.get("registered_ts") or data.get("onboarded_ts") or 0),
            vin=str(data.get("vin") or "").strip(),
            plate=str(data.get("plate") or "").strip(),
        )


@dataclass(frozen=True)
class VehicleEvidence:
    """Evidence classification for one vehicle at a fixed cutoff, with provenance counts."""

    canonical_vehicle_id: str
    fleet_id: str
    status: str
    registered: bool
    # Number of valid telemetry events at or before cutoff (0 for never-reported vehicles).
    historical_event_count: int
    # Number of valid telemetry events inside the active lookback window.
    window_event_count: int
    last_seen_ts: int
    silent_seconds: int
    registered_ts: int
    # Alias identifiers that resolved to this canonical id, for audit traceability.
    evidence_sources: tuple[str, ...] = field(default_factory=tuple)

    @property
    def coldstart_floor_eligible(self) -> bool:
        """True only for a registered vehicle that has never reported at or before cutoff."""
        return self.status in COLDSTART_FLOOR_STATUSES

    @property
    def schedulable(self) -> bool:
        return self.status in SCHEDULABLE_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_vehicle_id": self.canonical_vehicle_id,
            "fleet_id": self.fleet_id,
            "status": self.status,
            "registered": self.registered,
            "historical_event_count": self.historical_event_count,
            "window_event_count": self.window_event_count,
            "last_seen_ts": self.last_seen_ts,
            "silent_seconds": self.silent_seconds,
            "registered_ts": self.registered_ts,
            "coldstart_floor_eligible": self.coldstart_floor_eligible,
            "schedulable": self.schedulable,
            "evidence_sources": list(self.evidence_sources),
        }


@dataclass(frozen=True)
class FleetEvidenceLedger:
    """Deterministic, order-independent evidence ledger for a whole fleet at one cutoff."""

    fleet_id: str
    cutoff_ts: int
    window_start_ts: int
    vehicles: tuple[VehicleEvidence, ...]
    unregistered_vehicle_ids: tuple[str, ...]

    def by_status(self, status: str) -> tuple[VehicleEvidence, ...]:
        return tuple(v for v in self.vehicles if v.status == status)

    def get(self, canonical_vehicle_id: str) -> VehicleEvidence | None:
        for v in self.vehicles:
            if v.canonical_vehicle_id == canonical_vehicle_id:
                return v
        return None

    def summary(self) -> dict[str, int]:
        counts = {status: 0 for status in EVIDENCE_STATUSES}
        for v in self.vehicles:
            counts[v.status] = counts.get(v.status, 0) + 1
        counts["total"] = len(self.vehicles)
        counts["unregistered_telemetry"] = len(self.unregistered_vehicle_ids)
        return counts
