"""Service facade for M8 per-vehicle evidence ledger and first-day scheduling eligibility."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from ev_maint_feats.soh_schema_adapter.contracts import AdaptedSohRecord
from ev_maint_feats.vehicle_evidence_ledger.contracts import (
    EVIDENCE_STATUSES,
    FleetEvidenceLedger,
    RegisteredVehicle,
    VehicleEvidence,
)
from ev_maint_feats.vehicle_evidence_ledger.evidence_ledger import build_fleet_evidence


class VehicleEvidenceLedgerService:
    """Builds deterministic evidence ledgers separating new vehicles from silent ones."""

    def __init__(self) -> None:
        self.last_ledger: FleetEvidenceLedger | None = None

    @staticmethod
    def _coerce_roster(
        roster: Iterable[RegisteredVehicle | Mapping[str, Any]] | None,
    ) -> list[RegisteredVehicle]:
        out: list[RegisteredVehicle] = []
        for item in roster or ():
            if isinstance(item, RegisteredVehicle):
                out.append(item)
            else:
                parsed = RegisteredVehicle.from_mapping(item)
                if parsed.canonical_vehicle_id:
                    out.append(parsed)
        return out

    def build_ledger(
        self,
        fleet_id: str,
        adapted_records: Iterable[AdaptedSohRecord],
        registered_vehicles: Iterable[RegisteredVehicle | Mapping[str, Any]] | None,
        cutoff_ts: int,
        window_start_ts: int,
        alias_map: Mapping[str, str] | None = None,
    ) -> FleetEvidenceLedger:
        ledger = build_fleet_evidence(
            fleet_id=fleet_id,
            adapted_records=adapted_records,
            registered_vehicles=self._coerce_roster(registered_vehicles),
            cutoff_ts=cutoff_ts,
            window_start_ts=window_start_ts,
            alias_map=alias_map,
        )
        self.last_ledger = ledger
        return ledger

    @staticmethod
    def scheduling_advice(evidence: VehicleEvidence) -> dict[str, Any]:
        """Return the dispatcher-facing first-day recommendation for one evidence status."""
        if evidence.status == "registered_never_reported":
            return {
                "status": evidence.status,
                "schedule_today": True,
                "recommendation": "coldstart_floor_inspection",
                "rationale": "registered_with_zero_historical_telemetry",
                "treat_as_new_vehicle": True,
            }
        if evidence.status == "reported_then_silent":
            return {
                "status": evidence.status,
                "schedule_today": True,
                "recommendation": "priority_reconnect_and_inspect",
                "rationale": "historical_telemetry_exists_but_silent_in_window",
                "treat_as_new_vehicle": False,
            }
        if evidence.status == "telemetry_active":
            return {
                "status": evidence.status,
                "schedule_today": True,
                "recommendation": "feature_driven_scheduling",
                "rationale": "fresh_in_window_telemetry",
                "treat_as_new_vehicle": False,
            }
        return {
            "status": evidence.status,
            "schedule_today": False,
            "recommendation": "quarantine_verify_registration",
            "rationale": "telemetry_without_matching_roster_entry",
            "treat_as_new_vehicle": False,
        }
