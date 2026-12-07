"""M8: Per-vehicle evidence ledger separating cold-start new vehicles from silent ones."""

from ev_maint_feats.vehicle_evidence_ledger.contracts import (
    COLDSTART_FLOOR_STATUSES,
    EVIDENCE_STATUSES,
    SCHEDULABLE_STATUSES,
    FleetEvidenceLedger,
    RegisteredVehicle,
    STATUS_REGISTERED_NEVER_REPORTED,
    STATUS_REPORTED_THEN_SILENT,
    STATUS_TELEMETRY_ACTIVE,
    STATUS_UNREGISTERED_TELEMETRY,
    VehicleEvidence,
)
from ev_maint_feats.vehicle_evidence_ledger.service import VehicleEvidenceLedgerService

__all__ = [
    "COLDSTART_FLOOR_STATUSES",
    "EVIDENCE_STATUSES",
    "SCHEDULABLE_STATUSES",
    "FleetEvidenceLedger",
    "RegisteredVehicle",
    "STATUS_REGISTERED_NEVER_REPORTED",
    "STATUS_REPORTED_THEN_SILENT",
    "STATUS_TELEMETRY_ACTIVE",
    "STATUS_UNREGISTERED_TELEMETRY",
    "VehicleEvidence",
    "VehicleEvidenceLedgerService",
]
