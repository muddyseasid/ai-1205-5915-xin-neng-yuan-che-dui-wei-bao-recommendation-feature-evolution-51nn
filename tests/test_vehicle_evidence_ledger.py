"""Unit tests for M8 vehicle_evidence_ledger (evidence grading for first-day scheduling)."""

from __future__ import annotations

import unittest

from ev_maint_feats.soh_schema_adapter.contracts import AdaptedSohRecord
from ev_maint_feats.vehicle_evidence_ledger import (
    RegisteredVehicle,
    VehicleEvidenceLedgerService,
    STATUS_REGISTERED_NEVER_REPORTED,
    STATUS_REPORTED_THEN_SILENT,
    STATUS_TELEMETRY_ACTIVE,
    STATUS_UNREGISTERED_TELEMETRY,
)

CUTOFF = 1_764_892_800
WINDOW_START = CUTOFF - 7_776_000


def _record(seq_id: str, vid: str, event_ts: int, fleet_id: str = "FLT-1") -> AdaptedSohRecord:
    return AdaptedSohRecord(
        seq_id=seq_id,
        canonical_vehicle_id=vid,
        fleet_id=fleet_id,
        source_vendor="CATL-G3",
        event_ts=event_ts,
        source_schema_version="v2",
        target_view_version="v2",
        config_hash="h",
        soh_value=90.0,
        soh_pct_canonical=90.0,
        soh_bin_idx=4,
        dcir_value=32.0,
        dcir_mohm_canonical=32.0,
        fast_charge_value=0.4,
        fast_charge_ratio_canonical=0.4,
        cell_temp_delta_c=4.0,
        cell_imbalance_mv=10.0,
        odometer_km=50000.0,
        daily_mileage_km=180.0,
        ambient_temp_c=20.0,
        rescaled_from_legacy=False,
    )


def _roster(vid: str, fleet_id: str = "FLT-1", registered_ts: int = 0) -> RegisteredVehicle:
    return RegisteredVehicle(canonical_vehicle_id=vid, fleet_id=fleet_id, registered_ts=registered_ts)


class TestVehicleEvidenceLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = VehicleEvidenceLedgerService()

    def test_four_way_classification(self) -> None:
        records = [
            _record("A1", "vin:ACTIVE", CUTOFF - 100),
            _record("S1", "vin:SILENT", WINDOW_START - 500),  # historical but outside window
            _record("U1", "vin:UNREG", CUTOFF - 100),
        ]
        roster = [
            _roster("vin:ACTIVE"),
            _roster("vin:SILENT"),
            _roster("vin:NEW"),  # registered, never reported
        ]
        ledger = self.svc.build_ledger("FLT-1", records, roster, CUTOFF, WINDOW_START)
        by_id = {v.canonical_vehicle_id: v for v in ledger.vehicles}

        self.assertEqual(by_id["vin:ACTIVE"].status, STATUS_TELEMETRY_ACTIVE)
        self.assertEqual(by_id["vin:SILENT"].status, STATUS_REPORTED_THEN_SILENT)
        self.assertEqual(by_id["vin:NEW"].status, STATUS_REGISTERED_NEVER_REPORTED)
        self.assertEqual(by_id["vin:UNREG"].status, STATUS_UNREGISTERED_TELEMETRY)
        self.assertEqual(ledger.unregistered_vehicle_ids, ("vin:UNREG",))

    def test_silent_vehicle_is_never_coldstart_floor_eligible(self) -> None:
        records = [_record("S1", "vin:SILENT", WINDOW_START - 10)]
        roster = [_roster("vin:SILENT")]
        ledger = self.svc.build_ledger("FLT-1", records, roster, CUTOFF, WINDOW_START)
        silent = ledger.get("vin:SILENT")
        self.assertEqual(silent.status, STATUS_REPORTED_THEN_SILENT)
        self.assertFalse(silent.coldstart_floor_eligible)
        self.assertGreaterEqual(silent.historical_event_count, 1)
        self.assertEqual(silent.window_event_count, 0)
        self.assertGreater(silent.silent_seconds, 0)

    def test_only_registered_never_reported_gets_floor(self) -> None:
        roster = [_roster("vin:NEW")]
        ledger = self.svc.build_ledger("FLT-1", [], roster, CUTOFF, WINDOW_START)
        new_v = ledger.get("vin:NEW")
        self.assertEqual(new_v.status, STATUS_REGISTERED_NEVER_REPORTED)
        self.assertTrue(new_v.coldstart_floor_eligible)
        self.assertTrue(new_v.schedulable)
        advice = self.svc.scheduling_advice(new_v)
        self.assertEqual(advice["recommendation"], "coldstart_floor_inspection")
        self.assertTrue(advice["treat_as_new_vehicle"])

    def test_future_telemetry_does_not_count_as_historical(self) -> None:
        # A registered vehicle whose only event is after cutoff is still "never reported"
        # because future evidence is strictly excluded.
        records = [_record("F1", "vin:NEW", CUTOFF + 1)]
        roster = [_roster("vin:NEW")]
        ledger = self.svc.build_ledger("FLT-1", records, roster, CUTOFF, WINDOW_START)
        self.assertEqual(ledger.get("vin:NEW").status, STATUS_REGISTERED_NEVER_REPORTED)
        self.assertEqual(ledger.get("vin:NEW").historical_event_count, 0)

    def test_order_invariance_and_fleet_isolation(self) -> None:
        records = [
            _record("A1", "vin:B", CUTOFF - 100),
            _record("A2", "vin:A", CUTOFF - 200),
            _record("A3", "vin:OTHER", CUTOFF - 50, fleet_id="FLT-2"),
        ]
        roster = [_roster("vin:A"), _roster("vin:B"), _roster("vin:OTHER", fleet_id="FLT-2")]
        l1 = self.svc.build_ledger("FLT-1", records, roster, CUTOFF, WINDOW_START)
        l2 = self.svc.build_ledger("FLT-1", list(reversed(records)), list(reversed(roster)), CUTOFF, WINDOW_START)
        self.assertEqual([v.canonical_vehicle_id for v in l1.vehicles],
                         [v.canonical_vehicle_id for v in l2.vehicles])
        self.assertEqual(
            {v.canonical_vehicle_id for v in l1.vehicles}, {"vin:A", "vin:B"}
        )
        self.assertEqual(l1.summary(), l2.summary())

    def test_bare_vin_roster_joins_canonical_vin_prefixed_id(self) -> None:
        # Telemetry canonical id is "vin:<VIN>"; a roster storing the bare VIN must still join.
        records = [_record("A1", "vin:ABC123DEF456GHIJK", CUTOFF - 100)]
        roster = [{"canonical_vehicle_id": "ABC123DEF456GHIJK", "fleet_id": "FLT-1"}]
        ledger = self.svc.build_ledger(
            "FLT-1", records, roster, CUTOFF, WINDOW_START,
            alias_map={"vin:ABC123DEF456GHIJK": "vin:ABC123DEF456GHIJK"},
        )
        self.assertEqual(ledger.get("vin:ABC123DEF456GHIJK").status, STATUS_TELEMETRY_ACTIVE)

    def test_scheduling_advice_for_each_status(self) -> None:
        records = [_record("U1", "vin:UNREG", CUTOFF - 100), _record("S1", "vin:SILENT", WINDOW_START - 5)]
        roster = [_roster("vin:SILENT"), _roster("vin:NEW")]
        ledger = self.svc.build_ledger("FLT-1", records, roster, CUTOFF, WINDOW_START)
        advice = {v.canonical_vehicle_id: self.svc.scheduling_advice(v) for v in ledger.vehicles}
        self.assertFalse(advice["vin:UNREG"]["schedule_today"])
        self.assertEqual(advice["vin:UNREG"]["recommendation"], "quarantine_verify_registration")
        self.assertEqual(advice["vin:SILENT"]["recommendation"], "priority_reconnect_and_inspect")
        self.assertFalse(advice["vin:SILENT"]["treat_as_new_vehicle"])
        self.assertEqual(advice["vin:NEW"]["recommendation"], "coldstart_floor_inspection")


if __name__ == "__main__":
    unittest.main()
