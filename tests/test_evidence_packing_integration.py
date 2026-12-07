"""Integration tests for evidence grading, cold-start floor, single-vs-pack parity, and receipts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ev_maint_feats.server import EvMaintPipelineEngine, find_project_root, load_json_file


class TestEvidenceDrivenPacking(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = find_project_root()
        self.telemetry = load_json_file(self.root / "sample_data" / "ev_bms_telemetry.json")
        self.keys = (
            "cutoff_ts", "telemetry_events", "alias_links", "work_orders",
            "fleet_profiles", "registered_vehicles",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _engine(self) -> EvMaintPipelineEngine:
        eng = EvMaintPipelineEngine.from_project_defaults(db_path=str(self.tmp / "e.db"))
        eng.evolve_view({"version_tag": "v2", "scale_mode": "percentage_v2", "expected_revision": 1})
        return eng

    def _payload(self, fleet_id: str) -> dict:
        payload = {k: self.telemetry[k] for k in self.keys}
        payload["fleet_id"] = fleet_id
        return payload

    def test_pack_classifies_four_evidence_states(self) -> None:
        eng = self._engine()
        out = eng.pack_features(self._payload("FLT-SZ-RIDE-01"))
        summary = out["evidence_ledger"]["summary"]
        self.assertEqual(summary["telemetry_active"], 3)
        self.assertEqual(summary["registered_never_reported"], 1)
        self.assertEqual(summary["reported_then_silent"], 1)
        self.assertEqual(summary["unregistered_telemetry"], 1)

        by_status = {v["evidence_status"]: v for v in out["feature_pack"]["vectors"]}
        # Cold-start floor exists and is marked as a new vehicle.
        floor = by_status["registered_never_reported"]
        self.assertTrue(floor["treat_as_new_vehicle"])
        self.assertEqual(floor["scheduling_recommendation"], "coldstart_floor_inspection")
        # Silent vehicle is scheduled but never treated as new.
        silent = by_status["reported_then_silent"]
        self.assertFalse(silent["treat_as_new_vehicle"])
        self.assertEqual(silent["scheduling_recommendation"], "priority_reconnect_and_inspect")
        # Unregistered telemetry is excluded from the pack.
        self.assertNotIn("vin:LUNREGISTERED9999",
                         {v["vehicle_id"] for v in out["feature_pack"]["vectors"]})

    def test_single_vehicle_lookup_matches_fleet_pack_exactly(self) -> None:
        eng = self._engine()
        payload = self._payload("FLT-SZ-RIDE-01")
        pack = eng.pack_features(payload)
        pack_vecs = {v["vehicle_id"]: v for v in pack["feature_pack"]["vectors"]}

        for vid in ("vin:LNBSCU3H2NT104821", "LNEWVIN00000000001", "vin:LSILENT00000000001"):
            one_payload = dict(payload)
            one_payload["vehicle_id"] = vid
            single = eng.lookup_vehicle(one_payload)
            self.assertTrue(single["found"])
            matched = pack_vecs[single["vehicle_id"]]
            self.assertEqual(single["urgency_score"], matched["urgency_score"])
            self.assertEqual(single["vector_digest"], matched["vector_digest"])
            self.assertEqual(single["values"], matched["values"])

    def test_lookup_quarantines_unregistered_and_rejects_unknown(self) -> None:
        eng = self._engine()
        payload = self._payload("FLT-SZ-RIDE-01")
        p = dict(payload)
        p["vehicle_id"] = "LUNREGISTERED9999"
        self.assertFalse(eng.lookup_vehicle(p)["found"])
        p2 = dict(payload)
        p2["vehicle_id"] = "NO-SUCH-CAR"
        self.assertFalse(eng.lookup_vehicle(p2)["found"])

    def test_lookback_change_moves_score_and_is_recorded_in_receipt(self) -> None:
        eng = self._engine()
        payload = self._payload("FLT-SZ-RIDE-01")
        out_default = eng.pack_features(dict(payload))

        short = dict(payload)
        short["lookback_seconds"] = 3 * 86_400
        out_short = eng.pack_features(short)

        self.assertNotEqual(
            out_default["policy_context"]["lookback_seconds_used"],
            out_short["policy_context"]["lookback_seconds_used"],
        )
        # At least one vehicle's urgency changes because the Welford baseline window changed.
        d_map = {v["vehicle_id"]: v["urgency_score"] for v in out_default["feature_pack"]["vectors"]}
        s_map = {v["vehicle_id"]: v["urgency_score"] for v in out_short["feature_pack"]["vectors"]}
        self.assertTrue(any(d_map[k] != s_map[k] for k in d_map if k in s_map))

        receipt = eng.receipts.recent_receipts(limit=1, fleet_id="FLT-SZ-RIDE-01")[0]
        pc = receipt.payload["policy_context"]
        self.assertEqual(pc["lookback_seconds_used"], 3 * 86_400)
        self.assertEqual(len(pc["urgency_weights"]), 12)
        self.assertIn("selected_prior_strength_k", pc)
        self.assertIn("evidence_status", receipt.payload)

    def test_prior_weight_change_alters_coldstart_floor_score(self) -> None:
        priors = load_json_file(self.root / "sample_data" / "fleet_coldstart_priors.json")["priors"]
        with tempfile.TemporaryDirectory() as td:
            eng_a = EvMaintPipelineEngine(db_path=str(Path(td) / "a.db"), priors_data=priors)
            eng_a.evolve_view({"version_tag": "v2", "scale_mode": "percentage_v2", "expected_revision": 1})
            out_a = eng_a.pack_features(self._payload("FLT-CD-LOGISTICS-NEW"))

            priors_b = json.loads(json.dumps(priors))
            for rule in priors_b:
                rule["prior_strength"] = rule["prior_strength"] * 5
        with tempfile.TemporaryDirectory() as td:
            eng_b = EvMaintPipelineEngine(db_path=str(Path(td) / "b.db"), priors_data=priors_b)
            eng_b.evolve_view({"version_tag": "v2", "scale_mode": "percentage_v2", "expected_revision": 1})
            out_b = eng_b.pack_features(self._payload("FLT-CD-LOGISTICS-NEW"))

        alpha_a = out_a["coldstart"]["shrinkage_alpha"]
        alpha_b = out_b["coldstart"]["shrinkage_alpha"]
        self.assertNotEqual(alpha_a, alpha_b)
        floor_a = next(v for v in out_a["feature_pack"]["vectors"]
                       if v["evidence_status"] == "registered_never_reported")
        floor_b = next(v for v in out_b["feature_pack"]["vectors"]
                       if v["evidence_status"] == "registered_never_reported")
        self.assertNotEqual(floor_a["urgency_score"], floor_b["urgency_score"])

    def test_new_fleet_never_reported_vehicle_gets_floor_vector(self) -> None:
        eng = self._engine()
        out = eng.pack_features(self._payload("FLT-CD-LOGISTICS-NEW"))
        statuses = {v["evidence_status"] for v in out["feature_pack"]["vectors"]}
        self.assertIn("registered_never_reported", statuses)
        floor = next(v for v in out["feature_pack"]["vectors"]
                     if v["evidence_status"] == "registered_never_reported")
        self.assertTrue(floor["treat_as_new_vehicle"])
        # A 12-dim vector is still produced even without any telemetry.
        self.assertEqual(len(floor["values"]), 12)

    def test_batch_parity_remains_under_tolerance(self) -> None:
        eng = self._engine()
        out = eng.pack_features(self._payload("FLT-SZ-RIDE-01"))
        self.assertLess(out["feature_pack"]["max_single_batch_diff"], 1e-6)


if __name__ == "__main__":
    unittest.main()
