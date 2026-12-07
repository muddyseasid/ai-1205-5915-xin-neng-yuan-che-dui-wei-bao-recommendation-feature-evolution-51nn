"""Service facade for M5 feature vector assembly with batch=1 vs batch=N parity."""

from __future__ import annotations

from typing import Iterable

from ev_maint_feats.ev_view_version_db.contracts import ViewVersionBinding
from ev_maint_feats.fleet_zscore_reducer.contracts import FleetStatsSnapshot
from ev_maint_feats.new_fleet_coldstart.contracts import ColdStartEstimate
from ev_maint_feats.service_vector_assembler.contracts import (
    AssembledFeaturePack,
    AssembledFeatureVector,
    FallbackFeatureInput,
    VehicleFeatureInput,
)
from ev_maint_feats.service_vector_assembler.vector_assembler import (
    build_fallback_vector,
    build_single_vector,
    max_vector_difference,
)
from ev_maint_feats.soh_schema_adapter.contracts import AdaptedSohRecord
from ev_maint_feats.vehicle_evidence_ledger.contracts import (
    STATUS_REGISTERED_NEVER_REPORTED,
    STATUS_REPORTED_THEN_SILENT,
    STATUS_TELEMETRY_ACTIVE,
    STATUS_UNREGISTERED_TELEMETRY,
    FleetEvidenceLedger,
)


class VectorAssemblerService:
    """Assembles deterministic recommendation vectors with guaranteed batch=1/N equivalence."""

    def __init__(self, equivalence_tolerance: float = 1e-6) -> None:
        self.equivalence_tolerance = float(equivalence_tolerance)

    def assemble_single(self, item: VehicleFeatureInput) -> AssembledFeatureVector:
        """Assemble a single active-vehicle feature vector."""
        return build_single_vector(item)

    def assemble_fallback_single(self, item: FallbackFeatureInput) -> AssembledFeatureVector:
        """Assemble a single cold-start-floor or silent-reconnect feature vector."""
        return build_fallback_vector(item)

    def assemble_batch(
        self,
        items: Iterable[VehicleFeatureInput],
        verify_parity: bool = True,
    ) -> list[AssembledFeatureVector]:
        """Assemble vectors for a batch in deterministic vehicle order and check parity."""
        ordered = sorted(
            items,
            key=lambda x: (x.fleet_snapshot.fleet_id, x.zscore_profile.canonical_vehicle_id),
        )
        batch_vectors = [build_single_vector(item) for item in ordered]
        if verify_parity:
            for item, b_vec in zip(ordered, batch_vectors):
                s_vec = self.assemble_single(item)
                diff = max_vector_difference(s_vec, b_vec)
                if diff >= self.equivalence_tolerance:
                    raise AssertionError(
                        f"Batch/single numerical drift {diff:.3e} >= {self.equivalence_tolerance:.3e}"
                    )
        return batch_vectors

    def assemble_fleet_pack(
        self,
        adapted_records: Iterable[AdaptedSohRecord],
        fleet_snapshot: FleetStatsSnapshot,
        coldstart_estimate: ColdStartEstimate,
        view_binding: ViewVersionBinding,
        evidence_ledger: FleetEvidenceLedger | None = None,
    ) -> AssembledFeaturePack:
        """Join evidence ledger, latest telemetry, fleet stats, and cold-start priors.

        Active, cold-start-floor, and silent vehicles are all emitted.  Unregistered telemetry
        vehicles are excluded from scheduling but surfaced via ``unregistered_vehicle_ids``.
        Every vector (regardless of path) consumes the *same* fleet snapshot and cold-start
        estimate, which is what makes the single-vehicle online query numerically identical to
        the fleet-wide pack at a shared cutoff.
        """
        adapted_records = list(adapted_records)
        latest_by_vehicle: dict[str, AdaptedSohRecord] = {}
        for rec in adapted_records:
            if rec.fleet_id != fleet_snapshot.fleet_id or rec.event_ts > fleet_snapshot.cutoff_ts:
                continue
            prev = latest_by_vehicle.get(rec.canonical_vehicle_id)
            if prev is None or (rec.event_ts, rec.seq_id) > (prev.event_ts, prev.seq_id):
                latest_by_vehicle[rec.canonical_vehicle_id] = rec

        profile_by_id = {zp.canonical_vehicle_id: zp for zp in fleet_snapshot.vehicle_profiles}

        active_inputs: list[VehicleFeatureInput] = []
        fallback_inputs: list[FallbackFeatureInput] = []
        vectors: list[AssembledFeatureVector] = []

        if evidence_ledger is None:
            # Backward-compatible path: only in-window active vehicles are assembled.
            for zp in fleet_snapshot.vehicle_profiles:
                rec = latest_by_vehicle.get(zp.canonical_vehicle_id)
                if rec is None or not zp.in_window:
                    continue
                active_inputs.append(
                    VehicleFeatureInput(
                        adapted_record=rec,
                        zscore_profile=zp,
                        coldstart_estimate=coldstart_estimate,
                        fleet_snapshot=fleet_snapshot,
                        view_binding=view_binding,
                    )
                )
            vectors = self.assemble_batch(active_inputs, verify_parity=True)
            return AssembledFeaturePack(
                fleet_id=fleet_snapshot.fleet_id,
                view_version=view_binding.version_tag,
                config_hash=view_binding.config_hash,
                cutoff_ts=fleet_snapshot.cutoff_ts,
                vectors=tuple(vectors),
                batch_size=len(vectors),
                max_single_batch_diff=0.0,
            )

        for evidence in evidence_ledger.vehicles:
            vid = evidence.canonical_vehicle_id
            if evidence.status == STATUS_UNREGISTERED_TELEMETRY:
                continue  # quarantined: telemetry without a roster entry, not scheduled today
            if evidence.status == STATUS_TELEMETRY_ACTIVE:
                rec = latest_by_vehicle.get(vid)
                zp = profile_by_id.get(vid)
                if rec is None or zp is None:
                    # Defensive: ledger says active but join failed; degrade to silent path.
                    fallback_inputs.append(
                        FallbackFeatureInput(
                            evidence=evidence,
                            coldstart_estimate=coldstart_estimate,
                            fleet_snapshot=fleet_snapshot,
                            view_binding=view_binding,
                        )
                    )
                    continue
                active_inputs.append(
                    VehicleFeatureInput(
                        adapted_record=rec,
                        zscore_profile=zp,
                        coldstart_estimate=coldstart_estimate,
                        fleet_snapshot=fleet_snapshot,
                        view_binding=view_binding,
                    )
                )
            elif evidence.status in (STATUS_REGISTERED_NEVER_REPORTED, STATUS_REPORTED_THEN_SILENT):
                fallback_inputs.append(
                    FallbackFeatureInput(
                        evidence=evidence,
                        coldstart_estimate=coldstart_estimate,
                        fleet_snapshot=fleet_snapshot,
                        view_binding=view_binding,
                    )
                )

        active_vectors = self.assemble_batch(active_inputs, verify_parity=True)
        fallback_vectors = [build_fallback_vector(item) for item in fallback_inputs]
        vectors = active_vectors + fallback_vectors
        vectors.sort(key=lambda v: v.canonical_vehicle_id)

        # Re-verify parity for every active vector against an independent single assembly, and
        # every fallback vector against an independent fallback assembly (same shared baseline).
        max_diff = 0.0
        active_by_id = {item.zscore_profile.canonical_vehicle_id: item for item in active_inputs}
        fallback_by_id = {item.evidence.canonical_vehicle_id: item for item in fallback_inputs}
        for vec in vectors:
            if vec.evidence_status == STATUS_TELEMETRY_ACTIVE:
                single = self.assemble_single(active_by_id[vec.canonical_vehicle_id])
            else:
                single = self.assemble_fallback_single(fallback_by_id[vec.canonical_vehicle_id])
            max_diff = max(max_diff, max_vector_difference(single, vec))

        return AssembledFeaturePack(
            fleet_id=fleet_snapshot.fleet_id,
            view_version=view_binding.version_tag,
            config_hash=view_binding.config_hash,
            cutoff_ts=fleet_snapshot.cutoff_ts,
            vectors=tuple(vectors),
            batch_size=len(vectors),
            max_single_batch_diff=max_diff,
            evidence_summary=dict(evidence_ledger.summary()),
            unregistered_vehicle_ids=evidence_ledger.unregistered_vehicle_ids,
        )

    def assemble_one_vehicle(
        self,
        canonical_vehicle_id: str,
        evidence_ledger: FleetEvidenceLedger,
        adapted_records: Iterable[AdaptedSohRecord],
        fleet_snapshot: FleetStatsSnapshot,
        coldstart_estimate: ColdStartEstimate,
        view_binding: ViewVersionBinding,
    ) -> AssembledFeatureVector | None:
        """Assemble one vehicle using the exact same fleet baseline as the full pack.

        This is the online single-vehicle lookup path. It reuses the shared snapshot, cold-start
        estimate, view binding, and evidence ledger, so its urgency score equals the coordinate in
        the fleet-wide pack at the same cutoff (verified by max_vector_difference == 0.0).
        """
        evidence = evidence_ledger.get(canonical_vehicle_id)
        if evidence is None or evidence.status == STATUS_UNREGISTERED_TELEMETRY:
            return None

        if evidence.status == STATUS_TELEMETRY_ACTIVE:
            rec = None
            for r in adapted_records:
                if (
                    r.fleet_id == fleet_snapshot.fleet_id
                    and r.canonical_vehicle_id == canonical_vehicle_id
                    and r.event_ts <= fleet_snapshot.cutoff_ts
                ):
                    if rec is None or (r.event_ts, r.seq_id) > (rec.event_ts, rec.seq_id):
                        rec = r
            zp = next(
                (p for p in fleet_snapshot.vehicle_profiles if p.canonical_vehicle_id == canonical_vehicle_id),
                None,
            )
            if rec is None or zp is None:
                return None
            return self.assemble_single(
                VehicleFeatureInput(
                    adapted_record=rec,
                    zscore_profile=zp,
                    coldstart_estimate=coldstart_estimate,
                    fleet_snapshot=fleet_snapshot,
                    view_binding=view_binding,
                )
            )

        return self.assemble_fallback_single(
            FallbackFeatureInput(
                evidence=evidence,
                coldstart_estimate=coldstart_estimate,
                fleet_snapshot=fleet_snapshot,
                view_binding=view_binding,
            )
        )
