"""M5: Deterministic 12-dim maintenance recommendation feature vector assembler."""

from ev_maint_feats.service_vector_assembler.contracts import (
    FEATURE_NAMES,
    AssembledFeaturePack,
    AssembledFeatureVector,
    FallbackFeatureInput,
    VehicleFeatureInput,
)
from ev_maint_feats.service_vector_assembler.service import VectorAssemblerService

__all__ = [
    "FEATURE_NAMES",
    "AssembledFeaturePack",
    "AssembledFeatureVector",
    "FallbackFeatureInput",
    "VectorAssemblerService",
    "VehicleFeatureInput",
]
