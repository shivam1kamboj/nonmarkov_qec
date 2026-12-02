"""Decoders: MWPM (PyMatching) for surface codes, plus the v2 decoder ladder."""

from nonmarkov_qec.decoders.correlation_aware import (
    EDGE_P_FLOOR,
    CorrelationAwareDecoder,
    SiteEdgeMap,
    edge_weights,
    oracle_matching,
)
from nonmarkov_qec.decoders.matching import (
    DecodeResult,
    estimate_logical_error_rate,
    matching_from_circuit,
)
from nonmarkov_qec.decoders.smoother import (
    LinearPosterior,
    ar1_filter_steady_state,
    ar1_smoother_steady_state,
    lmmse_posterior,
)

__all__ = [
    "EDGE_P_FLOOR",
    "CorrelationAwareDecoder",
    "DecodeResult",
    "LinearPosterior",
    "SiteEdgeMap",
    "ar1_filter_steady_state",
    "ar1_smoother_steady_state",
    "edge_weights",
    "estimate_logical_error_rate",
    "lmmse_posterior",
    "matching_from_circuit",
    "oracle_matching",
]
