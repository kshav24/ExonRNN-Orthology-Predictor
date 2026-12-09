#!/usr/bin/env python3
# requires: torch>=2.0, numpy>=1.24, pandas>=2.0, biopython>=1.81
"""
ExonRNN — Exon-level recurrent neural orthology predictor and 4-layer Orthology Gate.
"""

from exonrnn.features import (
    DEFAULT_MODELS_DIR,
    build_calibrated_clocks,
    compute_diamond_competitive_features,
    extract_base_features,
    load_enst_to_ensg_map,
    load_self_paralog_table,
    load_species_clock_table,
    normalize_tid,
    preprocess_matrices,
)
from exonrnn.model import ExonRNN, assign_confidence_tier
from exonrnn.orthology_gate import (
    OrthologyGate,
    compute_sister_ds_flags,
    decide_gate_action,
    write_orthology_audit_tsv,
)

__all__ = [
    "DEFAULT_MODELS_DIR",
    "ExonRNN",
    "OrthologyGate",
    "assign_confidence_tier",
    "build_calibrated_clocks",
    "compute_diamond_competitive_features",
    "compute_sister_ds_flags",
    "decide_gate_action",
    "extract_base_features",
    "load_enst_to_ensg_map",
    "load_self_paralog_table",
    "load_species_clock_table",
    "normalize_tid",
    "preprocess_matrices",
    "write_orthology_audit_tsv",
]
