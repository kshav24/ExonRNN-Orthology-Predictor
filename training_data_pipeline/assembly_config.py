#!/usr/bin/env python3
# requires: python>=3.10
"""
assembly_config.py — Auto-detect and resolve .2bit / MAF assembly tags (Phase 1).

Avoids hardcoding assembly versions (e.g., equCab2 vs HLequCab3, ornAna1 vs ornAna2)
by scanning the target 2bit directory and matching canonical species aliases.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

CANONICAL_ALIASES: Dict[str, List[str]] = {
    "human": ["hg38", "hg19"],
    "mouse": ["mm10", "mm39"],
    "cow": ["bosTau8", "bosTau9", "HLbosTau9"],
    "dog": ["canFam3", "canFam4", "canFam6", "HLcanFam4"],
    "horse": ["equCab2", "equCab3", "HLequCab3"],
    "rat": ["rn6", "rn7"],
    "bison": ["bisBis1", "HLbisBis1"],
    "microbat": ["myoLuc2"],
    "sperm_whale": ["phyCat1"],
    "opossum": ["monDom5"],
    "tasmanian_devil": ["sarHar1"],
    "platypus": ["ornAna2", "ornAna1"],
    "koala": ["HLphaCin1", "phaCin1"],
    "elephant": ["loxAfr3"],
}


def scan_2bit_dir(two_bit_dir: str) -> Dict[str, Path]:
    """Return {assembly_tag: path_to_2bit} for both nested and flat 2bit layouts."""
    root = Path(two_bit_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"2bit_dir does not exist: {two_bit_dir}")
    found: Dict[str, Path] = {}
    for p in sorted(root.glob("*.2bit")):
        found[p.stem] = p
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            nested = sub / f"{sub.name}.2bit"
            if nested.is_file():
                found[sub.name] = nested
            else:
                for p in sorted(sub.glob("*.2bit")):
                    found[p.stem] = p
    return found


def resolve_assemblies(
    requested: List[str],
    two_bit_dir: str,
    maf_species: Optional[set] = None,
) -> Dict[str, str]:
    """
    Resolve each requested assembly or logical species name against available .2bit files
    (and optionally a set of species tags observed in the MAF).
    Returns {requested_name: resolved_assembly_tag}.
    """
    available_2bit = scan_2bit_dir(two_bit_dir)
    resolved: Dict[str, str] = {}

    for req in requested:
        if req in available_2bit and (maf_species is None or req in maf_species):
            resolved[req] = req
            continue

        candidates = list(CANONICAL_ALIASES.get(req.lower(), []))
        if not candidates:
            # Also try prefix matching across aliases (e.g. equCab2 -> HLequCab3)
            for alias_list in CANONICAL_ALIASES.values():
                if req in alias_list:
                    candidates = alias_list
                    break

        match: Optional[str] = None
        for cand in candidates:
            if cand in available_2bit and (maf_species is None or cand in maf_species):
                match = cand
                break

        if match is None:
            raise ValueError(
                f"Cannot resolve assembly '{req}' in 2bit_dir={two_bit_dir} "
                f"(available: {sorted(available_2bit.keys())[:20]})"
            )
        logger.info("Resolved species '%s' -> assembly '%s'", req, match)
        resolved[req] = match

    return resolved
