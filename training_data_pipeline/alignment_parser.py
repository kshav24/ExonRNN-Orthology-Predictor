#!/usr/bin/env python3
# requires: python>=3.10
"""
alignment_parser.py — Fixed CESAR multi-exon alignment parser & phase stripper (Phase 1).

Fixes vs legacy generate_training_data.py:
  - _strip_phase() handles leading/trailing '-' gaps before lowercase split-codon bases
    (e.g. '--aATG...' or '...ATGg--') while preserving pure codon deletions ('---ATG').
  - split_and_clean_multiexon() preserves true 1-based reference exon indices (1..K)
    so stripping a micro-exon to empty never shifts downstream exon_number values.
"""

from typing import List, Tuple


def _strip_phase(r: str, q: str) -> Tuple[str, str]:
    """
    Strip split-codon lowercase phase bases from 5' and 3' exon edges,
    even when CESAR places '-' gaps before leading or after trailing lowercase bases.
    Preserves pure codon deletions ('---') adjacent to uppercase reference bases.
    """
    if len(r) != len(q):
        raise ValueError(f"Length mismatch in _strip_phase: len(r)={len(r)} != len(q)={len(q)}")

    upper_indices = [i for i, ch in enumerate(r) if "A" <= ch <= "Z"]
    if not upper_indices:
        return "", ""

    first_upper = upper_indices[0]
    last_upper = upper_indices[-1]

    # 5' trim: if any lowercase exists before first_upper, cut after the last such lowercase
    left_lower = [i for i in range(first_upper) if "a" <= r[i] <= "z"]
    p5 = (left_lower[-1] + 1) if left_lower else 0

    # 3' trim: if any lowercase exists after last_upper, cut at the first such lowercase
    right_lower = [i for i in range(last_upper + 1, len(r)) if "a" <= r[i] <= "z"]
    p3 = right_lower[0] if right_lower else len(r)

    return r[p5:p3].upper(), q[p5:p3].upper()


def split_and_clean_multiexon(ref_seq: str, query_seq: str) -> List[Tuple[int, str, str]]:
    """
    Split CESAR multi-exon output into [(true_1based_exon_number, ref_ex, query_ex)].
    Preserves true 1-based reference exon indices even if an exon strips to empty.
    """
    if not ref_seq or not query_seq or len(ref_seq) != len(query_seq):
        return []

    results: List[Tuple[int, str, str]] = []
    n = len(ref_seq)
    i = 0
    raw_exon_idx = 0

    while i < n:
        while i < n and (ref_seq[i] == " " or ref_seq[i] == ">"):
            i += 1
        if i >= n:
            break

        start = i
        while i < n and ref_seq[i] != " " and ref_seq[i] != ">":
            i += 1
        end = i

        raw_exon_idx += 1
        r_ex, q_ex = _strip_phase(ref_seq[start:end], query_seq[start:end])
        if r_ex.strip("-"):
            results.append((raw_exon_idx, r_ex, q_ex))

    return results
