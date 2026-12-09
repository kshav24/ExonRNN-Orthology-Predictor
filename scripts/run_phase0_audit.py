#!/usr/bin/env python3
# requires: pandas>=2.0, numpy>=1.24
"""
run_phase0_audit.py — Phase 0 Forensic Audit of Existing Data & V12 Skin Screen.

Strictly read-only on all input datasets. Writes outputs only to:
  /mnt/c/work/profiler_testing/v13_orthology_pipeline/00_existing_data_audit/
    - audit_metrics.json
    - disjoint_splits_manifest.json
    - PHASE0_AUDIT_REPORT.md
"""

import hashlib
import json
import logging
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

SEED = 42

OUT_DIR = Path("/mnt/c/work/profiler_testing/v13_orthology_pipeline/00_existing_data_audit")

CURATED_DATASETS: Dict[str, Path] = {
    "train_curated": Path("/mnt/c/work/profiler_testing/Training_data/train_curated.csv"),
    "test_curated": Path("/mnt/c/work/profiler_testing/Training_data/test_curated.csv"),
    "train_non_placental_v3": Path("/mnt/c/work/profiler_testing/non_placental_training_data/train_non_placental_v3.csv"),
    "test_non_placental_v3": Path("/mnt/c/work/profiler_testing/non_placental_training_data/test_non_placental_v3.csv"),
}

VALIDATION_SPECIES = ["rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"]
VALIDATION_DIR = Path("/mnt/c/work/profiler_testing/ensembl_validation")

PARALOG_PAIRS_PATH = Path("/mnt/c/work/profiler_testing/training_data_pipeline/ortholog_paralog_pair_negatives.txt")
ENSG_TO_ENST_PATH = Path("/mnt/c/work/profiler_testing/training_data_pipeline/ensg_to_enst.tsv")

SKIN_SCORES_PATH = Path("/home/keshav/skin_analysis_review_2026-11-18/relax_orthology_screen_v1/results/sequence_scores.tsv")
SKIN_RETAINED_FLAGS_PATH = Path("/home/keshav/skin_analysis_review_2026-11-18/revised_final_set_20261119/retained_sequence_review_flags.tsv")
SKIN_FLAGGED_REVIEW_PATH = Path("/home/keshav/skin_analysis_review_2026-11-18/relax_orthology_screen_v1/claim_audit_20261119/flagged_projection_review.tsv")
SKIN_CLAIM_AUDIT_PATH = Path("/home/keshav/skin_analysis_review_2026-11-18/relax_orthology_screen_v1/claim_audit_20261119/CLAIM_AUDIT.md")
SKIN_PER_SPECIES_PATH = Path("/home/keshav/skin_analysis_review_2026-11-20/sebum_triglyceride_gene_loss/relax_followup/orthology_review_20261122/per_species.tsv")

RE_ANY_LOWER = re.compile(r"[acgt]")
RE_LEAD_LOWER = re.compile(r"^[acgt]")
RE_GAP_LEAD_LOWER = re.compile(r"^-+[acgt]")
RE_TRAIL_LOWER = re.compile(r"[acgt]$")
RE_TRAIL_LOWER_GAP = re.compile(r"[acgt]-+$")


class UnionFind:
    """Disjoint-set data structure with path compression and union by rank."""

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.add(x)
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def sha256_file(path: Path) -> Dict[str, Any]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return {"path": str(path), "size_bytes": size, "sha256": h.hexdigest()}


def strip_version(tid: str) -> str:
    return tid.split(".")[0] if "." in tid else tid


def build_paralog_graph(logger: logging.Logger) -> Tuple[UnionFind, Dict[str, str], Dict[str, Any]]:
    """Build Union-Find graph connecting ENSG paralog pairs and ENSG->ENST transcripts."""
    uf = UnionFind()
    enst_to_ensg: Dict[str, str] = {}

    logger.info("Loading ENSG->ENST mapping from %s", ENSG_TO_ENST_PATH)
    ensg_count = 0
    with ENSG_TO_ENST_PATH.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split("\t")
        if header[:2] != ["ensg_id", "enst_id"]:
            raise ValueError(f"Unexpected ensg_to_enst.tsv header: {header}")
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            ensg = strip_version(parts[0].strip())
            enst = strip_version(parts[1].strip())
            if not ensg or not enst:
                continue
            uf.add(ensg)
            uf.add(enst)
            uf.union(ensg, enst)
            enst_to_ensg[enst] = ensg
            ensg_count += 1

    logger.info("Loading paralog pairs from %s", PARALOG_PAIRS_PATH)
    pair_count = 0
    with PARALOG_PAIRS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or "-" not in s:
                continue
            a, b = s.split("-", 1)
            a = strip_version(a.strip())
            b = strip_version(b.strip())
            if a and b:
                uf.union(a, b)
                pair_count += 1

    stats = {
        "ensg_to_enst_rows": ensg_count,
        "unique_mapped_enst": len(enst_to_ensg),
        "paralog_pair_edges": pair_count,
    }
    logger.info("Paralog graph built: %s", stats)
    return uf, enst_to_ensg, stats


def map_transcript_to_component(tid: str, uf: UnionFind, enst_to_ensg: Dict[str, str]) -> Tuple[str, bool]:
    clean = strip_version(str(tid).strip())
    if clean in enst_to_ensg:
        return f"FAM::{uf.find(clean)}", True
    return f"SINGLETON::{clean}", False


def compute_overlap_metrics(
    train_name: str,
    eval_name: str,
    train_data: Dict[str, Any],
    eval_data: Dict[str, Any],
    uf: UnionFind,
    enst_to_ensg: Dict[str, str],
) -> Dict[str, Any]:
    tr_pos = train_data["pos_tids"]
    tr_neg = train_data["neg_tids"]
    tr_all = train_data["all_tids"]
    ev_pos = eval_data["pos_tids"]
    ev_neg = eval_data["neg_tids"]
    ev_all = eval_data["all_tids"]

    tid_pos_pos = len(tr_pos & ev_pos)
    tid_neg_neg = len(tr_neg & ev_neg)
    tid_pos_tr_neg_ev = len(tr_pos & ev_neg)
    tid_neg_tr_pos_ev = len(tr_neg & ev_pos)
    tid_any_set = tr_all & ev_all
    tid_any = len(tid_any_set)

    # Family-level
    tr_fams = {map_transcript_to_component(t, uf, enst_to_ensg)[0] for t in tr_all}
    ev_tid_to_fam = {t: map_transcript_to_component(t, uf, enst_to_ensg)[0] for t in ev_all}
    ev_fams = set(ev_tid_to_fam.values())
    shared_fams = tr_fams & ev_fams

    ev_tids_leaked_by_fam = {t for t, f in ev_tid_to_fam.items() if f in tr_fams}
    newly_leaked_tids = ev_tids_leaked_by_fam - tid_any_set

    # Model-level leakage (gene_model_id for curated; (tid, sp, label) for validation)
    ev_models = eval_data["model_tid_list"]
    n_ev_models = len(ev_models)
    models_leaked_tid = sum(1 for t in ev_models if t in tr_all)
    models_leaked_fam = sum(1 for t in ev_models if ev_tid_to_fam[t] in tr_fams)

    # Exact gene_model_id overlap if both have it
    model_id_overlap = None
    if train_data.get("model_ids") is not None and eval_data.get("model_ids") is not None:
        model_id_overlap = len(train_data["model_ids"] & eval_data["model_ids"])

    return {
        "train": train_name,
        "eval": eval_name,
        "train_unique_transcripts": len(tr_all),
        "eval_unique_transcripts": len(ev_all),
        "eval_models": n_ev_models,
        "exact_gene_model_id_overlap": model_id_overlap,
        "transcript_overlap": {
            "any_label": tid_any,
            "any_label_pct_of_eval_tids": round(100.0 * tid_any / max(len(ev_all), 1), 2),
            "pos_train_pos_eval": tid_pos_pos,
            "neg_train_neg_eval": tid_neg_neg,
            "pos_train_neg_eval_cross": tid_pos_tr_neg_ev,
            "neg_train_pos_eval_cross": tid_neg_tr_pos_ev,
            "eval_models_leaked_by_tid": models_leaked_tid,
            "eval_models_leaked_by_tid_pct": round(100.0 * models_leaked_tid / max(n_ev_models, 1), 2),
        },
        "family_overlap": {
            "train_unique_families": len(tr_fams),
            "eval_unique_families": len(ev_fams),
            "shared_families": len(shared_fams),
            "eval_tids_leaked_by_family": len(ev_tids_leaked_by_fam),
            "eval_tids_leaked_by_family_pct": round(100.0 * len(ev_tids_leaked_by_fam) / max(len(ev_all), 1), 2),
            "newly_leaked_tids_beyond_exact_tid": len(newly_leaked_tids),
            "eval_models_leaked_by_family": models_leaked_fam,
            "eval_models_leaked_by_family_pct": round(100.0 * models_leaked_fam / max(n_ev_models, 1), 2),
        },
    }


def _classify_lowercase(seq: str) -> Tuple[bool, bool, bool, bool, bool]:
    """Return (has_any, lead, gap_then_lead, trail_or_trail_gap, internal_only)."""
    has_any = bool(RE_ANY_LOWER.search(seq))
    if not has_any:
        return False, False, False, False, False
    lead = bool(RE_LEAD_LOWER.search(seq))
    gap_lead = bool(RE_GAP_LEAD_LOWER.search(seq))
    trail = bool(RE_TRAIL_LOWER.search(seq) or RE_TRAIL_LOWER_GAP.search(seq))
    internal_only = not (lead or gap_lead or trail)
    return True, lead, gap_lead, trail, internal_only


def _exon_identity(r_seq: str, q_seq: str) -> Tuple[int, float]:
    """Compute aligned ACGT positions and nucleotide identity fraction."""
    aligned = 0
    matches = 0
    for a, b in zip(r_seq.upper(), q_seq.upper()):
        if a in "ACGT" and b in "ACGT":
            aligned += 1
            if a == b:
                matches += 1
    if aligned == 0:
        return 0, 0.0
    return aligned, matches / aligned


def audit_dataset_integrity(
    name: str,
    path: Path,
    has_gene_model_id: bool,
    logger: logging.Logger,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Audit leakage-relevant IDs AND alignment/curation integrity for one CSV.
    Returns (split_summary, integrity_metrics).
    """
    logger.info("Auditing dataset %s (%s)", name, path)
    df = pd.read_csv(
        path,
        dtype={
            "transcript_id": str,
            "species": str,
            "ref_seq": str,
            "query_seq": str,
        },
        keep_default_na=False,
    )
    n_rows = len(df)
    if has_gene_model_id:
        df["gene_model_id"] = df["gene_model_id"].astype(str)
    df["exon_num_int"] = pd.to_numeric(df["exon_number"], errors="coerce").fillna(-1).astype(int)
    df["label_int"] = pd.to_numeric(df["label"], errors="coerce").fillna(-1).astype(int)

    # ID sets for leakage
    pos_tids = set(df.loc[df["label_int"] == 1, "transcript_id"])
    neg_tids = set(df.loc[df["label_int"] == 0, "transcript_id"])
    all_tids = set(df["transcript_id"])

    if has_gene_model_id:
        model_first = df.drop_duplicates("gene_model_id")
        model_ids = set(model_first["gene_model_id"])
        model_tid_list = model_first["transcript_id"].tolist()
        model_species = sorted(model_first["species"].unique().tolist())
        model_outgroup = set(
            model_first.loc[model_first["species"].isin(["sarHar1", "monDom5", "ornAna1", "ornAna2"]), "transcript_id"]
        )
        model_neg = set(model_first.loc[model_first["label_int"] == 0, "transcript_id"])
    else:
        model_first = df.drop_duplicates(["transcript_id", "species", "label_int"])
        model_ids = None
        model_tid_list = model_first["transcript_id"].tolist()
        model_species = sorted(model_first["species"].unique().tolist())
        model_outgroup = set()
        model_neg = set(model_first.loc[model_first["label_int"] == 0, "transcript_id"])

    split_summary = {
        "pos_tids": pos_tids,
        "neg_tids": neg_tids,
        "all_tids": all_tids,
        "model_ids": model_ids,
        "model_tid_list": model_tid_list,
        "species": model_species,
        "outgroup_tids": model_outgroup,
        "neg_model_tids": model_neg,
    }

    # Row-level sequence checks (fast array zip)
    ref_arr = df["ref_seq"].tolist()
    qry_arr = df["query_seq"].tolist()
    lbl_arr = df["label_int"].tolist()
    exon_arr = df["exon_num_int"].tolist()
    tid_arr = df["transcript_id"].tolist()
    sp_arr = df["species"].tolist()
    gmid_arr = df["gene_model_id"].tolist() if has_gene_model_id else [
        f"{t}_{s}_{l}" for t, s, l in zip(tid_arr, sp_arr, lbl_arr)
    ]

    blank_or_nan = 0
    len_mismatch = 0
    ws_pad = 0

    ref_has_lower = 0
    ref_lead_lower = 0
    ref_gap_lead_lower = 0
    ref_trail_lower = 0
    ref_internal_lower = 0

    qry_has_lower = 0
    qry_lead_lower = 0
    qry_gap_lead_lower = 0
    qry_trail_lower = 0
    qry_internal_lower = 0

    ref_mod3_nonzero_all = 0
    ref_mod3_nonzero_no_lower = 0
    qry_mod3_nonzero_non_del = 0
    qry_mod3_nonzero_non_del_no_lower = 0

    pure_del_rows = 0
    pure_del_ortho = 0
    pure_del_para = 0

    # Per-model accumulators
    model_exons: Dict[str, List[Tuple[int, str, str, int, bool]]] = defaultdict(list)
    model_meta: Dict[str, Tuple[str, str, int]] = {}

    for gmid, tid, sp, exn, r, q, lbl in zip(gmid_arr, tid_arr, sp_arr, exon_arr, ref_arr, qry_arr, lbl_arr):
        if r != r.strip() or q != q.strip():
            ws_pad += 1
        rs = r.strip()
        qs = q.strip()
        if not rs or not qs:
            blank_or_nan += 1
            continue
        if len(rs) != len(qs):
            len_mismatch += 1

        is_del = all(c == "-" for c in qs)
        if is_del:
            pure_del_rows += 1
            if lbl == 1:
                pure_del_ortho += 1
            elif lbl == 0:
                pure_del_para += 1

        r_any, r_l, r_gl, r_t, r_i = _classify_lowercase(rs)
        if r_any:
            ref_has_lower += 1
            ref_lead_lower += int(r_l)
            ref_gap_lead_lower += int(r_gl)
            ref_trail_lower += int(r_t)
            ref_internal_lower += int(r_i)

        q_any, q_l, q_gl, q_t, q_i = _classify_lowercase(qs)
        if q_any:
            qry_has_lower += 1
            qry_lead_lower += int(q_l)
            qry_gap_lead_lower += int(q_gl)
            qry_trail_lower += int(q_t)
            qry_internal_lower += int(q_i)

        r_ungap = rs.replace("-", "")
        q_ungap = qs.replace("-", "")
        if len(r_ungap) % 3 != 0:
            ref_mod3_nonzero_all += 1
            if not r_any:
                ref_mod3_nonzero_no_lower += 1
        if not is_del and len(q_ungap) % 3 != 0:
            qry_mod3_nonzero_non_del += 1
            if not q_any:
                qry_mod3_nonzero_non_del_no_lower += 1

        model_exons[gmid].append((exn, rs, qs, lbl, is_del))
        if gmid not in model_meta:
            model_meta[gmid] = (tid, sp, lbl)

    # Model-level checks (deletions position, frame, identity jumps, non-contiguous exons)
    del_pos_counts = {"single_exon": 0, "first_exon": 0, "last_exon": 0, "internal_exon": 0}
    baseline_pos_counts = {"single_exon": 0, "first_exon": 0, "last_exon": 0, "internal_exon": 0}

    model_ref_mod3_nonzero = 0
    model_qry_mod3_nonzero = 0
    models_with_dup_exons = 0
    models_with_skipped_exons = 0
    models_with_id_jump_35 = 0
    models_with_id_jump_35_ortho = 0
    models_with_id_jump_35_para = 0

    group_models: Dict[Tuple[str, str, int], List[str]] = defaultdict(list)
    model_exon_sets: Dict[str, Set[int]] = {}
    model_exon_counts: Dict[str, int] = {}
    model_has_jump: Dict[str, bool] = {}

    for gmid, ex_list in model_exons.items():
        tid, sp, lbl = model_meta[gmid]
        group_models[(tid, sp, lbl)].append(gmid)

        ex_sorted = sorted(ex_list, key=lambda x: x[0])
        ex_nums = [x[0] for x in ex_sorted]
        ex_set = set(ex_nums)
        model_exon_sets[gmid] = ex_set
        model_exon_counts[gmid] = len(ex_sorted)

        if len(ex_set) != len(ex_nums):
            models_with_dup_exons += 1

        if len(ex_set) > 1:
            unique_sorted = sorted(ex_set)
            expected_span = unique_sorted[-1] - unique_sorted[0] + 1
            if expected_span != len(unique_sorted):
                models_with_skipped_exons += 1

        min_ex = min(ex_nums)
        max_ex = max(ex_nums)
        n_ex = len(ex_sorted)

        r_concat_len = 0
        q_concat_len = 0
        prev_id: Optional[float] = None
        has_jump = False

        for exn, rs, qs, _, is_del in ex_sorted:
            r_concat_len += len(rs.replace("-", ""))
            if not is_del:
                q_concat_len += len(qs.replace("-", ""))
            if n_ex == 1:
                pos_key = "single_exon"
            elif exn == min_ex:
                pos_key = "first_exon"
            elif exn == max_ex:
                pos_key = "last_exon"
            else:
                pos_key = "internal_exon"

            baseline_pos_counts[pos_key] += 1
            if is_del:
                del_pos_counts[pos_key] += 1

            if not is_del:
                aln_len, ident = _exon_identity(rs, qs)
                if aln_len >= 30:
                    if prev_id is not None and abs(ident - prev_id) >= 0.35:
                        has_jump = True
                    prev_id = ident

        if r_concat_len % 3 != 0:
            model_ref_mod3_nonzero += 1
        if q_concat_len % 3 != 0:
            model_qry_mod3_nonzero += 1

        model_has_jump[gmid] = has_jump
        if has_jump:
            models_with_id_jump_35 += 1
            if lbl == 1:
                models_with_id_jump_35_ortho += 1
            elif lbl == 0:
                models_with_id_jump_35_para += 1

    # Multi-copy (transcript_id, species, label) group checks
    multicopy_groups = 0
    multicopy_groups_ortho = 0
    multicopy_groups_para = 0
    multicopy_models_total = 0
    multicopy_unequal_exon_counts = 0
    multicopy_nonidentical_exon_sets = 0
    multicopy_models_with_id_jump = 0

    for (tid, sp, lbl), gmids in group_models.items():
        if len(gmids) > 1:
            multicopy_groups += 1
            if lbl == 1:
                multicopy_groups_ortho += 1
            elif lbl == 0:
                multicopy_groups_para += 1
            multicopy_models_total += len(gmids)
            cnts = {model_exon_counts[g] for g in gmids}
            if len(cnts) > 1:
                multicopy_unequal_exon_counts += 1
            first_set = model_exon_sets[gmids[0]]
            if any(model_exon_sets[g] != first_set for g in gmids[1:]):
                multicopy_nonidentical_exon_sets += 1
            multicopy_models_with_id_jump += sum(1 for g in gmids if model_has_jump[g])

    # Terminal vs internal enrichment
    multi_del_total = del_pos_counts["first_exon"] + del_pos_counts["last_exon"] + del_pos_counts["internal_exon"]
    multi_base_total = baseline_pos_counts["first_exon"] + baseline_pos_counts["last_exon"] + baseline_pos_counts["internal_exon"]
    del_term_pct = round(
        100.0 * (del_pos_counts["first_exon"] + del_pos_counts["last_exon"]) / max(multi_del_total, 1), 2
    )
    base_term_pct = round(
        100.0 * (baseline_pos_counts["first_exon"] + baseline_pos_counts["last_exon"]) / max(multi_base_total, 1), 2
    )
    term_enrichment = round(del_term_pct / max(base_term_pct, 1e-9), 2) if multi_del_total > 0 else 0.0

    metrics = {
        "dataset": name,
        "total_rows": n_rows,
        "total_models": len(model_exons),
        "ortho_models": sum(1 for _, _, l in model_meta.values() if l == 1),
        "para_models": sum(1 for _, _, l in model_meta.values() if l == 0),
        "sequence_anomalies": {
            "blank_or_nan_rows": blank_or_nan,
            "len_ref_ne_query_rows": len_mismatch,
            "leading_trailing_whitespace_rows": ws_pad,
        },
        "phase_strip_and_frame": {
            "ref_any_lowercase_rows": ref_has_lower,
            "ref_leading_lowercase_rows": ref_lead_lower,
            "ref_gap_then_leading_lowercase_rows": ref_gap_lead_lower,
            "ref_trailing_lowercase_rows": ref_trail_lower,
            "ref_internal_only_lowercase_rows": ref_internal_lower,
            "qry_any_lowercase_rows": qry_has_lower,
            "qry_leading_lowercase_rows": qry_lead_lower,
            "qry_gap_then_leading_lowercase_rows": qry_gap_lead_lower,
            "qry_trailing_lowercase_rows": qry_trail_lower,
            "qry_internal_only_lowercase_rows": qry_internal_lower,
            "ref_exon_len_mod3_nonzero_all": ref_mod3_nonzero_all,
            "ref_exon_len_mod3_nonzero_no_lower": ref_mod3_nonzero_no_lower,
            "qry_exon_len_mod3_nonzero_non_del": qry_mod3_nonzero_non_del,
            "qry_exon_len_mod3_nonzero_non_del_no_lower": qry_mod3_nonzero_non_del_no_lower,
            "model_concat_ref_mod3_nonzero": model_ref_mod3_nonzero,
            "model_concat_qry_mod3_nonzero": model_qry_mod3_nonzero,
        },
        "chimera_and_multicopy": {
            "multicopy_groups_total": multicopy_groups,
            "multicopy_groups_ortho": multicopy_groups_ortho,
            "multicopy_groups_para": multicopy_groups_para,
            "multicopy_models_total": multicopy_models_total,
            "multicopy_unequal_exon_counts": multicopy_unequal_exon_counts,
            "multicopy_nonidentical_exon_sets": multicopy_nonidentical_exon_sets,
            "multicopy_models_with_id_jump_ge_035": multicopy_models_with_id_jump,
            "models_with_duplicate_exon_numbers": models_with_dup_exons,
            "models_with_skipped_internal_exon_numbers": models_with_skipped_exons,
            "models_with_id_jump_ge_035_total": models_with_id_jump_35,
            "models_with_id_jump_ge_035_ortho": models_with_id_jump_35_ortho,
            "models_with_id_jump_ge_035_para": models_with_id_jump_35_para,
        },
        "deletions_preserved": {
            "total_pure_del_exons": pure_del_rows,
            "ortho_pure_del_exons": pure_del_ortho,
            "para_pure_del_exons": pure_del_para,
            "by_position": del_pos_counts,
            "baseline_by_position": baseline_pos_counts,
            "multi_exon_terminal_del_pct": del_term_pct,
            "multi_exon_baseline_terminal_pct": base_term_pct,
            "terminal_enrichment_ratio": term_enrichment,
        },
    }
    return split_summary, metrics


def build_disjoint_splits_manifest(
    curated_summaries: Dict[str, Dict[str, Any]],
    val_summaries: Dict[str, Dict[str, Any]],
    uf: UnionFind,
    enst_to_ensg: Dict[str, str],
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Build strictly gene-family-disjoint train/val/test splits for V13 and V12 re-scoring."""
    rng = np.random.default_rng(SEED)

    all_curated_tids: Set[str] = set()
    outgroup_tids: Set[str] = set()
    neg_tids: Set[str] = set()
    for s in curated_summaries.values():
        all_curated_tids |= s["all_tids"]
        outgroup_tids |= s["outgroup_tids"]
        neg_tids |= s["neg_model_tids"]

    val_all_tids: Set[str] = set()
    for s in val_summaries.values():
        val_all_tids |= s["all_tids"]

    comp_to_tids: Dict[str, Set[str]] = defaultdict(set)
    mapped_count = 0
    for t in sorted(all_curated_tids):
        comp, is_mapped = map_transcript_to_component(t, uf, enst_to_ensg)
        comp_to_tids[comp].add(t)
        if is_mapped:
            mapped_count += 1

    val_comps: Set[str] = set()
    for t in val_all_tids:
        comp, _ = map_transcript_to_component(t, uf, enst_to_ensg)
        val_comps.add(comp)

    def stratified_split(comp_list: List[str]) -> Tuple[List[str], List[str], List[str]]:
        strata: Dict[Tuple[int, int, str], List[str]] = defaultdict(list)
        for c in sorted(comp_list):
            tids = comp_to_tids[c]
            has_out = int(bool(tids & outgroup_tids))
            has_neg = int(bool(tids & neg_tids))
            sz = "1" if len(tids) == 1 else ("2-4" if len(tids) <= 4 else "5+")
            strata[(has_out, has_neg, sz)].append(c)

        tr_c, va_c, te_c = [], [], []
        for _, comps in sorted(strata.items()):
            arr = np.array(comps, dtype=object)
            rng.shuffle(arr)
            n = len(arr)
            n_tr = int(round(0.75 * n))
            n_va = int(round(0.10 * n))
            if n >= 3 and n_va == 0:
                n_va = 1
            if n_tr + n_va >= n and n >= 2:
                n_tr = max(1, n - n_va - 1)
            tr_c.extend(arr[:n_tr].tolist())
            va_c.extend(arr[n_tr : n_tr + n_va].tolist())
            te_c.extend(arr[n_tr + n_va :].tolist())
        return sorted(tr_c), sorted(va_c), sorted(te_c)

    all_comps = sorted(comp_to_tids.keys())
    tr_c, va_c, te_c = stratified_split(all_comps)

    # Check disjointness
    assert set(tr_c).isdisjoint(va_c)
    assert set(tr_c).isdisjoint(te_c)
    assert set(va_c).isdisjoint(te_c)

    def comps_to_tids(comps: Iterable[str]) -> List[str]:
        out: Set[str] = set()
        for c in comps:
            out |= comp_to_tids[c]
        return sorted(out)

    tr_tids, va_tids, te_tids = comps_to_tids(tr_c), comps_to_tids(va_c), comps_to_tids(te_c)
    assert set(tr_tids).isdisjoint(va_tids)
    assert set(tr_tids).isdisjoint(te_tids)
    assert set(va_tids).isdisjoint(te_tids)

    # Ensembl-clean split: exclude any component present in 6-species validation from train/val
    non_val_comps = [c for c in all_comps if c not in val_comps]
    tr_ec, va_ec, te_ec = stratified_split(non_val_comps)
    # Also include curated components that overlap val_comps into test_ec only (never train/val)
    overlap_curated_val_comps = sorted(set(all_comps) & val_comps)
    te_ec = sorted(set(te_ec) | set(overlap_curated_val_comps))
    assert set(tr_ec).isdisjoint(va_ec)
    assert set(tr_ec).isdisjoint(te_ec)
    assert set(va_ec).isdisjoint(te_ec)
    assert set(tr_ec).isdisjoint(val_comps)
    assert set(va_ec).isdisjoint(val_comps)

    tr_ec_tids, va_ec_tids, te_ec_tids = comps_to_tids(tr_ec), comps_to_tids(va_ec), comps_to_tids(te_ec)

    # V12 train union families for scoring existing V12 eval sets on strictly disjoint subsets
    v12_train_tids = curated_summaries["train_curated"]["all_tids"] | curated_summaries["train_non_placental_v3"]["all_tids"]
    v12_train_comps = {map_transcript_to_component(t, uf, enst_to_ensg)[0] for t in v12_train_tids}

    v12_disjoint_eval: Dict[str, Any] = {}
    eval_pool: Dict[str, Dict[str, Any]] = {
        "test_curated": curated_summaries["test_curated"],
        "test_non_placental_v3": curated_summaries["test_non_placental_v3"],
    }
    for sp, s in val_summaries.items():
        eval_pool[f"ensembl_{sp}"] = s

    for ename, esum in eval_pool.items():
        disjoint_tids = sorted(
            t for t in esum["all_tids"] if map_transcript_to_component(t, uf, enst_to_ensg)[0] not in v12_train_comps
        )
        v12_disjoint_eval[ename] = {
            "total_transcripts": len(esum["all_tids"]),
            "disjoint_transcripts_count": len(disjoint_tids),
            "disjoint_transcripts_pct": round(100.0 * len(disjoint_tids) / max(len(esum["all_tids"]), 1), 2),
            "disjoint_transcripts": disjoint_tids,
        }

    multigene_comps = sum(1 for tids in comp_to_tids.values() if len(tids) > 1)
    logger.info(
        "Disjoint split built: %d curated transcripts (%d mapped to ENSG, %.1f%%) -> %d components (%d multi-transcript)",
        len(all_curated_tids),
        mapped_count,
        100.0 * mapped_count / max(len(all_curated_tids), 1),
        len(all_comps),
        multigene_comps,
    )

    return {
        "seed": SEED,
        "curated_transcript_mapping": {
            "total_unique_transcripts": len(all_curated_tids),
            "mapped_to_ensg": mapped_count,
            "mapped_pct": round(100.0 * mapped_count / max(len(all_curated_tids), 1), 2),
            "total_components": len(all_comps),
            "multi_transcript_components": multigene_comps,
            "singleton_components": len(all_comps) - multigene_comps,
            "curated_components_overlapping_ensembl_val": len(overlap_curated_val_comps),
        },
        "v13_disjoint_curated_split": {
            "counts": {
                "train_components": len(tr_c),
                "val_components": len(va_c),
                "test_components": len(te_c),
                "train_transcripts": len(tr_tids),
                "val_transcripts": len(va_tids),
                "test_transcripts": len(te_tids),
            },
            "train_components": tr_c,
            "val_components": va_c,
            "test_components": te_c,
            "train_transcripts": tr_tids,
            "val_transcripts": va_tids,
            "test_transcripts": te_tids,
        },
        "v13_disjoint_ensembl_clean_split": {
            "counts": {
                "train_components": len(tr_ec),
                "val_components": len(va_ec),
                "test_components": len(te_ec),
                "train_transcripts": len(tr_ec_tids),
                "val_transcripts": len(va_ec_tids),
                "test_transcripts": len(te_ec_tids),
            },
            "train_components": tr_ec,
            "val_components": va_ec,
            "test_components": te_ec,
            "train_transcripts": tr_ec_tids,
            "val_transcripts": va_ec_tids,
            "test_transcripts": te_ec_tids,
        },
        "v12_existing_eval_disjoint_subsets": v12_disjoint_eval,
    }


def order_to_clade(order_name: str) -> str:
    if order_name == "Monotremata":
        return "Monotremes"
    if order_name == "Marsupialia":
        return "Marsupials"
    if order_name in ("Afrotheria", "Xenarthra"):
        return "Afrotheria/Xenarthra"
    if order_name == "Eulipotyphla":
        return "Eulipotyphla"
    return "Core Placentals"


def audit_skin_screen(
    curated_summaries: Dict[str, Dict[str, Any]],
    uf: UnionFind,
    enst_to_ensg: Dict[str, str],
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Audit the 3,216-sequence 94-mammal V12 skin orthology screen."""
    logger.info("Auditing skin screen files...")
    scores_df = pd.read_csv(SKIN_SCORES_PATH, sep="\t", dtype={"prior_sequence_caution": str}, keep_default_na=False)
    retained_df = pd.read_csv(SKIN_RETAINED_FLAGS_PATH, sep="\t", keep_default_na=False)
    flagged_rev_df = pd.read_csv(SKIN_FLAGGED_REVIEW_PATH, sep="\t", keep_default_na=False)
    per_sp_df = pd.read_csv(SKIN_PER_SPECIES_PATH, sep="\t", keep_default_na=False)

    # Build species -> order -> clade mapping
    sp_order_map = dict(zip(per_sp_df["assembly"], per_sp_df["order"]))
    missing_sp = sorted(set(scores_df["species"]) - set(sp_order_map.keys()))
    if missing_sp:
        raise ValueError(f"Unmapped species in sequence_scores.tsv: {missing_sp}")

    scores_df["order"] = scores_df["species"].map(sp_order_map)
    scores_df["clade"] = scores_df["order"].map(order_to_clade)
    scores_df["score_flagged"] = (scores_df["projection_below_cutoff"].astype(str) == "True") | (
        scores_df["fit_below_cutoff"].astype(str) == "True"
    )
    scores_df["review_bool"] = scores_df["review"].astype(str) == "True"
    scores_df["has_prior_caution"] = scores_df["prior_sequence_caution"].str.strip() != ""

    # Join retained_sequence_review_flags and flagged_projection_review
    ret_actions = dict(
        zip(
            zip(retained_df["case_id"], retained_df["species"]),
            retained_df["modified_input_action"],
        )
    )
    panel_ranks = dict(
        zip(
            zip(flagged_rev_df["case_id"], flagged_rev_df["species"]),
            pd.to_numeric(flagged_rev_df["rank_of_intended_in_panel"], errors="coerce"),
        )
    )
    top3_map = dict(
        zip(
            zip(flagged_rev_df["case_id"], flagged_rev_df["species"]),
            flagged_rev_df["top_three_human_panel_proteins"],
        )
    )

    # Known sensitivity exclusions from CLAIM_AUDIT.md / retained_sequence_review_flags.tsv
    # Note: KRT28 5 cetaceans + AWAT2 HLbosInd1 were excluded from sensitivity / flagged_projection_review
    # and did not appear in retained_sequence_review_flags.tsv (only 17 rows).
    def classify_flag(row: pd.Series) -> str:
        if not row["review_bool"]:
            return "unflagged"
        key = (row["case_id"], row["species"])
        if not row["score_flagged"] and row["has_prior_caution"]:
            return "prior_caution_only_not_score_flagged"
        action = ret_actions.get(key, "")
        if action == "Excluded from sensitivity input" or key not in ret_actions:
            # Check if it was excluded in sensitivity (KRT28 cetaceans, AWAT2 HLbosInd1, CRCT1 monDom5)
            return "v12_score_flagged_excluded_or_paralog"
        return "v12_score_flagged_false_alarm_retained"

    scores_df["flag_category"] = scores_df.apply(classify_flag, axis=1)

    clade_order = ["Monotremes", "Marsupials", "Afrotheria/Xenarthra", "Eulipotyphla", "Core Placentals"]
    clade_breakdown: Dict[str, Any] = {}
    for clade in clade_order:
        sub = scores_df[scores_df["clade"] == clade]
        n_tot = len(sub)
        n_score_flag = int(sub["score_flagged"].sum())
        n_rev = int(sub["review_bool"].sum())
        n_fa = int((sub["flag_category"] == "v12_score_flagged_false_alarm_retained").sum())
        n_catch = int((sub["flag_category"] == "v12_score_flagged_excluded_or_paralog").sum())
        n_prior = int((sub["flag_category"] == "prior_caution_only_not_score_flagged").sum())
        clade_breakdown[clade] = {
            "records": n_tot,
            "unique_species": int(sub["species"].nunique()),
            "expert_counts": sub["expert"].value_counts().to_dict(),
            "mean_projection_score": round(float(sub["projection_score"].mean()), 4),
            "median_projection_score": round(float(sub["projection_score"].median()), 4),
            "mean_projection_K2P": round(float(sub["projection_K2P"].mean()), 4),
            "v12_score_flagged": n_score_flag,
            "v12_score_flagged_pct": round(100.0 * n_score_flag / max(n_tot, 1), 2),
            "review_flagged_total": n_rev,
            "review_flagged_pct": round(100.0 * n_rev / max(n_tot, 1), 2),
            "false_alarm_retained_count": n_fa,
            "false_alarm_retained_pct": round(100.0 * n_fa / max(n_tot, 1), 2),
            "score_catch_or_excluded_count": n_catch,
            "prior_caution_only_count": n_prior,
        }

    # Detailed list of all 24 flagged records
    flagged_records = []
    for _, r in scores_df[scores_df["review_bool"]].iterrows():
        key = (r["case_id"], r["species"])
        flagged_records.append(
            {
                "case_id": r["case_id"],
                "species": r["species"],
                "common_name": r["common_name"],
                "clade": r["clade"],
                "role": r["role"],
                "expert": r["expert"],
                "cutoff": float(r["cutoff"]),
                "projection_score": round(float(r["projection_score"]), 4),
                "fit_score": round(float(r["fit_score"]), 4),
                "projection_K2P": round(float(r["projection_K2P"]), 4),
                "score_flagged": bool(r["score_flagged"]),
                "flag_category": r["flag_category"],
                "panel_rank": None if pd.isna(panel_ranks.get(key)) else int(panel_ranks.get(key)),
                "top_three_panel": top3_map.get(key, ""),
                "retained_action": ret_actions.get(key, "Excluded (not in retained flags)"),
            }
        )

    # Known missed paralog contaminants & key case checks
    key_cases_summary = {}
    for gene_name in ["ALOX12B", "AWAT2", "PLA2G2F", "LGALS7", "KLK7", "SERPINB7", "POF1B", "CRCT1", "KRT28"]:
        gsub = scores_df[scores_df["gene"] == gene_name]
        key_cases_summary[gene_name] = {
            "present_in_3216": len(gsub) > 0,
            "records": len(gsub),
            "cases": sorted(gsub["case_id"].unique().tolist()),
            "review_flags": int(gsub["review_bool"].sum()),
            "score_flags": int(gsub["score_flagged"].sum()),
            "min_projection_score": round(float(gsub["projection_score"].min()), 4) if len(gsub) else None,
            "median_projection_score": round(float(gsub["projection_score"].median()), 4) if len(gsub) else None,
        }

    # Clean controls in per_species.tsv (GPAM, GPAT4, LPIN1)
    sebum_controls = {}
    for g in ["GPAM", "GPAT4", "LPIN1"]:
        sub = per_sp_df[per_sp_df["gene"] == g]
        sebum_controls[g] = {
            "rows": len(sub),
            "projection_scored": int((sub["projection_scored"].astype(str) == "True").sum()),
            "fit_scored": int((sub["fit_scored"].astype(str) == "True").sum()),
            "projection_below_cutoff": int((sub["projection_below_cutoff"].astype(str) == "True").sum()),
            "fit_below_cutoff": int((sub["fit_below_cutoff"].astype(str) == "True").sum()),
            "orthology_screen_counts": sub["orthology_screen"].value_counts().to_dict(),
        }

    # Training overlap of the 38 skin genes
    skin_tids = set(scores_df["transcript"].unique())
    skin_fams = {map_transcript_to_component(t, uf, enst_to_ensg)[0] for t in skin_tids}
    pl_tr_tids = curated_summaries["train_curated"]["all_tids"]
    np_tr_tids = curated_summaries["train_non_placental_v3"]["all_tids"]
    pl_tr_fams = {map_transcript_to_component(t, uf, enst_to_ensg)[0] for t in pl_tr_tids}
    np_tr_fams = {map_transcript_to_component(t, uf, enst_to_ensg)[0] for t in np_tr_tids}

    return {
        "headline": {
            "total_records": len(scores_df),
            "foreground_records": int((scores_df["role"] == "Foreground").sum()),
            "background_records": int((scores_df["role"] == "Background").sum()),
            "unique_cases": int(scores_df["case_id"].nunique()),
            "unique_genes": int(scores_df["gene"].nunique()),
            "unique_species": int(scores_df["species"].nunique()),
            "distinct_transcript_species_pairs": int(len(scores_df.drop_duplicates(["transcript", "species"]))),
            "total_review_flagged": int(scores_df["review_bool"].sum()),
            "total_v12_score_flagged": int(scores_df["score_flagged"].sum()),
            "total_prior_caution_only": int((scores_df["flag_category"] == "prior_caution_only_not_score_flagged").sum()),
            "total_false_alarms_retained": int((scores_df["flag_category"] == "v12_score_flagged_false_alarm_retained").sum()),
            "total_score_catches_excluded": int((scores_df["flag_category"] == "v12_score_flagged_excluded_or_paralog").sum()),
        },
        "clade_breakdown": clade_breakdown,
        "flagged_records": flagged_records,
        "key_cases": key_cases_summary,
        "sebum_controls_per_species": sebum_controls,
        "skin_training_overlap": {
            "skin_unique_transcripts": len(skin_tids),
            "exact_tid_in_train_curated": len(skin_tids & pl_tr_tids),
            "exact_tid_in_train_non_placental_v3": len(skin_tids & np_tr_tids),
            "family_in_train_curated": sum(1 for t in skin_tids if map_transcript_to_component(t, uf, enst_to_ensg)[0] in pl_tr_fams),
            "family_in_train_non_placental_v3": sum(1 for t in skin_tids if map_transcript_to_component(t, uf, enst_to_ensg)[0] in np_tr_fams),
        },
    }


def write_markdown_report(metrics: Dict[str, Any], manifest: Dict[str, Any], out_path: Path) -> None:
    lines: List[str] = []
    lines.append("# Phase 0 Forensic Audit Report: Existing Data, Curation Integrity & V12 Skin Screen\n")
    lines.append(f"- **Generated (UTC):** {metrics['timestamp_utc']}")
    lines.append(f"- **Random Seed:** `{SEED}`")
    lines.append("- **Isolation Status:** All existing V12/training/validation/skin directories treated strictly read-only.\n")

    lines.append("## 1. Train / Test / Validation Leakage Audit\n")
    lines.append("| Train Split | Eval Split | Eval Transcripts | Eval Models | Exact TID Overlap (%) | Models Leaked by TID (%) | Shared Families | Eval TIDs Leaked by Family (%) | New TIDs Leaked via Family | Models Leaked by Family (%) | Cross-Label TID Overlap (Pos->Neg / Neg->Pos) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in metrics["leakage_audit"]:
        to = row["transcript_overlap"]
        fo = row["family_overlap"]
        lines.append(
            f"| {row['train']} | {row['eval']} | {row['eval_unique_transcripts']:,} | {row['eval_models']:,} "
            f"| {to['any_label']:,} ({to['any_label_pct_of_eval_tids']}%) "
            f"| {to['eval_models_leaked_by_tid']:,} ({to['eval_models_leaked_by_tid_pct']}%) "
            f"| {fo['shared_families']:,} "
            f"| {fo['eval_tids_leaked_by_family']:,} ({fo['eval_tids_leaked_by_family_pct']}%) "
            f"| {fo['newly_leaked_tids_beyond_exact_tid']:,} "
            f"| {fo['eval_models_leaked_by_family']:,} ({fo['eval_models_leaked_by_family_pct']}%) "
            f"| {to['pos_train_neg_eval_cross']:,} / {to['neg_train_pos_eval_cross']:,} |"
        )

    lines.append("\n### Proposed Gene-Family-Disjoint Split Sizes (`disjoint_splits_manifest.json`)\n")
    mp = manifest["curated_transcript_mapping"]
    lines.append(
        f"- **Curated Transcripts Mapped to ENSG:** {mp['mapped_to_ensg']:,} / {mp['total_unique_transcripts']:,} ({mp['mapped_pct']}%) "
        f"-> **{mp['total_components']:,}** components ({mp['multi_transcript_components']:,} multi-transcript, {mp['singleton_components']:,} singletons)."
    )
    lines.append(f"- **Curated Components Overlapping 6-Species Ensembl Validation:** {mp['curated_components_overlapping_ensembl_val']:,}\n")
    for sname in ["v13_disjoint_curated_split", "v13_disjoint_ensembl_clean_split"]:
        c = manifest[sname]["counts"]
        lines.append(
            f"- **`{sname}`:** Train={c['train_components']:,} comps ({c['train_transcripts']:,} TIDs) | "
            f"Val={c['val_components']:,} comps ({c['val_transcripts']:,} TIDs) | "
            f"Test={c['test_components']:,} comps ({c['test_transcripts']:,} TIDs)"
        )

    lines.append("\n## 2. Alignment & Curation Integrity Audit\n")
    lines.append("| Dataset | Rows | Models | Multi-Copy Groups | Unequal Exon Cnt | Non-Identical Exon Set | Models w/ ID Jump >=0.35 (Ortho/Para) | Ref Gap+Lower | Qry Gap+Lower | Ref Exon %3!=0 | Qry Exon %3!=0 | Pure `---` Del (Ortho/Para) | Multi-Exon Term Del % (Enrichment) |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|")
    for d in metrics["integrity_audit"]:
        cm = d["chimera_and_multicopy"]
        pf = d["phase_strip_and_frame"]
        dl = d["deletions_preserved"]
        lines.append(
            f"| {d['dataset']} | {d['total_rows']:,} | {d['total_models']:,} "
            f"| {cm['multicopy_groups_total']:,} | {cm['multicopy_unequal_exon_counts']:,} "
            f"| {cm['multicopy_nonidentical_exon_sets']:,} "
            f"| {cm['models_with_id_jump_ge_035_total']:,} ({cm['models_with_id_jump_ge_035_ortho']:,}/{cm['models_with_id_jump_ge_035_para']:,}) "
            f"| {pf['ref_gap_then_leading_lowercase_rows']:,} | {pf['qry_gap_then_leading_lowercase_rows']:,} "
            f"| {pf['ref_exon_len_mod3_nonzero_all']:,} | {pf['qry_exon_len_mod3_nonzero_non_del']:,} "
            f"| {dl['total_pure_del_exons']:,} ({dl['ortho_pure_del_exons']:,}/{dl['para_pure_del_exons']:,}) "
            f"| {dl['multi_exon_terminal_del_pct']}% ({dl['terminal_enrichment_ratio']}x) |"
        )

    lines.append("\n## 3. Real-World 94-Mammal Skin Audit Scorecard (3,216 Sequences)\n")
    sk = metrics["skin_audit"]
    hl = sk["headline"]
    lines.append(
        f"- **Totals:** {hl['total_records']:,} records ({hl['foreground_records']:,} foreground, {hl['background_records']:,} background), "
        f"{hl['unique_cases']} cases, {hl['unique_genes']} genes, {hl['unique_species']} species."
    )
    lines.append(
        f"- **Flags:** {hl['total_review_flagged']} `review=True` ({hl['total_v12_score_flagged']} V12 score-flagged + {hl['total_prior_caution_only']} `prior_sequence_caution`-only): "
        f"{hl['total_score_catches_excluded']} score-flagged excluded/paralog catches, {hl['total_false_alarms_retained']} retained true-ortholog false alarms.\n"
    )
    lines.append("| Clade | Records | Species | Mean Proj Score | Mean K2P | V12 Score-Flagged (%) | Review=True (%) | False Alarms Retained (%) | Score Catches | Prior-Caution Only |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for clade, cb in sk["clade_breakdown"].items():
        lines.append(
            f"| {clade} | {cb['records']:,} | {cb['unique_species']} | {cb['mean_projection_score']:.4f} | {cb['mean_projection_K2P']:.4f} "
            f"| {cb['v12_score_flagged']} ({cb['v12_score_flagged_pct']}%) | {cb['review_flagged_total']} ({cb['review_flagged_pct']}%) "
            f"| {cb['false_alarm_retained_count']} ({cb['false_alarm_retained_pct']}%) | {cb['score_catch_or_excluded_count']} | {cb['prior_caution_only_count']} |"
        )

    lines.append("\n### Key Cases & Clean Controls\n")
    for g, kc in sk["key_cases"].items():
        lines.append(
            f"- **{g}:** present={kc['present_in_3216']}, records={kc['records']}, "
            f"score_flags={kc['score_flags']}, review_flags={kc['review_flags']}, "
            f"min_score={kc['min_projection_score']}, median_score={kc['median_projection_score']}"
        )
    for g, sc in sk["sebum_controls_per_species"].items():
        lines.append(
            f"- **Control `{g}` (`per_species.tsv`):** rows={sc['rows']}, proj_scored={sc['projection_scored']}, "
            f"fit_scored={sc['fit_scored']}, proj_below={sc['projection_below_cutoff']}, fit_below={sc['fit_below_cutoff']}"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "phase0_audit.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger("phase0_audit")
    logger.info("Starting Phase 0 Forensic Audit (SEED=%d)", SEED)

    # 1. Provenance
    provenance: Dict[str, Any] = {}
    all_inputs = (
        list(CURATED_DATASETS.values())
        + [VALIDATION_DIR / f"raw_validation_data_{sp}.csv" for sp in VALIDATION_SPECIES]
        + [
            PARALOG_PAIRS_PATH,
            ENSG_TO_ENST_PATH,
            SKIN_SCORES_PATH,
            SKIN_RETAINED_FLAGS_PATH,
            SKIN_FLAGGED_REVIEW_PATH,
            SKIN_CLAIM_AUDIT_PATH,
            SKIN_PER_SPECIES_PATH,
        ]
    )
    for p in all_inputs:
        if not p.exists():
            raise FileNotFoundError(f"Missing required read-only input: {p}")
        provenance[p.name] = sha256_file(p)

    # 2. Paralog graph
    uf, enst_to_ensg, graph_stats = build_paralog_graph(logger)

    # 3. Integrity & ID extraction for curated + validation datasets
    curated_summaries: Dict[str, Dict[str, Any]] = {}
    val_summaries: Dict[str, Dict[str, Any]] = {}
    integrity_results: List[Dict[str, Any]] = []

    for name, path in CURATED_DATASETS.items():
        ssum, imet = audit_dataset_integrity(name, path, has_gene_model_id=True, logger=logger)
        curated_summaries[name] = ssum
        integrity_results.append(imet)

    for sp in VALIDATION_SPECIES:
        raw_path = VALIDATION_DIR / f"raw_validation_data_{sp}.csv"
        ssum, imet = audit_dataset_integrity(f"val_{sp}", raw_path, has_gene_model_id=False, logger=logger)
        # Compare transcript_id set against .cleaned.csv
        cln_path = VALIDATION_DIR / f"raw_validation_data_{sp}.cleaned.csv"
        if cln_path.exists():
            cln_tids = set(pd.read_csv(cln_path, usecols=["transcript_id"], dtype=str)["transcript_id"])
            imet["cleaned_csv_tid_diff"] = len(ssum["all_tids"] ^ cln_tids)
        val_summaries[sp] = ssum
        integrity_results.append(imet)

    # Build v12_train_union and pooled validation summary
    v12_train_union = {
        "pos_tids": curated_summaries["train_curated"]["pos_tids"] | curated_summaries["train_non_placental_v3"]["pos_tids"],
        "neg_tids": curated_summaries["train_curated"]["neg_tids"] | curated_summaries["train_non_placental_v3"]["neg_tids"],
        "all_tids": curated_summaries["train_curated"]["all_tids"] | curated_summaries["train_non_placental_v3"]["all_tids"],
        "model_ids": curated_summaries["train_curated"]["model_ids"] | curated_summaries["train_non_placental_v3"]["model_ids"],
        "model_tid_list": curated_summaries["train_curated"]["model_tid_list"] + curated_summaries["train_non_placental_v3"]["model_tid_list"],
    }
    val_pooled = {
        "pos_tids": set().union(*(s["pos_tids"] for s in val_summaries.values())),
        "neg_tids": set().union(*(s["neg_tids"] for s in val_summaries.values())),
        "all_tids": set().union(*(s["all_tids"] for s in val_summaries.values())),
        "model_ids": None,
        "model_tid_list": [t for s in val_summaries.values() for t in s["model_tid_list"]],
    }

    # 4. Leakage audit
    leakage_pairs: List[Tuple[str, Dict[str, Any], str, Dict[str, Any]]] = [
        ("train_curated", curated_summaries["train_curated"], "test_curated", curated_summaries["test_curated"]),
        ("train_non_placental_v3", curated_summaries["train_non_placental_v3"], "test_non_placental_v3", curated_summaries["test_non_placental_v3"]),
        ("train_curated", curated_summaries["train_curated"], "test_non_placental_v3", curated_summaries["test_non_placental_v3"]),
        ("train_non_placental_v3", curated_summaries["train_non_placental_v3"], "test_curated", curated_summaries["test_curated"]),
        ("v12_train_union", v12_train_union, "test_curated", curated_summaries["test_curated"]),
        ("v12_train_union", v12_train_union, "test_non_placental_v3", curated_summaries["test_non_placental_v3"]),
        ("v12_train_union", v12_train_union, "ensembl_6sp_pooled", val_pooled),
    ]
    for sp in VALIDATION_SPECIES:
        leakage_pairs.append(("v12_train_union", v12_train_union, f"ensembl_{sp}", val_summaries[sp]))
    for sp in VALIDATION_SPECIES:
        leakage_pairs.append(("train_curated", curated_summaries["train_curated"], f"ensembl_{sp}", val_summaries[sp]))
        leakage_pairs.append(("train_non_placental_v3", curated_summaries["train_non_placental_v3"], f"ensembl_{sp}", val_summaries[sp]))

    leakage_results = [
        compute_overlap_metrics(tn, evn, td, evd, uf, enst_to_ensg)
        for tn, td, evn, evd in leakage_pairs
    ]

    # 5. Disjoint splits manifest
    manifest = build_disjoint_splits_manifest(curated_summaries, val_summaries, uf, enst_to_ensg, logger)

    # 6. Skin audit
    skin_audit = audit_skin_screen(curated_summaries, uf, enst_to_ensg, logger)

    metrics = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "provenance": provenance,
        "paralog_graph_stats": graph_stats,
        "leakage_audit": leakage_results,
        "integrity_audit": integrity_results,
        "skin_audit": skin_audit,
    }

    metrics_path = OUT_DIR / "audit_metrics.json"
    manifest_path = OUT_DIR / "disjoint_splits_manifest.json"
    report_path = OUT_DIR / "PHASE0_AUDIT_REPORT.md"

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_markdown_report(metrics, manifest, report_path)

    logger.info("Phase 0 Audit complete. Wrote:\n  %s\n  %s\n  %s", metrics_path, manifest_path, report_path)


if __name__ == "__main__":
    main()
