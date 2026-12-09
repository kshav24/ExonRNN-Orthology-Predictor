#!/usr/bin/env python3
# requires: torch>=2.0, pandas>=2.0, numpy>=1.24
"""
v13_features.py — V13 Feature Extractor (Stage V13-A & Stage V13-B).

Extends V12's 21 exon features + 4 macro invariants with:
  - 4 explicit reading-frame & indel geometry features per exon:
      inframe_indel_count_norm, frameshift_indel_count_norm,
      internal_ptc_count, is_deleted_exon
  - 2 macro structure invariants:
      pct_exons_deleted, total_frameshift_exons_frac
  - 4D non-saturating evolutionary clock:
      [d_K2P, d_relative, d_aa, d_aa_relative]
  - (V13-B) Bundled Human DIAMOND competitive paralog features:
      6 macro features (rev_rank_inv, rev_score_ratio, delta_paralog_whole,
      delta_paralog_min_exon, dup_vs_spec_ratio, is_tandem_family_caution)
      + 1 per-exon feature (delta_paralog_exon).
"""

import csv
import json
import logging
import math
import subprocess
import sys
import tempfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("v13_features")

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
STOP_CODONS = {"TAA", "TAG", "TGA"}

_WORKER_V12_MOD = None


def _init_worker(dl_dir: str, v12_dir: str) -> None:
    global _WORKER_V12_MOD
    for p in (v12_dir, dl_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    import train_v12_fresh as v12_mod
    _WORKER_V12_MOD = v12_mod


def _count_indels_and_ptc(ref: str, query: str, is_last_exon: bool) -> Tuple[float, float, float, float]:
    """Compute (inframe_indel_norm, frameshift_indel_norm, internal_ptc_count, is_deleted_exon)."""
    qs = query.strip()
    if not qs or all(c == "-" for c in qs):
        return 0.0, 0.0, 0.0, 1.0

    n_codons = max(len(ref.replace("-", "")) / 3.0, 1.0)
    inframe = 0
    frameshift = 0

    # Scan gap runs in query (deletions) and ref (insertions)
    for seq in (query, ref):
        i = 0
        L = len(seq)
        while i < L:
            if seq[i] == "-":
                j = i
                while j < L and seq[j] == "-":
                    j += 1
                glen = j - i
                if glen % 3 == 0:
                    inframe += 1
                else:
                    frameshift += 1
                i = j
            else:
                i += 1

    # Internal PTC count in ungapped query codons (excluding terminal stop on last exon)
    q_ungap = qs.replace("-", "").upper()
    n_qcod = len(q_ungap) // 3
    ptc = 0
    for c_idx in range(n_qcod):
        if is_last_exon and c_idx == n_qcod - 1:
            continue
        cod = q_ungap[c_idx * 3 : (c_idx + 1) * 3]
        if cod in STOP_CODONS:
            ptc += 1

    return (
        float(min(inframe / n_codons, 2.0)),
        float(min(frameshift / n_codons, 2.0)),
        float(min(ptc, 10)),
        0.0,
    )


def _compute_aa_distance(full_ref: str, full_query: str, cap: float = 3.0) -> float:
    """Compute non-saturating Poisson amino-acid distance from aligned CDS."""
    valid = 0
    diff = 0
    n = min(len(full_ref), len(full_query)) - 2
    for i in range(0, n, 3):
        rc = full_ref[i : i + 3].upper()
        qc = full_query[i : i + 3].upper()
        if "-" in rc or "-" in qc or "N" in rc or "N" in qc:
            continue
        ra = CODON_TABLE.get(rc)
        qa = CODON_TABLE.get(qc)
        if ra and qa and ra != "*" and qa != "*":
            valid += 1
            if ra != qa:
                diff += 1
    if valid == 0:
        return cap
    p = diff / valid
    if p >= 0.90:
        return cap
    return float(min(max(-math.log(max(1.0 - p, 0.05)), 0.0), cap))


def _translate_exon_aa(seq: str) -> str:
    dna = seq.replace("-", "").upper()
    aa = []
    for i in range(0, len(dna) - (len(dna) % 3), 3):
        res = CODON_TABLE.get(dna[i : i + 3], "X")
        aa.append("X" if res == "*" else res)
    return "".join(aa)


def _is_pure_dash(seq_val: Any) -> bool:
    s = str(seq_val).strip() if pd.notnull(seq_val) else ""
    return (not s) or all(c == "-" for c in s)


def _compute_exon_identities(ref: str, query: str) -> Tuple[float, float]:
    """Compute aligned (nucleotide_identity, amino_acid_identity) in [0.0, 1.0]."""
    r_up = ref.upper()
    q_up = query.upper()
    nt_valid = 0
    nt_same = 0
    for rc, qc in zip(r_up, q_up):
        if rc in "ACGT" and qc in "ACGT":
            nt_valid += 1
            if rc == qc:
                nt_same += 1
    nt_id = (nt_same / nt_valid) if nt_valid > 0 else 0.0

    aa_valid = 0
    aa_same = 0
    n = min(len(r_up), len(q_up)) - 2
    for i in range(0, n, 3):
        rcod = r_up[i : i + 3]
        qcod = q_up[i : i + 3]
        if "-" in rcod or "-" in qcod or "N" in rcod or "N" in qcod:
            continue
        ra = CODON_TABLE.get(rcod)
        qa = CODON_TABLE.get(qcod)
        if ra and qa and ra != "*" and qa != "*":
            aa_valid += 1
            if ra == qa:
                aa_same += 1
    aa_id = (aa_same / aa_valid) if aa_valid > 0 else 0.0
    return float(nt_id), float(aa_id)


def _process_v13_group(group_data: Tuple) -> Optional[Dict[str, Any]]:
    g_id, group = group_data
    if len(group) == 0:
        return None
    v12_mod = _WORKER_V12_MOD
    expected_label = int(group["label"].iloc[0]) if "label" in group.columns else 1
    tid = str(group["transcript_id"].iloc[0]) if "transcript_id" in group.columns else str(g_id).split("_")[0]
    sp = str(group["species"].iloc[0]) if "species" in group.columns else "unk"

    if "exon_number" in group.columns:
        group = group.sort_values("exon_number").reset_index(drop=True)

    # Strip leading & trailing pure-'---' terminal truncation artifacts; keep internal deletions
    q_vals = group["query_seq"].tolist()
    first_valid = 0
    while first_valid < len(q_vals) and _is_pure_dash(q_vals[first_valid]):
        first_valid += 1
    last_valid = len(q_vals) - 1
    while last_valid >= first_valid and _is_pure_dash(q_vals[last_valid]):
        last_valid -= 1
    if first_valid > last_valid:
        return None
    group = group.iloc[first_valid : last_valid + 1].reset_index(drop=True)

    total_exons = int(group["exon_number"].max()) if "exon_number" in group.columns else len(group)

    exon_feats_seq: List[List[float]] = []
    v_macro_exons: List[List[float]] = []
    prev_exon_number = 0
    full_ref: List[str] = []
    full_query: List[str] = []
    exon_aa_spans: List[Tuple[int, int]] = []
    ex_nt_ids: List[float] = []
    ex_aa_ids: List[float] = []
    aa_parts: List[str] = []
    aa_cursor = 1

    n_rows = len(group)
    n_del = 0
    n_fs_exons = 0

    for idx_r, row in enumerate(group.itertuples(index=False)):
        ref = str(row.ref_seq) if pd.notnull(row.ref_seq) else ""
        query = str(row.query_seq) if pd.notnull(row.query_seq) else ""
        full_ref.append(ref)
        full_query.append(query)

        cur_ex = int(getattr(row, "exon_number", idx_r + 1))
        feats = v12_mod.extract_features(ref, query, exon_number=cur_ex, total_exons=total_exons)
        delta_exon = float(cur_ex - prev_exon_number)
        prev_exon_number = cur_ex

        raw_feat = [float(feats.get(k, np.nan)) for k in v12_mod.CONT_FEATS]
        ks_val = feats.get("ks", np.nan)
        raw_feat.extend([
            1.0 if (not np.isnan(ks_val) and ks_val <= 1e-5) else 0.0,
            1.0 if (not np.isnan(ks_val) and ks_val >= 9.9) else 0.0,
            1.0 if np.isnan(feats.get("kaks_window_variance", np.nan)) else 0.0,
            delta_exon,
            float(total_exons),
        ])

        inf_n, fs_n, ptc_n, is_del = _count_indels_and_ptc(ref, query, is_last_exon=(idx_r == n_rows - 1))
        raw_feat.extend([inf_n, fs_n, ptc_n, is_del])
        exon_feats_seq.append(raw_feat)

        if is_del > 0.5:
            n_del += 1
        if fs_n > 0.0:
            n_fs_exons += 1

        v_macro_exons.append([float(feats.get(k, np.nan)) for k in v12_mod.MACRO_INVARIANTS])

        nt_id, aa_id = _compute_exon_identities(ref, query)
        ex_nt_ids.append(nt_id)
        ex_aa_ids.append(aa_id)

        ex_aa = _translate_exon_aa(query)
        aa_parts.append(ex_aa)
        exon_aa_spans.append((aa_cursor, aa_cursor + len(ex_aa) - 1))
        aa_cursor += len(ex_aa)

    r_joined = "".join(full_ref)
    q_joined = "".join(full_query)
    d_k2p = v12_mod.k2p_textbook(r_joined, q_joined, cap=2.5)
    d_aa = _compute_aa_distance(r_joined, q_joined, cap=3.0)

    pct_del = float(n_del / max(n_rows, 1))
    frac_fs = float(n_fs_exons / max(n_rows, 1))

    return {
        "gene_model_id": str(g_id),
        "transcript_id": tid,
        "species": sp,
        "label": expected_label,
        "X_exon_v13a": np.array(exon_feats_seq, dtype=np.float32),  # shape (L, 26) before slicing VETO_IDX -> 25
        "d_k2p": float(d_k2p),
        "d_aa": float(d_aa),
        "V_macro_v12": np.array(v_macro_exons, dtype=np.float32),
        "V_struct_extra": np.array([pct_del, frac_fs], dtype=np.float32),
        "query_aa": "".join(aa_parts),
        "exon_aa_spans": exon_aa_spans,
        "exon_nt_identity": np.array(ex_nt_ids, dtype=np.float32),
        "exon_aa_identity": np.array(ex_aa_ids, dtype=np.float32),
    }


def extract_v13_base_features(
    df: pd.DataFrame,
    data_root: Path,
    n_workers: int = 40,
) -> List[Dict[str, Any]]:
    """Extract V13-A exon/macro/clock features from a dataframe with gene_model_id."""
    dl_dir = str(data_root / "dl_model")
    v12_dir = str(data_root / "dl_model" / "v12")

    df = df[df["ref_seq"].notna() & df["query_seq"].notna()].copy()
    is_pure_n = df["query_seq"].astype(str).apply(lambda s: all(c in "N?" for c in s.strip().upper()))
    df = df[~is_pure_n].copy()

    grouped = df.groupby("gene_model_id", sort=False)
    group_list = [(g_id, grp.copy()) for g_id, grp in grouped]
    logger.info("Extracting V13 base features for %d models using %d workers...", len(group_list), n_workers)

    with Pool(n_workers, initializer=_init_worker, initargs=(dl_dir, v12_dir)) as pool:
        results = pool.map(_process_v13_group, group_list, chunksize=50)

    return [r for r in results if r is not None]


def normalize_tid(raw_tid: str) -> str:
    """Strip composite '__...' suffix (e.g. mm10 pairs) and '.version' suffix."""
    tid = str(raw_tid or "").strip().split("__")[0]
    return tid.split(".")[0]


def load_enst_to_ensg_map(
    mane_fasta: Optional[Path] = None,
    extra_tsvs: Optional[List[Path]] = None,
) -> Tuple[Dict[str, str], Dict[str, str], Set[str]]:
    """Build (db_enst_to_ensg, full_enst_to_ensg, db_ensg_set) from MANE FASTA + TSV/GP maps."""
    db_enst_to_ensg: Dict[str, str] = {}
    if mane_fasta is not None and mane_fasta.exists():
        with mane_fasta.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith(">"):
                    continue
                parts = line[1:].strip().split()
                if not parts:
                    continue
                tid = normalize_tid(parts[0])
                ensg = parts[1].split(".")[0] if len(parts) > 1 and parts[1].startswith("ENSG") else ""
                if tid and ensg:
                    db_enst_to_ensg[tid] = ensg

    db_ensg_set: Set[str] = set(db_enst_to_ensg.values())
    enst_to_ensg: Dict[str, str] = dict(db_enst_to_ensg)

    if extra_tsvs is None:
        pipe_root = Path(__file__).resolve().parent.parent
        extra_tsvs = [
            pipe_root / "checkpoints" / "ensg_to_enst.tsv",
            pipe_root.parent / "training_data_pipeline" / "ensg_to_enst.tsv",
            pipe_root / "05_forensic_eval" / "skin_replay_bundle" / "homo_sapiens_v116_mane_transcripts.txt",
            pipe_root.parent / "updatedensGene.gp",
            Path("/home/macatamo/keshav/profiler_testing/training_data_pipeline/ensg_to_enst.tsv"),
        ]

    for p in extra_tsvs:
        if p is None or not p.exists():
            continue
        name = p.name
        with p.open("r", encoding="utf-8") as fh:
            if name == "ensg_to_enst.tsv":
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    g = str(row.get("ensg_id", "")).split(".")[0]
                    t = normalize_tid(row.get("enst_id", ""))
                    if t and g and t not in enst_to_ensg:
                        enst_to_ensg[t] = g
            elif name == "homo_sapiens_v116_mane_transcripts.txt":
                for line in fh:
                    f = line.rstrip("\n").split("\t")
                    if len(f) >= 2:
                        t = normalize_tid(f[0])
                        g = f[1].split(".")[0]
                        if t and g.startswith("ENSG") and t not in enst_to_ensg:
                            enst_to_ensg[t] = g
            elif name.endswith(".gp"):
                for line in fh:
                    f = line.rstrip("\n").split("\t")
                    if len(f) >= 13:
                        t = normalize_tid(f[1])
                        g = f[12].split(".")[0]
                        if t and g.startswith("ENSG") and t not in enst_to_ensg:
                            enst_to_ensg[t] = g

    return db_enst_to_ensg, enst_to_ensg, db_ensg_set


def load_self_paralog_table(
    self_tsv: Path,
    db_enst_to_ensg: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Load self-paralog table keyed by ENST and aggregated by ENSG."""
    if db_enst_to_ensg is None:
        mane_fa = self_tsv.with_name("human_mane_proteins.fa")
        if mane_fa.exists():
            db_enst_to_ensg, _, _ = load_enst_to_ensg_map(mane_fa, extra_tsvs=[])
        else:
            db_enst_to_ensg = {}

    table: Dict[str, Dict[str, float]] = {}
    with self_tsv.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            tid = normalize_tid(r["enst_id"])
            entry = {
                "best_paralog_bitscore": float(r["best_paralog_bitscore"]),
                "is_tandem_family_caution": float(r["is_tandem_family_caution"]),
            }
            table[tid] = entry
            ensg = db_enst_to_ensg.get(tid)
            if ensg:
                prev = table.get(ensg)
                if prev is None:
                    table[ensg] = dict(entry)
                else:
                    prev["best_paralog_bitscore"] = max(prev["best_paralog_bitscore"], entry["best_paralog_bitscore"])
                    prev["is_tandem_family_caution"] = max(
                        prev["is_tandem_family_caution"], entry["is_tandem_family_caution"]
                    )
    return table


def _run_diamond_pass(
    q_fa: Path,
    dmnd_path: Path,
    hits_tsv: Path,
    diamond_bin: str,
    n_threads: int,
    masking_off: bool = False,
) -> Dict[str, Dict[str, List[Tuple[float, int, int]]]]:
    cmd = [
        diamond_bin, "blastp",
        "-d", str(dmnd_path),
        "-q", str(q_fa),
        "-o", str(hits_tsv),
        "--sensitive",
        "--max-target-seqs", "15",
        "--threads", str(n_threads),
        "--outfmt", "6", "qseqid", "sseqid", "bitscore", "qstart", "qend",
    ]
    if masking_off:
        cmd.extend(["--masking", "0"])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    hits: Dict[str, Dict[str, List[Tuple[float, int, int]]]] = defaultdict(lambda: defaultdict(list))
    if hits_tsv.exists():
        with hits_tsv.open("r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 5:
                    continue
                q, s, bs_s, qs_s, qe_s = parts[:5]
                hits[q][s].append((float(bs_s), int(qs_s), int(qe_s)))
    return hits


def compute_diamond_competitive_features(
    records: List[Dict[str, Any]],
    dmnd_path: Path,
    self_table: Dict[str, Dict[str, float]],
    diamond_bin: str,
    n_threads: int = 40,
    mane_fasta: Optional[Path] = None,
    enst_to_ensg: Optional[Dict[str, str]] = None,
    db_enst_to_ensg: Optional[Dict[str, str]] = None,
) -> None:
    """
    Run 2-pass batched DIAMOND blastp (--sensitive, plus --masking 0 fallback on zero-hit queries)
    keyed by canonical ENSG gene ID and attach:
      - macro_diamond (6 floats): [rev_rank_inv, rev_score_ratio, delta_paralog_whole,
        delta_paralog_min_exon, dup_vs_spec_ratio, is_tandem_family_caution]
      - exon_delta_paralog (np.ndarray shape (L, 1))
      - target_bitscore, best_paralog_bitscore, has_diamond_hits
    """
    if mane_fasta is None:
        cand = dmnd_path.with_name("human_mane_proteins.fa")
        if cand.exists():
            mane_fasta = cand

    auto_db_map, auto_full_map, db_ensg_set = load_enst_to_ensg_map(mane_fasta)
    if db_enst_to_ensg is None:
        db_enst_to_ensg = auto_db_map
    else:
        db_ensg_set = set(db_enst_to_ensg.values())
    if enst_to_ensg is None:
        enst_to_ensg = auto_full_map

    with tempfile.TemporaryDirectory() as td:
        q_fa = Path(td) / "queries.fa"
        hits_tsv = Path(td) / "hits.tsv"
        eligible_aa: Dict[str, str] = {}
        with q_fa.open("w", encoding="utf-8") as fh:
            for r in records:
                aa = r["query_aa"]
                if len(aa) >= 5:
                    gmid = r["gene_model_id"]
                    eligible_aa[gmid] = aa
                    fh.write(f">{gmid}\n{aa}\n")

        hits_by_q: Dict[str, Dict[str, List[Tuple[float, int, int]]]] = defaultdict(lambda: defaultdict(list))
        if eligible_aa:
            p1_hits = _run_diamond_pass(q_fa, dmnd_path, hits_tsv, diamond_bin, n_threads, masking_off=False)
            for q, by_s in p1_hits.items():
                for s, hsps in by_s.items():
                    hits_by_q[q][s].extend(hsps)

            # Pass 2: unmasked --sensitive only for queries with 0 hits (e.g. low-complexity CRCT1)
            zero_hit_gmids = [q for q in eligible_aa if q not in hits_by_q]
            if zero_hit_gmids:
                q2_fa = Path(td) / "queries_nomask.fa"
                hits2_tsv = Path(td) / "hits_nomask.tsv"
                with q2_fa.open("w", encoding="utf-8") as fh:
                    for q in zero_hit_gmids:
                        fh.write(f">{q}\n{eligible_aa[q]}\n")
                p2_hits = _run_diamond_pass(q2_fa, dmnd_path, hits2_tsv, diamond_bin, n_threads, masking_off=True)
                for q, by_s in p2_hits.items():
                    for s, hsps in by_s.items():
                        hits_by_q[q][s].extend(hsps)

    for r in records:
        gmid = r["gene_model_id"]
        tid_norm = normalize_tid(r["transcript_id"])
        raw_gene = str(r.get("gene_id") or r.get("ref_gene_id") or "").strip().split(".")[0]
        target_ensg = raw_gene if raw_gene.startswith("ENSG") else enst_to_ensg.get(tid_norm, tid_norm)

        spans = r["exon_aa_spans"]
        L = len(spans)
        by_s = hits_by_q.get(gmid, {})

        self_info = self_table.get(
            target_ensg,
            self_table.get(tid_norm, {"best_paralog_bitscore": 0.0, "is_tandem_family_caution": 0.0}),
        )
        is_tandem = float(self_info["is_tandem_family_caution"])

        target_in_mane = bool((not db_ensg_set) or (target_ensg in db_ensg_set))
        r["target_in_mane_db"] = target_in_mane

        if (not by_s) or (not target_in_mane):
            r["has_diamond_hits"] = False
            r["target_bitscore"] = 0.0
            r["best_paralog_bitscore"] = 0.0
            r["macro_diamond"] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, is_tandem], dtype=np.float32)
            r["exon_delta_paralog"] = np.zeros((L, 1), dtype=np.float32)
            r["exon_nontarget_best_bs"] = np.zeros(L, dtype=np.float32)
            r["exon_has_nontarget_hsp"] = np.zeros(L, dtype=bool)
            continue
        r["has_diamond_hits"] = True

        # Aggregate max bitscore per canonical ENSG gene ID
        by_ensg_bs: Dict[str, float] = {}
        target_hsps: List[Tuple[float, int, int]] = []
        other_hsps: List[Tuple[float, int, int]] = []
        for s, hsps in by_s.items():
            s_ensg = db_enst_to_ensg.get(normalize_tid(s), normalize_tid(s))
            s_max = max(h[0] for h in hsps)
            if s_max > by_ensg_bs.get(s_ensg, 0.0):
                by_ensg_bs[s_ensg] = s_max
            if s_ensg == target_ensg:
                target_hsps.extend(hsps)
            else:
                other_hsps.extend(hsps)

        ensg_scores = sorted(by_ensg_bs.items(), key=lambda x: -x[1])
        max_bs = ensg_scores[0][1]
        target_bs = by_ensg_bs.get(target_ensg, 0.0)
        best_other_bs = max((bs for g, bs in ensg_scores if g != target_ensg), default=0.0)

        rank = next((idx + 1 for idx, (g, _) in enumerate(ensg_scores) if g == target_ensg), 0)
        rev_rank_inv = (1.0 / rank) if rank > 0 else 0.0
        rev_score_ratio = (target_bs / max(max_bs, 1.0)) if target_bs > 0 else 0.0
        delta_whole = ((target_bs - best_other_bs) / max(target_bs, 1.0)) if target_bs > 0 else -1.0
        dup_vs_spec = (self_info["best_paralog_bitscore"] / max(target_bs, 1.0)) if target_bs > 0 else 1.0
        dup_vs_spec = float(min(dup_vs_spec, 3.0))

        ex_deltas = np.zeros((L, 1), dtype=np.float32)
        ex_nontarget_bs = np.zeros(L, dtype=np.float32)
        ex_has_nontarget_hsp = np.zeros(L, dtype=bool)

        for ex_i, (a_s, a_e) in enumerate(spans):
            if a_e < a_s:
                ex_deltas[ex_i, 0] = 0.0
                continue
            ex_len = max(a_e - a_s + 1, 1)
            t_cov_bs = max(
                (bs * (max(0, min(a_e, qe) - max(a_s, qs) + 1) / ex_len) for bs, qs, qe in target_hsps),
                default=0.0,
            )
            o_cov_bs = max(
                (bs * (max(0, min(a_e, qe) - max(a_s, qs) + 1) / ex_len) for bs, qs, qe in other_hsps),
                default=0.0,
            )
            if o_cov_bs > 0.0:
                ex_nontarget_bs[ex_i] = float(o_cov_bs)
                ex_has_nontarget_hsp[ex_i] = True
            if t_cov_bs == 0.0 and o_cov_bs == 0.0:
                ex_deltas[ex_i, 0] = delta_whole
            elif t_cov_bs == 0.0:
                ex_deltas[ex_i, 0] = -1.0
            else:
                ex_deltas[ex_i, 0] = float(max(-1.0, min(1.0, (t_cov_bs - o_cov_bs) / max(t_cov_bs, 1.0))))

        delta_min_ex = float(np.min(ex_deltas))
        r["target_bitscore"] = float(target_bs)
        r["best_paralog_bitscore"] = float(best_other_bs)
        r["macro_diamond"] = np.array(
            [rev_rank_inv, rev_score_ratio, delta_whole, delta_min_ex, dup_vs_spec, is_tandem],
            dtype=np.float32,
        )
        r["exon_delta_paralog"] = ex_deltas
        r["exon_nontarget_best_bs"] = ex_nontarget_bs
        r["exon_has_nontarget_hsp"] = ex_has_nontarget_hsp


def load_species_clock_table(table_path: Optional[Path] = None) -> Dict[str, Dict[str, float]]:
    """Load precomputed neutral species clock table (species -> {d_genome, d_aa_genome})."""
    candidates: List[Path] = []
    if table_path is not None:
        candidates.append(Path(table_path))
    this_dir = Path(__file__).resolve().parent
    candidates.extend([
        this_dir.parent / "checkpoints" / "species_clock_table.json",
        this_dir / "species_clock_table.json",
        this_dir.parent / "03_v13_model" / "species_clock_table.json",
        this_dir.parent / "05_forensic_eval" / "phase5_3_v13_1" / "assets" / "species_clock_table.json",
    ])
    for p in candidates:
        if p.exists():
            payload = json.loads(p.read_text(encoding="utf-8"))
            if "species" in payload and isinstance(payload["species"], dict):
                return payload["species"]
            return payload
    return {}


def build_calibrated_clocks(
    records: List[Dict[str, Any]],
    d_genome: Optional[float] = None,
    d_aa_genome: Optional[float] = None,
    by_species: bool = False,
    clock_table: Optional[Dict[str, Dict[str, float]]] = None,
    use_clock_table: bool = True,
) -> np.ndarray:
    """
    Build 4D clock matrix [d_K2P, d_relative, d_aa, d_aa_relative].
    Uses neutral species_clock_table.json whenever available (prevalence-safe) unless
    explicit d_genome / d_aa_genome overrides are provided; falls back to batch p25
    with a warning when N < 500.
    """
    if not records:
        return np.zeros((0, 4), dtype=np.float32)

    if d_genome is not None and d_aa_genome is not None:
        dg = max(float(d_genome), 0.02)
        daag = max(float(d_aa_genome), 0.02)
        return np.array(
            [[r["d_k2p"], r["d_k2p"] / dg, r["d_aa"], r["d_aa"] / daag] for r in records],
            dtype=np.float32,
        )

    table = clock_table if clock_table is not None else (load_species_clock_table() if use_clock_table else {})

    unmapped_k2p: Dict[str, List[float]] = defaultdict(list)
    unmapped_aa: Dict[str, List[float]] = defaultdict(list)
    unmapped_all_k2p: List[float] = []
    unmapped_all_aa: List[float] = []
    for r in records:
        sp = r.get("species", "unk")
        if sp not in table:
            unmapped_k2p[sp].append(r["d_k2p"])
            unmapped_aa[sp].append(r["d_aa"])
            unmapped_all_k2p.append(r["d_k2p"])
            unmapped_all_aa.append(r["d_aa"])

    fallback_dg: Dict[str, float] = {}
    fallback_daa: Dict[str, float] = {}
    if unmapped_all_k2p:
        if by_species:
            for sp, vals in unmapped_k2p.items():
                if len(vals) < 500:
                    logger.warning(
                        "Blind p25(d_K2P) clock fallback invoked on N=%d (<500) unmapped records for species=%s; "
                        "pass d_genome_override or add species to species_clock_table.json for prevalence-safe calibration.",
                        len(vals), sp,
                    )
                fallback_dg[sp] = max(float(np.percentile(vals, 25)), 0.02)
                fallback_daa[sp] = max(float(np.percentile(unmapped_aa[sp], 25)), 0.02)
        else:
            if len(unmapped_all_k2p) < 500:
                logger.warning(
                    "Blind p25(d_K2P) clock fallback invoked on N=%d (<500) unmapped records (species=%s); "
                    "pass d_genome_override or add species to species_clock_table.json for prevalence-safe calibration.",
                    len(unmapped_all_k2p), sorted(unmapped_k2p.keys())[:5],
                )
            dg_fb = max(float(np.percentile(unmapped_all_k2p, 25)), 0.02)
            daa_fb = max(float(np.percentile(unmapped_all_aa, 25)), 0.02)
            for sp in unmapped_k2p:
                fallback_dg[sp] = dg_fb
                fallback_daa[sp] = daa_fb

    clocks = []
    for r in records:
        sp = r.get("species", "unk")
        if d_genome is not None:
            dg = max(float(d_genome), 0.02)
        elif sp in table:
            dg = max(float(table[sp]["d_genome"]), 0.02)
        else:
            dg = fallback_dg[sp]

        if d_aa_genome is not None:
            daag = max(float(d_aa_genome), 0.02)
        elif sp in table:
            daag = max(float(table[sp]["d_aa_genome"]), 0.02)
        else:
            daag = fallback_daa[sp]

        clocks.append([r["d_k2p"], r["d_k2p"] / dg, r["d_aa"], r["d_aa"] / daag])
    return np.array(clocks, dtype=np.float32)
