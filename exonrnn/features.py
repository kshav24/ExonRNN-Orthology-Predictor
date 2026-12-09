#!/usr/bin/env python3
# requires: torch>=2.0, pandas>=2.0, numpy>=1.24
"""
features.py — ExonRNN feature extraction, competitive DIAMOND scoring, clock calibration,
and preprocessing for standalone orthology inference.
"""

import csv
import json
import logging
import math
import shutil
import subprocess
import tempfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from exonrnn.exon_metrics import extract_features

logger = logging.getLogger("exonrnn.features")

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

CONT_FEATS = [
    "kmer4_cosine",
    "transition_ratio",
    "rscu_distance",
    "gc3_diff",
    "four_fold_id",
    "grantham_mean",
    "grantham_max",
    "nonsyn_spatial_entropy",
    "cpg_tpg_rate",
    "period3_power",
    "align_longest_ungapped_norm",
    "aa_freq_cosine",
    "max_kaks_window",  # Index 12: veto feature, sliced out before BiGRU
    "aa_blosum62_mean",
    "aa_blosum62_negative_frac",
    "aa_longest_conserved_run_norm",
    "aa_pairwise_coverage",
]

MACRO_INVARIANTS = [
    "pct_intact_orf",
    "nonsyn_spatial_entropy",
    "aa_blosum62_mean",
    "polarity_preserving_frac",
]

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


def k2p_textbook(ref_seq: str, query_seq: str, cap: float = 2.5) -> float:
    """Compute Kimura 2-Parameter distance from aligned nucleotide sequences."""
    n_valid, transitions, transversions = 0, 0, 0
    ti_pairs = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    tv_pairs = {
        ("A", "C"), ("C", "A"), ("A", "T"), ("T", "A"),
        ("G", "C"), ("C", "G"), ("G", "T"), ("T", "G"),
    }
    for r, q in zip(ref_seq.upper(), query_seq.upper()):
        if r in "ACGT" and q in "ACGT":
            n_valid += 1
            if r != q:
                if (r, q) in ti_pairs:
                    transitions += 1
                elif (r, q) in tv_pairs:
                    transversions += 1
    if n_valid == 0:
        return 0.0
    p_ti = transitions / n_valid
    q_tv = transversions / n_valid
    t1 = 1.0 - 2.0 * p_ti - q_tv
    t2 = 1.0 - 2.0 * q_tv
    if t1 <= 0.0 or t2 <= 0.0:
        return cap
    d = -0.5 * math.log(t1) - 0.25 * math.log(t2)
    return float(min(max(d, 0.0), cap))


def _count_indels_and_ptc(ref: str, query: str, is_last_exon: bool) -> Tuple[float, float, float, float]:
    """Compute (inframe_indel_norm, frameshift_indel_norm, internal_ptc_count, is_deleted_exon)."""
    qs = query.strip()
    if not qs or all(c == "-" for c in qs):
        return 0.0, 0.0, 0.0, 1.0

    n_codons = max(len(ref.replace("-", "")) / 3.0, 1.0)
    inframe = 0
    frameshift = 0

    for seq in (query, ref):
        i = 0
        seq_len = len(seq)
        while i < seq_len:
            if seq[i] == "-":
                j = i
                while j < seq_len and seq[j] == "-":
                    j += 1
                glen = j - i
                if glen % 3 == 0:
                    inframe += 1
                else:
                    frameshift += 1
                i = j
            else:
                i += 1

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


def _process_exon_group(group_data: Tuple[Any, pd.DataFrame]) -> Optional[Dict[str, Any]]:
    g_id, group = group_data
    if len(group) == 0:
        return None
    expected_label = int(group["label"].iloc[0]) if "label" in group.columns else 1
    tid = str(group["transcript_id"].iloc[0]) if "transcript_id" in group.columns else str(g_id).split("_")[0]
    sp = str(group["species"].iloc[0]) if "species" in group.columns else "unknown"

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
        feats = extract_features(ref, query, exon_number=cur_ex, total_exons=total_exons)
        delta_exon = float(cur_ex - prev_exon_number)
        prev_exon_number = cur_ex

        raw_feat = [float(feats.get(k, np.nan)) for k in CONT_FEATS]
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

        v_macro_exons.append([float(feats.get(k, np.nan)) for k in MACRO_INVARIANTS])

        nt_id, aa_id = _compute_exon_identities(ref, query)
        ex_nt_ids.append(nt_id)
        ex_aa_ids.append(aa_id)

        ex_aa = _translate_exon_aa(query)
        aa_parts.append(ex_aa)
        exon_aa_spans.append((aa_cursor, aa_cursor + len(ex_aa) - 1))
        aa_cursor += len(ex_aa)

    r_joined = "".join(full_ref)
    q_joined = "".join(full_query)
    d_k2p = k2p_textbook(r_joined, q_joined, cap=2.5)
    d_aa = _compute_aa_distance(r_joined, q_joined, cap=3.0)

    pct_del = float(n_del / max(n_rows, 1))
    frac_fs = float(n_fs_exons / max(n_rows, 1))

    return {
        "gene_model_id": str(g_id),
        "transcript_id": tid,
        "species": sp,
        "label": expected_label,
        "X_exon": np.array(exon_feats_seq, dtype=np.float32),
        "d_k2p": float(d_k2p),
        "d_aa": float(d_aa),
        "V_macro": np.array(v_macro_exons, dtype=np.float32),
        "V_struct_extra": np.array([pct_del, frac_fs], dtype=np.float32),
        "query_aa": "".join(aa_parts),
        "exon_aa_spans": exon_aa_spans,
        "exon_nt_identity": np.array(ex_nt_ids, dtype=np.float32),
        "exon_aa_identity": np.array(ex_aa_ids, dtype=np.float32),
    }


def extract_base_features(
    df: pd.DataFrame,
    n_workers: int = 1,
    species_override: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Extract exon-level, macroscopic, and clock features from an exon alignment DataFrame.
    Automatically synthesizes `gene_model_id` if absent and defaults missing `species`/`label`.
    """
    required = {"transcript_id", "exon_number", "ref_seq", "query_seq"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing required columns: {sorted(missing)}")

    work_df = df[df["ref_seq"].notna() & df["query_seq"].notna()].copy()
    is_pure_n = work_df["query_seq"].astype(str).apply(lambda s: all(c in "N?" for c in s.strip().upper()))
    work_df = work_df[~is_pure_n].copy()

    if species_override is not None:
        work_df["species"] = species_override
    elif "species" not in work_df.columns:
        work_df["species"] = "unknown"

    if "label" not in work_df.columns:
        work_df["label"] = 1

    if "gene_model_id" not in work_df.columns:
        grp_ts = work_df.groupby(["transcript_id", "species"], sort=False)
        is_new_lbl = grp_ts["label"].diff().fillna(0) != 0
        is_drop_ex = grp_ts["exon_number"].diff().fillna(1) <= 0
        inst_idx = (is_new_lbl | is_drop_ex).groupby([work_df["transcript_id"], work_df["species"]], sort=False).cumsum()
        work_df["gene_model_id"] = (
            work_df["transcript_id"].astype(str) + "_" + work_df["species"].astype(str) + "_" + inst_idx.astype(str)
        )

    grouped = work_df.groupby("gene_model_id", sort=False)
    group_list = [(g_id, grp.copy()) for g_id, grp in grouped]
    logger.info("Extracting base features for %d gene models...", len(group_list))

    if n_workers <= 1 or len(group_list) < 32:
        results = [_process_exon_group(item) for item in group_list]
    else:
        with Pool(n_workers) as pool:
            results = pool.map(_process_exon_group, group_list, chunksize=50)

    return [r for r in results if r is not None]


def normalize_tid(raw_tid: str) -> str:
    """Strip composite '__...' suffix and '.version' suffix."""
    tid = str(raw_tid or "").strip().split("__")[0]
    return tid.split(".")[0]


def load_enst_to_ensg_map(
    mane_fasta: Optional[Path] = None,
    extra_tsvs: Optional[List[Path]] = None,
) -> Tuple[Dict[str, str], Dict[str, str], Set[str]]:
    """Build (db_enst_to_ensg, full_enst_to_ensg, db_ensg_set) from MANE FASTA + bundled TSVs."""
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
        extra_tsvs = [DEFAULT_MODELS_DIR / "ensg_to_enst.tsv"]

    for p in extra_tsvs:
        if p is None or not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            if p.name == "ensg_to_enst.tsv":
                for row in csv.DictReader(fh, delimiter="\t"):
                    g = str(row.get("ensg_id", "")).split(".")[0]
                    t = normalize_tid(row.get("enst_id", ""))
                    if t and g and t not in enst_to_ensg:
                        enst_to_ensg[t] = g
            else:
                for line in fh:
                    f = line.rstrip("\n").split("\t")
                    if len(f) >= 2:
                        t = normalize_tid(f[0])
                        g = f[1].split(".")[0]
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


def resolve_diamond_bin(diamond_bin: Optional[str] = None) -> str:
    """Resolve diamond executable from explicit path or PATH."""
    if diamond_bin and diamond_bin != "diamond":
        cand = Path(diamond_bin)
        if cand.exists():
            return str(cand)
        found = shutil.which(diamond_bin)
        if found:
            return found
    else:
        found = shutil.which("diamond")
        if found:
            return found
    raise FileNotFoundError(
        "DIAMOND executable ('diamond') not found on PATH. Install DIAMOND (e.g. conda install -c bioconda diamond) "
        "or run with --model sequence-only."
    )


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
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)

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
    diamond_bin: Optional[str] = None,
    n_threads: int = 4,
    mane_fasta: Optional[Path] = None,
    enst_to_ensg: Optional[Dict[str, str]] = None,
    db_enst_to_ensg: Optional[Dict[str, str]] = None,
) -> None:
    """
    Run 2-pass batched DIAMOND blastp (--sensitive, plus --masking 0 fallback on zero-hit queries)
    keyed by canonical ENSG gene ID. Automatically rebuilds a temporary .dmnd from mane_fasta
    if the bundled .dmnd binary is incompatible with the local DIAMOND version.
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
        td_path = Path(td)
        q_fa = td_path / "queries.fa"
        hits_tsv = td_path / "hits.tsv"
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
            dmnd_exe = resolve_diamond_bin(diamond_bin)
            active_dmnd = dmnd_path
            try:
                p1_hits = _run_diamond_pass(q_fa, active_dmnd, hits_tsv, dmnd_exe, n_threads, masking_off=False)
            except subprocess.CalledProcessError as exc:
                if mane_fasta is not None and mane_fasta.exists():
                    logger.info(
                        "DIAMOND database %s failed with local binary (%s); rebuilding temporary .dmnd from %s...",
                        active_dmnd.name, (exc.stderr or "").strip().splitlines()[-1:] or "error", mane_fasta.name,
                    )
                    rebuilt_db = td_path / "human_mane_rebuilt"
                    subprocess.run(
                        [dmnd_exe, "makedb", "--in", str(mane_fasta), "-d", str(rebuilt_db)],
                        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    active_dmnd = td_path / "human_mane_rebuilt.dmnd"
                    p1_hits = _run_diamond_pass(q_fa, active_dmnd, hits_tsv, dmnd_exe, n_threads, masking_off=False)
                else:
                    raise

            for q, by_s in p1_hits.items():
                for s, hsps in by_s.items():
                    hits_by_q[q][s].extend(hsps)

            zero_hit_gmids = [q for q in eligible_aa if q not in hits_by_q]
            if zero_hit_gmids:
                q2_fa = td_path / "queries_nomask.fa"
                hits2_tsv = td_path / "hits_nomask.tsv"
                with q2_fa.open("w", encoding="utf-8") as fh:
                    for q in zero_hit_gmids:
                        fh.write(f">{q}\n{eligible_aa[q]}\n")
                p2_hits = _run_diamond_pass(q2_fa, active_dmnd, hits2_tsv, dmnd_exe, n_threads, masking_off=True)
                for q, by_s in p2_hits.items():
                    for s, hsps in by_s.items():
                        hits_by_q[q][s].extend(hsps)

    for r in records:
        gmid = r["gene_model_id"]
        tid_norm = normalize_tid(r["transcript_id"])
        raw_gene = str(r.get("gene_id") or r.get("ref_gene_id") or "").strip().split(".")[0]
        target_ensg = raw_gene if raw_gene.startswith("ENSG") else enst_to_ensg.get(tid_norm, tid_norm)

        spans = r["exon_aa_spans"]
        n_exons = len(spans)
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
            r["exon_delta_paralog"] = np.zeros((n_exons, 1), dtype=np.float32)
            r["exon_nontarget_best_bs"] = np.zeros(n_exons, dtype=np.float32)
            r["exon_has_nontarget_hsp"] = np.zeros(n_exons, dtype=bool)
            continue
        r["has_diamond_hits"] = True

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

        ex_deltas = np.zeros((n_exons, 1), dtype=np.float32)
        ex_nontarget_bs = np.zeros(n_exons, dtype=np.float32)
        ex_has_nontarget_hsp = np.zeros(n_exons, dtype=bool)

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
    candidates.append(DEFAULT_MODELS_DIR / "species_clock_table.json")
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
        sp = r.get("species", "unknown")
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
                        "pass --d-genome/--d-aa-genome or add species to species_clock_table.json for prevalence-safe calibration.",
                        len(vals), sp,
                    )
                fallback_dg[sp] = max(float(np.percentile(vals, 25)), 0.02)
                fallback_daa[sp] = max(float(np.percentile(unmapped_aa[sp], 25)), 0.02)
        else:
            if len(unmapped_all_k2p) < 500:
                logger.warning(
                    "Blind p25(d_K2P) clock fallback invoked on N=%d (<500) unmapped records (species=%s); "
                    "pass --d-genome/--d-aa-genome or add species to species_clock_table.json for prevalence-safe calibration.",
                    len(unmapped_all_k2p), sorted(unmapped_k2p.keys())[:5],
                )
            dg_fb = max(float(np.percentile(unmapped_all_k2p, 25)), 0.02)
            daa_fb = max(float(np.percentile(unmapped_all_aa, 25)), 0.02)
            for sp in unmapped_k2p:
                fallback_dg[sp] = dg_fb
                fallback_daa[sp] = daa_fb

    clocks = []
    for r in records:
        sp = r.get("species", "unknown")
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


def preprocess_matrices(
    records: List[Dict[str, Any]],
    model_mode: str,
    clocks_raw: np.ndarray,
    prep: Dict[str, Any],
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """
    Transform exon, macro, and clock features using checkpoint-stored pure-NumPy statistics.
    Supports both `orthology` (26 exon / 12 macro) and `sequence_only` (25 exon / 6 macro).
    """
    use_diamond = model_mode == "orthology"
    n_base_cont = 17
    disc_idx = [17, 18, 19, 20, 21]
    extra_cont_idx = [22, 23, 24, 25]

    raw_x = []
    raw_vm = []
    y_arr = np.array([r.get("label", 1) for r in records], dtype=np.int64)

    for r in records:
        xa = r["X_exon"]
        if use_diamond:
            x_full = np.hstack([xa, r["exon_delta_paralog"]])
            cont_cols = list(range(n_base_cont)) + extra_cont_idx + [26]
        else:
            x_full = xa
            cont_cols = list(range(n_base_cont)) + extra_cont_idx
        raw_x.append((x_full[:, cont_cols], x_full[:, disc_idx]))

        vm_base = r["V_macro"] if "V_macro" in r else r["V_macro_v12"]
        raw_vm.append((vm_base, r["V_struct_extra"], r.get("macro_diamond")))

    flat_cont = np.vstack([c for c, _ in raw_x]).astype(np.float64)

    if "imputer_medians" in prep and "scaler_mean" in prep and "scaler_scale" in prep:
        imp_meds = np.asarray(prep["imputer_medians"], dtype=np.float64)
        sc_mean = np.asarray(prep["scaler_mean"], dtype=np.float64)
        sc_scale = np.asarray(prep["scaler_scale"], dtype=np.float64)
        sc_scale_safe = np.where(sc_scale == 0.0, 1.0, sc_scale)
        nan_mask = np.isnan(flat_cont)
        if nan_mask.any():
            col_idx = np.where(nan_mask)[1]
            flat_cont[nan_mask] = imp_meds[col_idx]
        flat_cont_sc = (flat_cont - sc_mean) / sc_scale_safe
    else:
        flat_cont_sc = prep["scaler"].transform(prep["imputer"].transform(flat_cont))

    macro_medians = np.asarray(prep["macro_medians"], dtype=np.float64)
    c_mean = np.asarray(prep["c_mean"], dtype=np.float64)
    c_std = np.asarray(prep["c_std"], dtype=np.float64)

    x_scaled: List[np.ndarray] = []
    cursor = 0
    for c_mat, d_mat in raw_x:
        seq_len = len(c_mat)
        sc_slice = flat_cont_sc[cursor : cursor + seq_len]
        combined = np.hstack([sc_slice[:, :17], d_mat, sc_slice[:, 17:]]).astype(np.float32)
        x_scaled.append(combined)
        cursor += seq_len

    v_list = []
    for vm_base, v_ext, v_dmnd in raw_vm:
        imp_base = np.where(np.isnan(vm_base), macro_medians, vm_base)
        mean_base = np.mean(imp_base, axis=0)
        if use_diamond:
            v_list.append(np.concatenate([mean_base, v_ext, v_dmnd]).astype(np.float32))
        else:
            v_list.append(np.concatenate([mean_base, v_ext]).astype(np.float32))

    v_arr = np.array(v_list, dtype=np.float32)
    clocks_std = ((clocks_raw - c_mean) / c_std).astype(np.float32)
    return x_scaled, clocks_std, v_arr, y_arr
