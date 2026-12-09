#!/usr/bin/env python3
# requires: torch>=2.9, pandas>=2.0, numpy>=1.26, biopython>=1.81, scikit-learn>=1.5
"""Phase 5.1 Follow-Up Audit:
1. Strict Paralog-Safety Table for V13-B_Balanced at t = 0.50, 0.80, 0.90
2. Suite 5 Raw TSV extraction + OrthologyGate scoring on GPAM, GPAT4, LPIN1
3. Sequence-homology leakage audit (diamond blastp >=40% / >=50% id) & <40% subset metrics
"""

import argparse
import csv
import json
import logging
import pickle
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent
PIPE_ROOT = EVAL_DIR.parent

for sub in (
    "02_v12_quickwins_and_baselines",
    "03_v13_model",
    "04_geneloss_orthology_gate",
    "05_forensic_eval",
    "05_forensic_eval/phase5_1_polish",
):
    p = str(PIPE_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import exon_confidence_profiler_v12_fixed as v12_fix
import orthology_gate as og
import v13_features as vf
from run_phase5_1_polish import (
    extract_single_gene_fasta_records,
    load_ckpt,
    predict_probs,
)
from train_v13 import preprocess_v13_matrices

logger = logging.getLogger(__name__)


def compute_strict_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float) -> Dict[str, Any]:
    """Compute strict confusion counts, Precision, Recall, FPR (%), F0.5, and F1."""
    n = int(len(y_true))
    if n == 0:
        return {
            "n": 0, "n_pos": 0, "n_neg": 0, "threshold": round(thresh, 2),
            "tp": 0, "tn": 0, "fp": 0, "fn": 0,
            "precision": 0.0, "recall": 0.0, "fpr_pct": 0.0, "f0_5": 0.0, "f1": 0.0,
        }
    pred = (y_prob >= thresh).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr_pct = 100.0 * fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f05_den = 0.25 * prec + rec
    f05 = (1.25 * prec * rec / f05_den) if f05_den > 0 else 0.0
    f1_den = prec + rec
    f1 = (2.0 * prec * rec / f1_den) if f1_den > 0 else 0.0
    return {
        "n": n,
        "n_pos": int(np.sum(y_true == 1)),
        "n_neg": int(np.sum(y_true == 0)),
        "threshold": round(thresh, 2),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "fpr_pct": round(fpr_pct, 4),
        "f0_5": round(f05, 6),
        "f1": round(f1, 6),
    }


def load_exon_lengths(bundle_dir: Path, data_root: Path) -> Dict[str, List[int]]:
    """Load exon coding lengths from MANE table and backfill from updatedensGene.gp."""
    exon_lens: Dict[str, List[int]] = {}
    ann_path = bundle_dir / "homo_sapiens_v116_mane_transcripts.txt"
    if ann_path.exists():
        for line in ann_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            f = line.split("\t")
            lens = [int(p.split("-")[1]) - int(p.split("-")[0]) for p in f[7].split(",")]
            if f[2] == "-":
                lens = lens[::-1]
            exon_lens[f[0]] = lens

    gp_candidates = [
        data_root / "updatedensGene.gp",
        Path("/home/macatamo/keshav/virag_pipeline/data/updatedensGene.gp"),
    ]
    for gp_p in gp_candidates:
        if not gp_p.exists():
            continue
        with gp_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 11:
                    continue
                tid = f[1].split(".")[0]
                if tid in exon_lens:
                    continue
                strand = f[3]
                cds_start, cds_end = int(f[6]), int(f[7])
                starts = [int(x) for x in f[9].strip(",").split(",") if x]
                ends = [int(x) for x in f[10].strip(",").split(",") if x]
                lens = []
                for s, e in zip(starts, ends):
                    cs, ce = max(s, cds_start), min(e, cds_end)
                    if ce > cs:
                        lens.append(ce - cs)
                if strand == "-":
                    lens = lens[::-1]
                if lens:
                    exon_lens[tid] = lens
        break
    return exon_lens


def run_homology_audit(
    tr_tids: set,
    va_tids: set,
    slice_records: Dict[str, List[Dict[str, Any]]],
    slice_probs: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]],
    diamond_bin: str,
    n_workers: int,
) -> Dict[str, Any]:
    """Run DIAMOND blastp of Test+Ensembl Human proteins against Train+Val Human proteins."""
    mane_fa = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane_proteins.fa"
    mane_seqs: Dict[str, str] = {}
    for rec in SeqIO.parse(str(mane_fa), "fasta"):
        tid = rec.id.split(".")[0]
        mane_seqs[tid] = str(rec.seq).replace("*", "").strip()

    trainval_tids = sorted(tr_tids | va_tids)
    test_tids_by_slice: Dict[str, set] = {}
    all_query_tids: set = set()
    for sname, recs in slice_records.items():
        tset = {r["transcript_id"] for r in recs}
        test_tids_by_slice[sname] = tset
        all_query_tids |= tset

    tmp_dir = THIS_DIR / "tmp_homology"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    db_fa = tmp_dir / "homology_trainval.fa"
    q_fa = tmp_dir / "homology_query.fa"
    db_dmnd = tmp_dir / "homology_trainval.dmnd"
    hits_tsv = tmp_dir / "homology_audit_hits.tsv"

    coverage_stats = {
        "trainval_total": len(trainval_tids),
        "trainval_from_mane": 0,
        "trainval_missing": 0,
        "query_total": len(all_query_tids),
        "query_from_mane": 0,
        "query_missing": 0,
    }

    with db_fa.open("w", encoding="utf-8") as fh:
        for tid in trainval_tids:
            seq = mane_seqs.get(tid, "")
            if seq:
                coverage_stats["trainval_from_mane"] += 1
                fh.write(f">{tid}\n{seq}\n")
            else:
                coverage_stats["trainval_missing"] += 1

    with q_fa.open("w", encoding="utf-8") as fh:
        for tid in sorted(all_query_tids):
            seq = mane_seqs.get(tid, "")
            if seq:
                coverage_stats["query_from_mane"] += 1
                fh.write(f">{tid}\n{seq}\n")
            else:
                coverage_stats["query_missing"] += 1

    logger.info("Homology protein coverage: %s", coverage_stats)

    subprocess.run(
        [diamond_bin, "makedb", "--in", str(db_fa), "-d", str(db_dmnd), "--threads", str(n_workers)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        [
            diamond_bin, "blastp",
            "-q", str(q_fa),
            "-d", str(db_dmnd),
            "-o", str(hits_tsv),
            "--sensitive",
            "--evalue", "1e-3",
            "--max-target-seqs", "50",
            "--threads", str(n_workers),
            "--outfmt", "6", "qseqid", "sseqid", "pident", "length", "qlen", "slen", "bitscore", "evalue",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    max_pident_unfiltered: Dict[str, float] = defaultdict(float)
    max_pident_cov30: Dict[str, float] = defaultdict(float)
    with hits_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) < 8:
                continue
            qid = f[0].split(".")[0]
            pident = float(f[2])
            alen = int(f[3])
            qlen = int(f[4])
            slen = int(f[5])
            if pident > max_pident_unfiltered[qid]:
                max_pident_unfiltered[qid] = pident
            if alen >= 30 and min(qlen, slen) > 0 and (alen / min(qlen, slen)) >= 0.30:
                if pident > max_pident_cov30[qid]:
                    max_pident_cov30[qid] = pident

    def summarize_tid_set(tset: set) -> Dict[str, Any]:
        n_tot = len(tset)
        ge40 = sum(1 for t in tset if max_pident_unfiltered.get(t, 0.0) >= 40.0)
        ge50 = sum(1 for t in tset if max_pident_unfiltered.get(t, 0.0) >= 50.0)
        ge40_cov30 = sum(1 for t in tset if max_pident_cov30.get(t, 0.0) >= 40.0)
        ge50_cov30 = sum(1 for t in tset if max_pident_cov30.get(t, 0.0) >= 50.0)
        return {
            "n_transcripts": n_tot,
            "ge_40pct_count": ge40,
            "ge_40pct_pct": round(100.0 * ge40 / n_tot, 2) if n_tot else 0.0,
            "ge_50pct_count": ge50,
            "ge_50pct_pct": round(100.0 * ge50 / n_tot, 2) if n_tot else 0.0,
            "lt_40pct_count": n_tot - ge40,
            "ge_40pct_cov30_count": ge40_cov30,
            "ge_50pct_cov30_count": ge50_cov30,
        }

    transcript_leakage = {"POOLED_TEST_PLUS_ENSEMBLE": summarize_tid_set(all_query_tids)}
    for sname, tset in test_tids_by_slice.items():
        transcript_leakage[sname] = summarize_tid_set(tset)

    lt40_metrics: Dict[str, Any] = {}
    ge40_metrics: Dict[str, Any] = {}
    for sname, (y_arr, p_arr, tids_arr) in slice_probs.items():
        mask_lt40 = np.array([max_pident_unfiltered.get(t, 0.0) < 40.0 for t in tids_arr], dtype=bool)
        mask_ge40 = ~mask_lt40
        lt40_metrics[sname] = {
            f"t_{t:.2f}": compute_strict_metrics(y_arr[mask_lt40], p_arr[mask_lt40], t)
            for t in (0.50, 0.80, 0.90)
        }
        ge40_metrics[sname] = {
            f"t_{t:.2f}": compute_strict_metrics(y_arr[mask_ge40], p_arr[mask_ge40], t)
            for t in (0.50, 0.80, 0.90)
        }

    return {
        "protein_coverage": coverage_stats,
        "transcript_leakage": transcript_leakage,
        "v13b_balanced_lt40pct_identity": lt40_metrics,
        "v13b_balanced_ge40pct_identity": ge40_metrics,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Phase 5.1 Follow-Up Verification Audit.")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--diamond_bin", default="/home/macatamo/keshav/v13_orthology_pipeline/.venv/bin/diamond")
    parser.add_argument("--n_workers", type=int, default=72)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Running Phase 5.1 follow-up audit on device=%s, n_workers=%d", device, args.n_workers)
    data_root = v12_fix.detect_data_root(args.data_root)

    # Load Phase 5.1 results for consistency verification
    p51_res = json.loads((THIS_DIR / "phase5_1_results.json").read_text(encoding="utf-8"))

    # Load cached datasets & manifest
    with (PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_curated_pooled.pkl").open("rb") as fh:
        curated_recs: List[Dict[str, Any]] = pickle.load(fh)
    with (PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_ensembl_val.pkl").open("rb") as fh:
        val_recs_by_sp: Dict[str, List[Dict[str, Any]]] = pickle.load(fh)
    zero_m = json.loads((PIPE_ROOT / "00_existing_data_audit" / "v13_zero_leakage_manifest.json").read_text(encoding="utf-8"))
    tr_tids = set(zero_m["train_transcripts"])
    va_tids = set(zero_m["val_transcripts"])
    te_tids = set(zero_m["test_transcripts"])

    # Load V13-B_Balanced checkpoint
    m_v13b_bal, ck_v13b_bal = load_ckpt(THIS_DIR / "v13b_balanced_best.pth", device)

    # Build exact 9 evaluation slices
    rec_by_gmid = {r["gene_model_id"]: r for r in curated_recs}
    slice_records: Dict[str, List[Dict[str, Any]]] = {}
    for bname, csv_p in [
        ("curated_placental_disjoint", data_root / "Training_data" / "test_curated.csv"),
        ("non_placental_disjoint", data_root / "non_placental_training_data" / "test_non_placental_v3.csv"),
    ]:
        gmids = pd.read_csv(csv_p, usecols=["gene_model_id", "transcript_id"]).drop_duplicates("gene_model_id")
        gmids = gmids[gmids["transcript_id"].isin(te_tids)]
        slice_records[bname] = [rec_by_gmid[g] for g in gmids["gene_model_id"] if g in rec_by_gmid]

    slice_probs: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}
    for bname in ("curated_placental_disjoint", "non_placental_disjoint"):
        recs = slice_records[bname]
        clocks = vf.build_calibrated_clocks(recs, by_species=True)
        y = np.array([r["label"] for r in recs], dtype=np.int64)
        Xbb, cbb, Vbb, _, _ = preprocess_v13_matrices(recs, "v13b", clocks, fit=False, prep=ck_v13b_bal["prep"])
        pbb = predict_probs(m_v13b_bal, Xbb, cbb, Vbb, y, device)
        slice_probs[bname] = (y, pbb, [r["transcript_id"] for r in recs])

    pooled_recs, pooled_y, pooled_p, pooled_tids = [], [], [], []
    for sp in ("rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"):
        recs = val_recs_by_sp[sp]
        slice_records[f"val_{sp}"] = recs
        clocks = vf.build_calibrated_clocks(recs, by_species=False)
        y = np.array([r["label"] for r in recs], dtype=np.int64)
        Xbb, cbb, Vbb, _, _ = preprocess_v13_matrices(recs, "v13b", clocks, fit=False, prep=ck_v13b_bal["prep"])
        pbb = predict_probs(m_v13b_bal, Xbb, cbb, Vbb, y, device)
        tids = [r["transcript_id"] for r in recs]
        slice_probs[f"val_{sp}"] = (y, pbb, tids)
        pooled_recs.extend(recs)
        pooled_y.extend(y.tolist())
        pooled_p.extend(pbb.tolist())
        pooled_tids.extend(tids)

    slice_records["val_6sp_pooled"] = pooled_recs
    slice_probs["val_6sp_pooled"] = (np.array(pooled_y, dtype=np.int64), np.array(pooled_p, dtype=np.float64), pooled_tids)

    # Part 1: Strict Paralog-Safety Table & consistency assertion at t=0.50
    paralog_safety_table: Dict[str, Any] = {}
    ordered_slices = [
        "curated_placental_disjoint",
        "non_placental_disjoint",
        "val_rn6",
        "val_bisBis1",
        "val_myoLuc2",
        "val_phyCat1",
        "val_monDom5",
        "val_ornAna2",
        "val_6sp_pooled",
    ]
    for sname in ordered_slices:
        y_arr, p_arr, _ = slice_probs[sname]
        paralog_safety_table[sname] = {
            f"t_{t:.2f}": compute_strict_metrics(y_arr, p_arr, t)
            for t in (0.50, 0.80, 0.90)
        }
        ref_t050 = p51_res["benchmarks"][sname]["v13b_balanced_t050"]
        got_t050 = paralog_safety_table[sname]["t_0.50"]
        for fld in ("tp", "tn", "fp", "fn"):
            if got_t050[fld] != ref_t050[fld]:
                raise RuntimeError(f"Mismatch on {sname} {fld}: got {got_t050[fld]} vs saved {ref_t050[fld]}")
    logger.info("Part 1 verified: all 9 slices match phase5_1_results.json t=0.50 confusion matrices identically.")

    # Part 2A: Export Archived ALOX12B & PLA2G2F as TSV + check HLturTru3 in ALOX12B FASTA
    arch = p51_res["skin_replay"]["archived_alox12b_pla2g2f"]
    arch_rows = arch.get("ALOX12B", []) + arch.get("PLA2G2F", [])
    arch_tsv = THIS_DIR / "archived_alox12b_pla2g2f.tsv"
    if arch_rows:
        pd.DataFrame(arch_rows).to_csv(arch_tsv, sep="\t", index=False)
    alox_fa = Path("/home/macatamo/keshav/virag_pipeline/output_curated_modules/fasta/ENST00000647874.fa")
    alox_ids = [r.id for r in SeqIO.parse(str(alox_fa), "fasta")] if alox_fa.exists() else []
    alox_hl_tur = "HLturTru3" in alox_ids

    # Part 2B: Score GPAM, GPAT4, LPIN1 with OrthologyGate (V13-B_Balanced)
    bundle_dir = EVAL_DIR / "skin_replay_bundle"
    exon_lens = load_exon_lengths(bundle_dir, data_root)
    dmnd_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane.dmnd"
    self_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_self_paralogs.tsv"
    gate_bal = og.OrthologyGate(
        str(THIS_DIR / "v13b_balanced_best.pth"),
        str(dmnd_p),
        str(self_p),
        diamond_bin=args.diamond_bin,
        n_threads=args.n_workers,
        device=str(device),
        variant="v13b",
    )

    sebum_root = Path("/home/macatamo/keshav/virag_pipeline/output_skin_candidates_sebum_relax_projection_20261120/parts")
    sebum_genes = [
        ("GPAM", "ENST00000348367"),
        ("GPAT4", "ENST00000396987"),
        ("LPIN1", "ENST00000674199"),
    ]
    sebum_rows_all: List[Dict[str, Any]] = []
    sebum_summary: Dict[str, Any] = {}
    for gname, gtid in sebum_genes:
        fa_p = sebum_root / gtid / "fasta" / f"{gtid}.fa"
        if not fa_p.exists():
            raise FileNotFoundError(f"Missing sebum FASTA: {fa_p}")
        if gtid not in exon_lens:
            raise KeyError(f"Missing exon lengths for {gname} ({gtid})")
        seqs = {r.id: str(r.seq) for r in SeqIO.parse(str(fa_p), "fasta")}
        ungapped_hg38 = len(seqs["hg38"].replace("-", ""))
        if sum(exon_lens[gtid]) != ungapped_hg38:
            raise RuntimeError(f"Exon len sum mismatch for {gname} ({gtid}): {sum(exon_lens[gtid])} vs {ungapped_hg38}")
        grecs = extract_single_gene_fasta_records(gname, gtid, fa_p, exon_lens[gtid], data_root, args.n_workers)
        grows = gate_bal.score_and_gate_records(grecs)
        for row in grows:
            row["gene"] = gname
        sebum_rows_all.extend(grows)
        act_counts = dict(Counter(r["action"] for r in grows))
        non_pass = [r for r in grows if r["action"] != "PASS_ORTHOLOG"]
        sebum_summary[gname] = {
            "transcript_id": gtid,
            "n_scored": len(grows),
            "action_counts": act_counts,
            "non_pass_rows": non_pass,
        }
        logger.info("Sebum %s (%s): n=%d actions=%s", gname, gtid, len(grows), act_counts)

    sebum_tsv = THIS_DIR / "sebum_controls_v13b_balanced_gate.tsv"
    pd.DataFrame(sebum_rows_all).to_csv(sebum_tsv, sep="\t", index=False)

    # Part 2C: Suite 5 Skin Replay action breakdowns from skin_replay_v13b_balanced_gate.tsv
    skin_df = pd.read_csv(THIS_DIR / "skin_replay_v13b_balanced_gate.tsv", sep="\t", keep_default_na=False)
    pof1b_df = skin_df[skin_df["gene"] == "POF1B"]
    fa_7 = ["ornAna2", "sarHar1", "HLphaCin1", "eriEur2", "sorAra2", "dasNov3", "HLproCap2"]
    fa_df = skin_df[skin_df["species"].isin(fa_7)]

    suite5_breakdowns = {
        "pof1b_total": int(len(pof1b_df)),
        "pof1b_action_counts": pof1b_df["action"].value_counts().to_dict(),
        "pof1b_by_case_actions": {
            cid: grp["action"].value_counts().to_dict()
            for cid, grp in pof1b_df.groupby("case_id")
        },
        "distant_7taxa_total": int(len(fa_df)),
        "distant_7taxa_action_counts": fa_df["action"].value_counts().to_dict(),
        "distant_7taxa_v12_flagged": int((fa_df["projection_below_cutoff"].astype(str) == "True").sum()),
        "distant_7taxa_per_species": {
            sp: {
                "n": int(len(grp)),
                "v12_flagged": int((grp["projection_below_cutoff"].astype(str) == "True").sum()),
                "actions": grp["action"].value_counts().to_dict(),
            }
            for sp, grp in fa_df.groupby("species")
        },
        "sebum_controls": sebum_summary,
        "alox12b_HLturTru3_in_fasta": alox_hl_tur,
        "alox12b_fasta_seq_count": len(alox_ids),
    }

    # Part 3: Sequence-Homology Leakage Audit via diamond blastp
    homology_audit = run_homology_audit(
        tr_tids=tr_tids,
        va_tids=va_tids,
        slice_records=slice_records,
        slice_probs=slice_probs,
        diamond_bin=args.diamond_bin,
        n_workers=args.n_workers,
    )

    out_json = {
        "strict_paralog_safety_table": paralog_safety_table,
        "suite5_breakdowns": suite5_breakdowns,
        "homology_leakage_audit": homology_audit,
    }
    (THIS_DIR / "phase5_1_followup_audit.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    logger.info("Phase 5.1 follow-up audit complete.")


if __name__ == "__main__":
    main()
