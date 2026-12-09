#!/usr/bin/env python3
# requires: torch>=2.0, xgboost>=2.0, lightgbm>=4.0, scikit-learn>=1.3, pandas>=2.0, numpy>=1.24
"""
run_phase2_quickwins_and_baselines.py — Phase 2:
  1. Build Human MANE DIAMOND DB & Human-vs-Human self-paralog table.
  2. Verify Patched V12 Batch-Gated Blind Dual-Expert (E1+V3 on d_genome) vs
     Clade-Guided V12, Standalone E1, Standalone V3, and Per-Gene Blind V12.
  3. Train & evaluate external baselines on zero-leakage split:
     - XGBoost
     - LightGBM
     - Sequence-Only DIAMOND RBH / delta_paralog
  4. Summarize existing mm10 catalog baseline.
"""

import argparse
import csv
import json
import logging
import os
import pickle
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

THIS_DIR = Path(__file__).resolve().parent
PIPE_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

import exon_confidence_profiler_v12_fixed as v12_fix

SEED = 42
logger = logging.getLogger("phase2")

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


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.50) -> Dict[str, Any]:
    preds = (y_prob >= thresh).astype(int)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()]
    return {
        "n": int(len(y_true)),
        "auc": round(auc, 5),
        "acc": round(float(accuracy_score(y_true, preds)), 5),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "prec": round(float(precision_score(y_true, preds, zero_division=0)), 5),
        "rec": round(float(recall_score(y_true, preds, zero_division=0)), 5),
        "spec": round(float(tn / max(tn + fp, 1)), 5),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def translate_aligned_query(seqs: List[str]) -> str:
    dna = "".join(s.replace("-", "") for s in seqs)
    aa = []
    n = len(dna) - (len(dna) % 3)
    for i in range(0, n, 3):
        c = dna[i : i + 3].upper()
        res = CODON_TABLE.get(c, "X")
        if res == "*" and i >= n - 3:
            break
        aa.append("X" if res == "*" else res)
    return "".join(aa)


def build_diamond_db_and_self_paralogs(diamond_bin: str, n_threads: int) -> Tuple[Path, Dict[str, Dict[str, Any]]]:
    fa_path = THIS_DIR / "human_mane_proteins.fa"
    dmnd_path = THIS_DIR / "human_mane.dmnd"
    self_tsv = THIS_DIR / "human_self_paralogs.tsv"

    if not dmnd_path.exists():
        logger.info("Building DIAMOND DB -> %s", dmnd_path)
        subprocess.run([diamond_bin, "makedb", "--in", str(fa_path), "-d", str(dmnd_path.with_suffix(""))], check=True)

    if not self_tsv.exists():
        logger.info("Running Human-vs-Human self-paralog DIAMOND search (%d threads)...", n_threads)
        raw_out = THIS_DIR / "_human_self_hits.tsv"
        subprocess.run(
            [
                diamond_bin, "blastp",
                "-d", str(dmnd_path),
                "-q", str(fa_path),
                "-o", str(raw_out),
                "--sensitive",
                "--max-target-seqs", "25",
                "--threads", str(n_threads),
                "--outfmt", "6", "qseqid", "sseqid", "pident", "length", "bitscore", "evalue",
            ],
            check=True,
        )
        # Load ENSG map to ignore same-gene isoforms if any
        enst_to_ensg: Dict[str, str] = {}
        meta_p = THIS_DIR / "enst_to_meta.tsv"
        if meta_p.exists():
            with meta_p.open("r", encoding="utf-8") as fh:
                next(fh)
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        enst_to_ensg[parts[0]] = parts[1]

        self_bs: Dict[str, float] = {}
        best_para: Dict[str, Tuple[str, float, float]] = {}
        with raw_out.open("r", encoding="utf-8") as fh:
            for line in fh:
                q, s, pident_s, _, bs_s, _ = line.rstrip("\n").split("\t")
                pident = float(pident_s)
                bs = float(bs_s)
                if q == s:
                    self_bs[q] = max(self_bs.get(q, 0.0), bs)
                else:
                    qg = enst_to_ensg.get(q, q)
                    sg = enst_to_ensg.get(s, s)
                    if qg != "NA" and qg == sg:
                        continue
                    prev = best_para.get(q)
                    if prev is None or bs > prev[1]:
                        best_para[q] = (s, bs, pident)

        all_ids = sorted(set(self_bs.keys()) | set(enst_to_ensg.keys()))
        with self_tsv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(["enst_id", "self_bitscore", "best_paralog_enst", "best_paralog_bitscore", "best_paralog_pident", "is_tandem_family_caution"])
            for tid in all_ids:
                sb = self_bs.get(tid, 0.0)
                bp_id, bp_bs, bp_pid = best_para.get(tid, ("NONE", 0.0, 0.0))
                tandem = 1 if bp_pid >= 85.0 else 0
                w.writerow([tid, f"{sb:.1f}", bp_id, f"{bp_bs:.1f}", f"{bp_pid:.2f}", tandem])
        raw_out.unlink(missing_ok=True)

    self_map: Dict[str, Dict[str, Any]] = {}
    with self_tsv.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            self_map[r["enst_id"]] = {
                "self_bitscore": float(r["self_bitscore"]),
                "best_paralog_enst": r["best_paralog_enst"],
                "best_paralog_bitscore": float(r["best_paralog_bitscore"]),
                "best_paralog_pident": float(r["best_paralog_pident"]),
                "is_tandem_family_caution": int(r["is_tandem_family_caution"]),
            }
    logger.info("Loaded human self-paralog table: %d entries", len(self_map))
    return dmnd_path, self_map


def run_diamond_eval_on_csvs(
    datasets: Dict[str, Tuple[Path, bool]],
    dmnd_path: Path,
    self_map: Dict[str, Dict[str, Any]],
    diamond_bin: str,
    n_threads: int,
) -> Dict[str, Any]:
    """Run sequence-only DIAMOND reverse-search orthology baseline on eval datasets."""
    out_results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for name, (csv_path, has_gmid) in datasets.items():
            df = pd.read_csv(csv_path, dtype={"transcript_id": str, "species": str, "ref_seq": str, "query_seq": str}, keep_default_na=False)
            if not has_gmid:
                df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
                df["exon_number"] = pd.to_numeric(df["exon_number"], errors="coerce").fillna(0).astype(int)
                grp_ts = df.groupby(["transcript_id", "species"])
                is_new_lbl = grp_ts["label"].diff().fillna(0) != 0
                is_drop_exon = grp_ts["exon_number"].diff().fillna(1) <= 0
                df["instance_idx"] = (is_new_lbl | is_drop_exon).groupby([df["transcript_id"], df["species"]]).cumsum()
                lbl_tag = df["label"].astype(str).map({"1": "ortho", "0": "para"}).fillna("unk")
                df["gene_model_id"] = df["transcript_id"] + "_" + df["species"] + "_" + lbl_tag + "_" + df["instance_idx"].astype(str)

            df["exon_num_int"] = pd.to_numeric(df["exon_number"], errors="coerce").fillna(0).astype(int)
            df = df.sort_values(["gene_model_id", "exon_num_int"])

            q_fa = Path(td) / f"{name}.fa"
            model_meta: List[Tuple[str, str, int]] = []
            with q_fa.open("w", encoding="utf-8") as ffa:
                for gmid, grp in df.groupby("gene_model_id", sort=False):
                    tid = grp["transcript_id"].iloc[0]
                    lbl = int(grp["label"].iloc[0])
                    aa = translate_aligned_query(grp["query_seq"].tolist())
                    model_meta.append((gmid, tid, lbl))
                    if len(aa) >= 5:
                        ffa.write(f">{gmid}\n{aa}\n")

            hits_tsv = Path(td) / f"{name}_hits.tsv"
            subprocess.run(
                [
                    diamond_bin, "blastp",
                    "-d", str(dmnd_path),
                    "-q", str(q_fa),
                    "-o", str(hits_tsv),
                    "--fast",
                    "--max-target-seqs", "15",
                    "--threads", str(n_threads),
                    "--outfmt", "6", "qseqid", "sseqid", "bitscore",
                ],
                check=True,
            )

            hits_by_q: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
            with hits_tsv.open("r", encoding="utf-8") as fh:
                for line in fh:
                    q, s, bs_s = line.rstrip("\n").split("\t")
                    hits_by_q[q].append((s, float(bs_s)))

            y_true = np.array([m[2] for m in model_meta], dtype=np.int64)
            rbh_pred = np.zeros(len(model_meta), dtype=np.int64)
            delta_scores = np.zeros(len(model_meta), dtype=np.float32)

            for i, (gmid, tid, _) in enumerate(model_meta):
                hl = sorted(hits_by_q.get(gmid, []), key=lambda x: -x[1])
                if not hl:
                    delta_scores[i] = -1.0
                    continue
                target_bs = next((bs for s, bs in hl if s == tid), 0.0)
                best_other_bs = max((bs for s, bs in hl if s != tid), default=0.0)
                top_s = hl[0][0]
                delta = (target_bs - best_other_bs) / max(target_bs, 1.0) if target_bs > 0 else -1.0
                delta_scores[i] = delta
                if top_s == tid and delta > 0:
                    rbh_pred[i] = 1

            # Map delta_scores into [0, 1] probability-like score for AUC + threshold 0.50 on RBH
            auc = float(roc_auc_score(y_true, delta_scores)) if len(np.unique(y_true)) > 1 else float("nan")
            tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, rbh_pred, labels=[0, 1]).ravel()]
            out_results[name] = {
                "n": int(len(y_true)),
                "auc_delta": round(auc, 5),
                "f1": round(float(f1_score(y_true, rbh_pred, zero_division=0)), 5),
                "prec": round(float(precision_score(y_true, rbh_pred, zero_division=0)), 5),
                "rec": round(float(recall_score(y_true, rbh_pred, zero_division=0)), 5),
                "spec": round(float(tn / max(tn + fp, 1)), 5),
                "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            }
            logger.info("DIAMOND RBH [%s]: F1=%.4f AUC=%.4f TP=%d TN=%d FP=%d FN=%d",
                        name, out_results[name]["f1"], out_results[name]["auc_delta"], tp, tn, fp, fn)
    return out_results


def aggregate_model_features_for_trees(
    X_raw: List[np.ndarray],
    d_raw: np.ndarray,
    V_raw: List[np.ndarray],
) -> np.ndarray:
    """Aggregate variable-length exon features into fixed-width transcript vectors for XGBoost/LightGBM."""
    rows = []
    for x, d, vm in zip(X_raw, d_raw, V_raw):
        # x shape: (n_exons, 22)
        with np.errstate(all="ignore"):
            mean_v = np.nanmean(x, axis=0)
            std_v = np.nanstd(x, axis=0)
            min_v = np.nanmin(x, axis=0)
            max_v = np.nanmax(x, axis=0)
            vm_mean = np.nanmean(vm, axis=0)
        feat = np.concatenate([mean_v, std_v, min_v, max_v, vm_mean, [float(d), float(len(x))]])
        rows.append(feat)
    return np.array(rows, dtype=np.float32)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Phase 2: Patched V12 + External Baselines.")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--diamond_bin", default="/home/macatamo/keshav/v13_orthology_pipeline/.venv/bin/diamond")
    parser.add_argument("--n_workers", type=int, default=40)
    args = parser.parse_args()

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(12)

    data_root = v12_fix.detect_data_root(args.data_root)
    v12_mod = v12_fix.load_v12_modules(data_root)
    device = torch.device("cpu")

    # 1. DIAMOND DB + Self-Paralog Table
    dmnd_path, self_map = build_diamond_db_and_self_paralogs(args.diamond_bin, min(args.n_workers, 40))

    # 2. Load V12 checkpoints (E1 + V3)
    ckpt_e1 = torch.load(str(data_root / "dl_model" / "v12" / "dl_v12_best_seed.pth"), map_location=device, weights_only=False)
    m_e1 = v12_mod.DistanceMarginExonRNN(input_dim=21, hidden_dim=128, num_layers=2, dropout=0.2, macro_dim=4, tau=0.10, veto_idx=v12_mod.VETO_IDX)
    m_e1.load_state_dict(ckpt_e1["model_state_dict"])
    m_e1.eval()

    ckpt_v3 = torch.load(str(data_root / "dl_model" / "v12" / "dl_v12_v3_best_seed.pth"), map_location=device, weights_only=False)
    m_v3 = v12_mod.DistanceMarginExonRNN(input_dim=21, hidden_dim=128, num_layers=2, dropout=0.2, macro_dim=4, tau=0.10, veto_idx=v12_mod.VETO_IDX)
    m_v3.load_state_dict(ckpt_v3["model_state_dict"])
    m_v3.eval()

    # 3. Evaluate V12 variants on Eval Benchmarks
    eval_specs: Dict[str, Tuple[Path, bool, str]] = {
        "curated_placental_test": (data_root / "Training_data" / "test_curated.csv", True, "placental"),
        "non_placental_test": (data_root / "non_placental_training_data" / "test_non_placental_v3.csv", True, "non_placental"),
    }
    val_sp = ["rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"]
    for sp in val_sp:
        clade_gt = "non_placental" if sp in ("monDom5", "ornAna2") else "placental"
        eval_specs[f"val_{sp}"] = (data_root / "ensembl_validation" / f"raw_validation_data_{sp}.csv", False, clade_gt)

    v12_quickwin_results: Dict[str, Any] = {}
    extracted_eval_cache: Dict[str, Tuple[List[str], List[np.ndarray], np.ndarray, np.ndarray, List[np.ndarray]]] = {}

    for ename, (epath, is_curated, gt_clade) in eval_specs.items():
        if is_curated:
            m_ids, X_raw, d_raw, y_raw, V_raw = v12_mod.extract_curated_data(str(epath), n_workers=args.n_workers)
        else:
            sp = ename.replace("val_", "")
            m_ids, X_raw, d_raw, y_raw, V_raw = v12_mod.extract_species_validation(str(epath), sp, n_workers=args.n_workers)
        extracted_eval_cache[ename] = (m_ids, X_raw, d_raw, y_raw, V_raw)

        res_e: Dict[str, Any] = {}
        # Standalone E1
        df_e1, _ = v12_fix.profile_gene_models_v12_fixed(m_e1, ckpt_e1, X_raw, d_raw, V_raw, y_raw, m_ids, device, v12_mod, clade="placental")
        res_e["v12_standalone_E1"] = compute_metrics(y_raw, df_e1["p_transcript"].values)
        # Standalone V3
        df_v3, _ = v12_fix.profile_gene_models_v12_fixed(m_v3, ckpt_v3, X_raw, d_raw, V_raw, y_raw, m_ids, device, v12_mod, clade="placental")
        res_e["v12_standalone_V3"] = compute_metrics(y_raw, df_v3["p_transcript"].values)
        # Clade-guided E1+V3
        df_cg, _ = v12_fix.profile_gene_models_v12_fixed(m_e1, ckpt_e1, X_raw, d_raw, V_raw, y_raw, m_ids, device, v12_mod, model_non=m_v3, ckpt_non=ckpt_v3, clade=gt_clade)
        res_e["v12_clade_guided_E1_V3"] = compute_metrics(y_raw, df_cg["p_transcript"].values)
        # Per-gene blind (old d_raw gate)
        df_pg, _ = v12_fix.profile_gene_models_v12_fixed(m_e1, ckpt_e1, X_raw, d_raw, V_raw, y_raw, m_ids, device, v12_mod, model_non=m_v3, ckpt_non=ckpt_v3, clade="per_gene_blind")
        res_e["v12_per_gene_blind_E1_V3"] = compute_metrics(y_raw, df_pg["p_transcript"].values)
        # Patched Batch-Gated Blind (p25 d_genome)
        df_bg25, meta25 = v12_fix.profile_gene_models_v12_fixed(m_e1, ckpt_e1, X_raw, d_raw, V_raw, y_raw, m_ids, device, v12_mod, model_non=m_v3, ckpt_non=ckpt_v3, clade="batch_blind", d_genome_stat="p25")
        res_e["v12_batch_blind_p25_E1_V3"] = compute_metrics(y_raw, df_bg25["p_transcript"].values) | {"d_genome_p25": round(meta25["d_genome"], 4), "g_batch": round(meta25["g_batch"], 4)}
        # Sensitivity: median d_genome
        df_bg50, meta50 = v12_fix.profile_gene_models_v12_fixed(m_e1, ckpt_e1, X_raw, d_raw, V_raw, y_raw, m_ids, device, v12_mod, model_non=m_v3, ckpt_non=ckpt_v3, clade="batch_blind", d_genome_stat="median")
        res_e["v12_batch_blind_median_E1_V3"] = compute_metrics(y_raw, df_bg50["p_transcript"].values) | {"d_genome_median": round(meta50["d_genome"], 4), "g_batch": round(meta50["g_batch"], 4)}

        v12_quickwin_results[ename] = res_e
        logger.info(
            "V12 QuickWin [%s] d_p25=%.3f (g=%.3f): CladeGuided F1=%.4f | BatchBlind(p25) F1=%.4f | PerGeneBlind F1=%.4f",
            ename, meta25["d_genome"], meta25["g_batch"],
            res_e["v12_clade_guided_E1_V3"]["f1"],
            res_e["v12_batch_blind_p25_E1_V3"]["f1"],
            res_e["v12_per_gene_blind_E1_V3"]["f1"],
        )

    # Pooled 6-species validation summary
    pooled_6sp: Dict[str, Any] = {}
    for k in ("v12_standalone_E1", "v12_standalone_V3", "v12_clade_guided_E1_V3", "v12_per_gene_blind_E1_V3", "v12_batch_blind_p25_E1_V3", "v12_batch_blind_median_E1_V3"):
        tp = sum(v12_quickwin_results[f"val_{sp}"][k]["tp"] for sp in val_sp)
        tn = sum(v12_quickwin_results[f"val_{sp}"][k]["tn"] for sp in val_sp)
        fp = sum(v12_quickwin_results[f"val_{sp}"][k]["fp"] for sp in val_sp)
        fn = sum(v12_quickwin_results[f"val_{sp}"][k]["fn"] for sp in val_sp)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        pooled_6sp[k] = {"n": tp + tn + fp + fn, "f1": round(f1, 5), "prec": round(prec, 5), "rec": round(rec, 5), "spec": round(tn / max(tn + fp, 1), 5), "tp": tp, "tn": tn, "fp": fp, "fn": fn}
    v12_quickwin_results["val_6sp_pooled"] = pooled_6sp

    # 4. External Baselines: XGBoost & LightGBM on zero-leakage manifest
    zero_m = json.loads((PIPE_ROOT / "00_existing_data_audit" / "v13_zero_leakage_manifest.json").read_text(encoding="utf-8"))
    tr_tids = set(zero_m["train_transcripts"])
    va_tids = set(zero_m["val_transcripts"])

    # Load train_curated + train_non_placental_v3 for tree baseline training (filtered strictly to tr_tids / va_tids)
    tr_pl_ids, X_tr_pl, d_tr_pl, y_tr_pl, V_tr_pl = v12_mod.extract_curated_data(str(data_root / "Training_data" / "train_curated.csv"), n_workers=args.n_workers)
    tr_np_ids, X_tr_np, d_tr_np, y_tr_np, V_tr_np = v12_mod.extract_curated_data(str(data_root / "non_placental_training_data" / "train_non_placental_v3.csv"), n_workers=args.n_workers)

    seen_gmids: Set[str] = set()
    X_tree_tr, y_tree_tr, X_tree_va, y_tree_va = [], [], [], []
    for m_ids, X_l, d_l, y_l, V_l in ((tr_pl_ids, X_tr_pl, d_tr_pl, y_tr_pl, V_tr_pl), (tr_np_ids, X_tr_np, d_tr_np, y_tr_np, V_tr_np)):
        feats_mat = aggregate_model_features_for_trees(X_l, d_l, V_l)
        for idx, gmid in enumerate(m_ids):
            if gmid in seen_gmids:
                continue
            seen_gmids.add(gmid)
            tid = str(gmid).split("_")[0]
            if tid in tr_tids:
                X_tree_tr.append(feats_mat[idx])
                y_tree_tr.append(int(y_l[idx]))
            elif tid in va_tids:
                X_tree_va.append(feats_mat[idx])
                y_tree_va.append(int(y_l[idx]))

    X_tr_arr = np.array(X_tree_tr, dtype=np.float32)
    y_tr_arr = np.array(y_tree_tr, dtype=np.int64)
    X_va_arr = np.array(X_tree_va, dtype=np.float32)
    y_va_arr = np.array(y_tree_va, dtype=np.int64)

    tree_imputer = SimpleImputer(strategy="median")
    X_tr_imp = tree_imputer.fit_transform(X_tr_arr)
    X_va_imp = tree_imputer.transform(X_va_arr)

    logger.info("Training XGBoost baseline (N_train=%d, N_val=%d, n_jobs=%d)...", len(X_tr_imp), len(X_va_imp), args.n_workers)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        n_jobs=args.n_workers, random_state=SEED, eval_metric="logloss", early_stopping_rounds=30,
    )
    xgb_clf.fit(X_tr_imp, y_tr_arr, eval_set=[(X_va_imp, y_va_arr)], verbose=False)

    logger.info("Training LightGBM baseline (N_train=%d, N_val=%d, n_jobs=%d)...", len(X_tr_imp), len(X_va_imp), args.n_workers)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=500, num_leaves=63, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        n_jobs=args.n_workers, random_state=SEED, verbose=-1,
    )
    lgb_clf.fit(X_tr_imp, y_tr_arr, eval_set=[(X_va_imp, y_va_arr)], callbacks=[lgb.early_stopping(30, verbose=False)])

    with (THIS_DIR / "tree_baselines.pkl").open("wb") as fh:
        pickle.dump({"imputer": tree_imputer, "xgb": xgb_clf, "lgb": lgb_clf}, fh)

    tree_results: Dict[str, Any] = {}
    for ename, (m_ids, X_raw, d_raw, y_raw, V_raw) in extracted_eval_cache.items():
        X_ev = tree_imputer.transform(aggregate_model_features_for_trees(X_raw, d_raw, V_raw))
        tree_results[ename] = {
            "xgboost": compute_metrics(y_raw, xgb_clf.predict_proba(X_ev)[:, 1]),
            "lightgbm": compute_metrics(y_raw, lgb_clf.predict_proba(X_ev)[:, 1]),
        }

    # 5. Sequence-Only DIAMOND RBH Baseline
    dmnd_datasets = {k: (v[0], v[1]) for k, v in eval_specs.items()}
    diamond_results = run_diamond_eval_on_csvs(dmnd_datasets, dmnd_path, self_map, args.diamond_bin, args.n_workers)

    # 6. Existing mm10 summary
    mm10_sum_path = data_root / "mm10_eval_data" / "mm10_dual_experts_comprehensive_summary.json"
    mm10_baseline = json.loads(mm10_sum_path.read_text(encoding="utf-8")) if mm10_sum_path.exists() else {}

    phase2_out = {
        "seed": SEED,
        "v12_quickwins": v12_quickwin_results,
        "tree_baselines": tree_results,
        "diamond_rbh_baseline": diamond_results,
        "mm10_existing_summary": mm10_baseline,
    }
    (THIS_DIR / "phase2_results.json").write_text(json.dumps(phase2_out, indent=2), encoding="utf-8")

    # Write concise Phase 2 Markdown Report
    md = ["# Phase 2: V12 Batch-Gate Quick Wins & External Baselines\n"]
    md.append("## 1. Patched V12 Batch-Gated Blind Dual-Expert (`E1 + V3` on `d_genome`)\n")
    md.append("| Dataset | d_genome (p25) | g_batch | Standalone E1 F1 | Standalone V3 F1 | Clade-Guided E1+V3 F1 | Per-Gene Blind F1 | Batch-Blind (p25) F1 (FP/FN) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for ename, r in v12_quickwin_results.items():
        if ename == "val_6sp_pooled":
            continue
        bb = r["v12_batch_blind_p25_E1_V3"]
        md.append(
            f"| {ename} | {bb['d_genome_p25']:.4f} | {bb['g_batch']:.4f} "
            f"| {r['v12_standalone_E1']['f1']:.4f} | {r['v12_standalone_V3']['f1']:.4f} "
            f"| {r['v12_clade_guided_E1_V3']['f1']:.4f} | {r['v12_per_gene_blind_E1_V3']['f1']:.4f} "
            f"| **{bb['f1']:.4f}** ({bb['fp']}/{bb['fn']}) |"
        )
    p6 = v12_quickwin_results["val_6sp_pooled"]
    md.append(
        f"| **6-Species Pooled** | — | — | {p6['v12_standalone_E1']['f1']:.4f} | {p6['v12_standalone_V3']['f1']:.4f} "
        f"| {p6['v12_clade_guided_E1_V3']['f1']:.4f} | {p6['v12_per_gene_blind_E1_V3']['f1']:.4f} "
        f"| **{p6['v12_batch_blind_p25_E1_V3']['f1']:.4f}** ({p6['v12_batch_blind_p25_E1_V3']['fp']}/{p6['v12_batch_blind_p25_E1_V3']['fn']}) |"
    )

    md.append("\n## 2. External Baselines (Zero-Leakage XGBoost, LightGBM, DIAMOND RBH)\n")
    md.append("| Dataset | XGBoost F1 (AUC) | LightGBM F1 (AUC) | DIAMOND RBH F1 (AUC_delta) |")
    md.append("|---|---:|---:|---:|")
    for ename in eval_specs:
        xr = tree_results[ename]["xgboost"]
        lr = tree_results[ename]["lightgbm"]
        dr = diamond_results[ename]
        md.append(
            f"| {ename} | {xr['f1']:.4f} ({xr['auc']:.4f}) | {lr['f1']:.4f} ({lr['auc']:.4f}) | {dr['f1']:.4f} ({dr['auc_delta']:.4f}) |"
        )

    (THIS_DIR / "PHASE2_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (THIS_DIR / "PHASE2_DONE").write_text("OK\n", encoding="utf-8")
    logger.info("Phase 2 complete!")


if __name__ == "__main__":
    main()
