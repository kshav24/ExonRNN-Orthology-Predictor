#!/usr/bin/env python3
# requires: torch>=2.0, xgboost>=2.0, lightgbm>=4.0, scikit-learn>=1.3, pandas>=2.0, numpy>=1.24, biopython>=1.81
"""
run_phase5_forensic_eval.py — Comprehensive 5-Suite Forensic Audit (Phase 5).

Compares:
  1. V12 Standalone E1
  2. V12 Standalone V3
  3. V12 Clade-Guided Dual-Expert (E1 + V3)
  4. V12 Patched Blind Batch-Gated Dual-Expert (E1 + V3, d_genome)
  5. External Baselines: XGBoost & LightGBM (t=0.50 AND Val-Tuned Threshold) + DIAMOND RBH
  6. V13-A (Unified + Dual-Expert check)
  7. V13-B (Unified)

Across:
  Suite 1: Curated Placental Test (Original N=14,797 + Zero-Leakage Disjoint Subset)
  Suite 2: Non-Placental Outgroup Benchmark (sarHar1, monDom5, ornAna1 + Pooled, Full + Disjoint)
  Suite 3: Ensembl 6-Species Validation (rn6, bisBis1, myoLuc2, phyCat1, monDom5, ornAna2 + Pooled)
  Suite 4: Mouse mm10 Full Catalog (N=88,870: one2one, one2many, many2many, Global)
  Suite 5: Real-World 94-Mammal Skin Audit Replay (3,216 sequences + POF1B)
"""

import argparse
import json
import logging
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

os.environ["CUDA_VISIBLE_DEVICES"] = ""

THIS_DIR = Path(__file__).resolve().parent
PIPE_ROOT = THIS_DIR.parent
sys.path.insert(0, str(PIPE_ROOT / "02_v12_quickwins_and_baselines"))
sys.path.insert(0, str(PIPE_ROOT / "03_v13_model"))
sys.path.insert(0, str(PIPE_ROOT / "04_geneloss_orthology_gate"))

import exon_confidence_profiler_v12_fixed as v12_fix
import orthology_gate as og
import v13_features as vf
from train_v13 import eval_v13_model, preprocess_v13_matrices
from v13_model import V13ExonRNN

SEED = 42
logger = logging.getLogger("phase5_forensic")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.50) -> Dict[str, Any]:
    preds = (y_prob >= thresh).astype(int)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()]
    return {
        "n": int(len(y_true)),
        "threshold": round(float(thresh), 4),
        "auc": round(auc, 5),
        "acc": round(float(accuracy_score(y_true, preds)), 5),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "prec": round(float(precision_score(y_true, preds, zero_division=0)), 5),
        "rec": round(float(recall_score(y_true, preds, zero_division=0)), 5),
        "spec": round(float(tn / max(tn + fp, 1)), 5),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def compute_catalog_metrics(y_prob: np.ndarray) -> Dict[str, Any]:
    n = len(y_prob)
    n_pass = int(np.sum(y_prob >= 0.50))
    n_tier1 = int(np.sum(y_prob >= 0.80))
    n_hard_rej = int(np.sum(y_prob < 0.10))
    return {
        "n": n,
        "pass_050": n_pass,
        "pass_pct": round(100.0 * n_pass / max(n, 1), 2),
        "failed_fn": n - n_pass,
        "failed_pct": round(100.0 * (n - n_pass) / max(n, 1), 2),
        "tier1_high_conf": n_tier1,
        "tier1_pct": round(100.0 * n_tier1 / max(n, 1), 2),
        "hard_rej_010": n_hard_rej,
        "median_p": round(float(np.median(y_prob)), 4) if n else 0.0,
    }


def aggregate_records_for_trees(records: List[Dict[str, Any]]) -> np.ndarray:
    """Reconstruct exact 94-feature tree vector from cached V13 records."""
    rows = []
    for r in records:
        x = r["X_exon_v13a"][:, :22]
        vm = r["V_macro_v12"]
        with np.errstate(all="ignore"):
            mean_v = np.nanmean(x, axis=0)
            std_v = np.nanstd(x, axis=0)
            min_v = np.nanmin(x, axis=0)
            max_v = np.nanmax(x, axis=0)
            vm_mean = np.nanmean(vm, axis=0)
        feat = np.concatenate([mean_v, std_v, min_v, max_v, vm_mean, [float(r["d_k2p"]), float(len(x))]])
        rows.append(feat)
    return np.array(rows, dtype=np.float32)


def tune_threshold_on_val(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t = 0.50
    best_f1 = -1.0
    for t in np.linspace(0.05, 0.95, 91):
        preds = (p_val >= t).astype(int)
        f1 = float(f1_score(y_val, preds, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def load_v13_ckpt(path: Path) -> Tuple[V13ExonRNN, Dict[str, Any]]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    m = V13ExonRNN(
        input_dim=ckpt["input_dim"],
        macro_dim=ckpt["macro_dim"],
        clock_dim=4,
        hidden_dim=128,
        num_layers=2,
        dropout=0.2,
        tau=0.10,
        veto_idx=12,
    )
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, ckpt


def predict_v13_on_records(
    records: List[Dict[str, Any]],
    m_v13a: V13ExonRNN,
    ck_v13a: Dict[str, Any],
    m_v13a_pl: V13ExonRNN,
    ck_v13a_pl: Dict[str, Any],
    m_v13a_out: V13ExonRNN,
    ck_v13a_out: Dict[str, Any],
    m_v13b: V13ExonRNN,
    ck_v13b: Dict[str, Any],
    by_species_clock: bool = False,
) -> Dict[str, np.ndarray]:
    clocks = vf.build_calibrated_clocks(records, by_species=by_species_clock)
    y_dummy = np.array([r.get("label", 1) for r in records], dtype=np.int64)

    Xa, ca, Va, _, _ = preprocess_v13_matrices(records, "v13a", clocks, fit=False, prep=ck_v13a["prep"])
    p_a, _ = eval_v13_model(m_v13a, Xa, ca, Va, y_dummy)

    Xa_pl, ca_pl, Va_pl, _, _ = preprocess_v13_matrices(records, "v13a", clocks, fit=False, prep=ck_v13a_pl["prep"])
    p_a_pl, _ = eval_v13_model(m_v13a_pl, Xa_pl, ca_pl, Va_pl, y_dummy)

    Xa_out, ca_out, Va_out, _, _ = preprocess_v13_matrices(records, "v13a", clocks, fit=False, prep=ck_v13a_out["prep"])
    p_a_out, _ = eval_v13_model(m_v13a_out, Xa_out, ca_out, Va_out, y_dummy)

    d_genome = float(np.percentile([r["d_k2p"] for r in records], 25)) if records else 0.10
    g_dual = v12_fix.sigmoid_gate(d_genome, 0.19, 0.015)
    p_a_dual = (1.0 - g_dual) * p_a_pl + g_dual * p_a_out

    Xb, cb, Vb, _, _ = preprocess_v13_matrices(records, "v13b", clocks, fit=False, prep=ck_v13b["prep"])
    p_b, _ = eval_v13_model(m_v13b, Xb, cb, Vb, y_dummy)

    return {
        "v13a_unified": p_a,
        "v13a_dual_batch_blind": p_a_dual,
        "v13b_unified": p_b,
    }


def build_skin_replay_records(
    bundle_dir: Path,
    data_root: Path,
    n_workers: int,
    raw_fasta_dir: Path = Path("/home/macatamo/keshav/virag_pipeline/output_curated_modules/fasta"),
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, Tuple[str, Dict[str, str]]]]:
    ann_path = bundle_dir / "homo_sapiens_v116_mane_transcripts.txt"
    exon_lens: Dict[str, List[int]] = {}
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        f = line.split("\t")
        lens = [int(p.split("-")[1]) - int(p.split("-")[0]) for p in f[7].split(",")]
        exon_lens[f[0]] = lens[::-1] if f[2] == "-" else lens

    bundle_cases = pd.read_csv(bundle_dir / "bundle_cases.tsv", sep="\t", keep_default_na=False)
    scores_df = pd.read_csv(bundle_dir / "sequence_scores.tsv", sep="\t", keep_default_na=False)
    case_map = {r["case_id"]: r for _, r in bundle_cases.iterrows()}

    rows: List[Dict[str, Any]] = []
    case_msa_trees: Dict[str, Tuple[str, Dict[str, str]]] = {}
    raw_cache: Dict[str, Dict[str, str]] = {}

    for cid, grp in scores_df.groupby("case_id", sort=False):
        cinfo = case_map[cid]
        tid = cinfo["transcript"]
        fit_path = bundle_dir / cinfo["fasta_rel"]
        tr_path = bundle_dir / cinfo["tree_rel"]
        fit_seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fit_path), "fasta")}
        tree_str = tr_path.read_text(encoding="utf-8")
        case_msa_trees[cid] = (tree_str, {sp: s.replace("-", "") for sp, s in fit_seqs.items()})

        if tid not in raw_cache:
            raw_fa = raw_fasta_dir / f"{tid}.fa"
            raw_cache[tid] = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(raw_fa), "fasta")}
        raw_seqs = raw_cache[tid]
        ref_full = raw_seqs.get("hg38")
        if ref_full is None:
            continue

        keep_ref = [idx for idx, b in enumerate(ref_full) if b != "-"]
        ref_cds = "".join(ref_full[idx] for idx in keep_ref)
        ex_stops = np.cumsum(exon_lens[tid]).tolist()

        for _, r in grp.iterrows():
            sp = r["species"]
            q_full = raw_seqs.get(sp)
            if q_full is None:
                continue
            q_cds = "".join(q_full[idx] for idx in keep_ref)
            gmid = f"{cid}|{sp}"
            st = 0
            for ex_num, en in enumerate(ex_stops, 1):
                r_c = ref_cds[st:en]
                q_c = q_cds[st:en]
                st = en
                if r_c and q_c and (set(q_c) - {"N", "?"}):
                    rows.append({
                        "gene_model_id": gmid,
                        "transcript_id": tid,
                        "exon_number": ex_num,
                        "species": sp,
                        "ref_seq": r_c,
                        "query_seq": q_c,
                        "label": 1,
                    })

    if not rows:
        raise RuntimeError("build_skin_replay_records produced 0 rows")
    df_skin = pd.DataFrame(rows)
    records = vf.extract_v13_base_features(df_skin, data_root, n_workers=n_workers)
    return records, scores_df, case_msa_trees


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Phase 5: Comprehensive 5-Suite Forensic Audit.")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--diamond_bin", default="/home/macatamo/keshav/v13_orthology_pipeline/.venv/bin/diamond")
    parser.add_argument("--n_workers", type=int, default=40)
    args = parser.parse_args()

    torch.set_num_threads(12)
    data_root = v12_fix.detect_data_root(args.data_root)

    phase2_res = json.loads((PIPE_ROOT / "02_v12_quickwins_and_baselines" / "phase2_results.json").read_text(encoding="utf-8"))
    zero_m = json.loads((PIPE_ROOT / "00_existing_data_audit" / "v13_zero_leakage_manifest.json").read_text(encoding="utf-8"))
    val_tids = set(zero_m["val_transcripts"])
    test_disjoint_tids = set(zero_m["test_transcripts"])

    m_v13a, ck_v13a = load_v13_ckpt(PIPE_ROOT / "03_v13_model" / "v13a_unified_best.pth")
    m_v13a_pl, ck_v13a_pl = load_v13_ckpt(PIPE_ROOT / "03_v13_model" / "v13a_dual_placental_best.pth")
    m_v13a_out, ck_v13a_out = load_v13_ckpt(PIPE_ROOT / "03_v13_model" / "v13a_dual_outgroup_best.pth")
    m_v13b, ck_v13b = load_v13_ckpt(PIPE_ROOT / "03_v13_model" / "v13b_unified_best.pth")

    with (PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_curated_pooled.pkl").open("rb") as fh:
        curated_recs: List[Dict[str, Any]] = pickle.load(fh)
    with (PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_ensembl_val.pkl").open("rb") as fh:
        val_recs_by_sp: Dict[str, List[Dict[str, Any]]] = pickle.load(fh)

    # Load tree baselines & tune validation thresholds strictly on V13 Val split
    with (PIPE_ROOT / "02_v12_quickwins_and_baselines" / "tree_baselines.pkl").open("rb") as fh:
        tb = pickle.load(fh)
    tree_imputer, xgb_clf, lgb_clf = tb["imputer"], tb["xgb"], tb["lgb"]

    val_split_recs = [r for r in curated_recs if r["transcript_id"] in val_tids]
    X_tree_val = tree_imputer.transform(aggregate_records_for_trees(val_split_recs))
    y_tree_val = np.array([r["label"] for r in val_split_recs], dtype=np.int64)
    best_t_xgb = tune_threshold_on_val(y_tree_val, xgb_clf.predict_proba(X_tree_val)[:, 1])
    best_t_lgb = tune_threshold_on_val(y_tree_val, lgb_clf.predict_proba(X_tree_val)[:, 1])
    logger.info("Calibrated Tree Baselines on zero-leakage Val (N=%d): best_t_xgb=%.2f, best_t_lgb=%.2f",
                len(y_tree_val), best_t_xgb, best_t_lgb)

    rec_by_gmid = {r["gene_model_id"]: r for r in curated_recs}

    def eval_records_all_models(sub_recs: List[Dict[str, Any]], by_species_clock: bool) -> Dict[str, Any]:
        y = np.array([r["label"] for r in sub_recs], dtype=np.int64)
        preds = predict_v13_on_records(
            sub_recs, m_v13a, ck_v13a, m_v13a_pl, ck_v13a_pl, m_v13a_out, ck_v13a_out,
            m_v13b, ck_v13b, by_species_clock=by_species_clock,
        )
        res = {k: compute_metrics(y, p) for k, p in preds.items()}
        X_tr = tree_imputer.transform(aggregate_records_for_trees(sub_recs))
        p_xgb = xgb_clf.predict_proba(X_tr)[:, 1]
        p_lgb = lgb_clf.predict_proba(X_tr)[:, 1]
        res["xgboost_t050"] = compute_metrics(y, p_xgb, 0.50)
        res["xgboost_val_tuned"] = compute_metrics(y, p_xgb, best_t_xgb)
        res["lightgbm_t050"] = compute_metrics(y, p_lgb, 0.50)
        res["lightgbm_val_tuned"] = compute_metrics(y, p_lgb, best_t_lgb)
        return res

    def eval_curated_subset(csv_path: Path, species_filter: Optional[str] = None, only_disjoint: bool = False):
        gmids = pd.read_csv(csv_path, usecols=["gene_model_id", "transcript_id", "species"]).drop_duplicates("gene_model_id")
        if species_filter:
            gmids = gmids[gmids["species"] == species_filter]
        if only_disjoint:
            gmids = gmids[gmids["transcript_id"].isin(test_disjoint_tids)]
        sub_recs = [rec_by_gmid[g] for g in gmids["gene_model_id"] if g in rec_by_gmid]
        return eval_records_all_models(sub_recs, by_species_clock=(species_filter is None))

    forensic: Dict[str, Any] = {
        "seed": SEED,
        "tree_val_thresholds": {"best_t_xgb": best_t_xgb, "best_t_lgb": best_t_lgb},
        "phase2_baselines": phase2_res,
        "v13_suites": {},
    }

    # Suite 1: Curated Placental Test (Original + Disjoint)
    forensic["v13_suites"]["curated_placental_test_full"] = eval_curated_subset(
        data_root / "Training_data" / "test_curated.csv", only_disjoint=False
    )
    forensic["v13_suites"]["curated_placental_test_disjoint"] = eval_curated_subset(
        data_root / "Training_data" / "test_curated.csv", only_disjoint=True
    )

    # Suite 2: Non-Placental Outgroup Benchmark (Full + Disjoint)
    forensic["v13_suites"]["non_placental_test_full_pooled"] = eval_curated_subset(
        data_root / "non_placental_training_data" / "test_non_placental_v3.csv", only_disjoint=False
    )
    forensic["v13_suites"]["non_placental_test_disjoint_pooled"] = eval_curated_subset(
        data_root / "non_placental_training_data" / "test_non_placental_v3.csv", only_disjoint=True
    )
    for sp in ("sarHar1", "monDom5", "ornAna1"):
        forensic["v13_suites"][f"non_placental_{sp}_full"] = eval_curated_subset(
            data_root / "non_placental_training_data" / "test_non_placental_v3.csv", species_filter=sp, only_disjoint=False
        )
        forensic["v13_suites"][f"non_placental_{sp}_disjoint"] = eval_curated_subset(
            data_root / "non_placental_training_data" / "test_non_placental_v3.csv", species_filter=sp, only_disjoint=True
        )

    # Suite 3: Ensembl 6-Species Validation (100% zero-leakage for V13 & Trees)
    pooled_y, pooled_probs = [], defaultdict(list)
    for sp in ("rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"):
        recs = val_recs_by_sp[sp]
        y = np.array([r["label"] for r in recs], dtype=np.int64)
        preds = predict_v13_on_records(
            recs, m_v13a, ck_v13a, m_v13a_pl, ck_v13a_pl, m_v13a_out, ck_v13a_out,
            m_v13b, ck_v13b, by_species_clock=False,
        )
        X_tr = tree_imputer.transform(aggregate_records_for_trees(recs))
        p_xgb = xgb_clf.predict_proba(X_tr)[:, 1]
        p_lgb = lgb_clf.predict_proba(X_tr)[:, 1]

        res_sp = {k: compute_metrics(y, p) for k, p in preds.items()}
        res_sp["xgboost_t050"] = compute_metrics(y, p_xgb, 0.50)
        res_sp["xgboost_val_tuned"] = compute_metrics(y, p_xgb, best_t_xgb)
        res_sp["lightgbm_t050"] = compute_metrics(y, p_lgb, 0.50)
        res_sp["lightgbm_val_tuned"] = compute_metrics(y, p_lgb, best_t_lgb)
        forensic["v13_suites"][f"val_{sp}"] = res_sp

        pooled_y.extend(y.tolist())
        for k, p in preds.items():
            pooled_probs[k].extend(p.tolist())
        pooled_probs["xgb"].extend(p_xgb.tolist())
        pooled_probs["lgb"].extend(p_lgb.tolist())

    pooled_y_arr = np.array(pooled_y, dtype=np.int64)
    res_pool = {
        k: compute_metrics(pooled_y_arr, np.array(pooled_probs[k]))
        for k in ("v13a_unified", "v13a_dual_batch_blind", "v13b_unified")
    }
    res_pool["xgboost_t050"] = compute_metrics(pooled_y_arr, np.array(pooled_probs["xgb"]), 0.50)
    res_pool["xgboost_val_tuned"] = compute_metrics(pooled_y_arr, np.array(pooled_probs["xgb"]), best_t_xgb)
    res_pool["lightgbm_t050"] = compute_metrics(pooled_y_arr, np.array(pooled_probs["lgb"]), 0.50)
    res_pool["lightgbm_val_tuned"] = compute_metrics(pooled_y_arr, np.array(pooled_probs["lgb"]), best_t_lgb)
    forensic["v13_suites"]["val_6sp_pooled"] = res_pool

    # Suite 4: Mouse mm10 Full Catalog (N=88,870)
    mm10_csv = data_root / "mm10_eval_data" / "mm10_orthology_eval_raw.csv"
    if mm10_csv.exists():
        logger.info("Running Suite 4: Mouse mm10 Full Catalog (%s)...", mm10_csv)
        df_mm10 = pd.read_csv(mm10_csv)
        if "gene_model_id" not in df_mm10.columns:
            df_mm10["gene_model_id"] = df_mm10["transcript_id"].astype(str)
        if "species" not in df_mm10.columns:
            df_mm10["species"] = "mm10"
        df_mm10["label"] = 1
        mm10_recs = vf.extract_v13_base_features(df_mm10, data_root, n_workers=args.n_workers)
        dmnd_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane.dmnd"
        self_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_self_paralogs.tsv"
        vf.compute_diamond_competitive_features(mm10_recs, dmnd_p, vf.load_self_paralog_table(self_p), args.diamond_bin, n_threads=args.n_workers)
        preds_mm10 = predict_v13_on_records(mm10_recs, m_v13a, ck_v13a, m_v13a_pl, ck_v13a_pl, m_v13a_out, ck_v13a_out, m_v13b, ck_v13b, by_species_clock=False)

        otype_df = df_mm10[["gene_model_id", "orthology_type"]].drop_duplicates("gene_model_id")
        otype_map = dict(zip(otype_df["gene_model_id"], otype_df["orthology_type"]))
        otypes = np.array([otype_map.get(r["gene_model_id"], "unknown") for r in mm10_recs])
        mm10_res: Dict[str, Any] = {}
        for cat in ("ortholog_one2one", "ortholog_one2many", "ortholog_many2many", "GLOBAL_CATALOG"):
            mask = np.ones(len(mm10_recs), dtype=bool) if cat == "GLOBAL_CATALOG" else (otypes == cat)
            mm10_res[cat] = {k: compute_catalog_metrics(p[mask]) for k, p in preds_mm10.items()}
        forensic["v13_suites"]["mm10_catalog"] = mm10_res

    # Suite 5: Real-World Skin Audit Replay (3,216 sequences + OrthologyGate)
    logger.info("Running Suite 5: Real-World 94-Mammal Skin Audit Replay (3,216 sequences)...")
    bundle_dir = THIS_DIR / "skin_replay_bundle"
    skin_recs, scores_df, case_msa_trees = build_skin_replay_records(bundle_dir, data_root, args.n_workers)
    gate = og.OrthologyGate(
        ckpt_path=str(PIPE_ROOT / "03_v13_model" / "v13b_unified_best.pth"),
        dmnd_path=str(PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane.dmnd"),
        self_paralog_tsv=str(PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_self_paralogs.tsv"),
        diamond_bin=args.diamond_bin,
        n_threads=args.n_workers,
    )

    recs_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in skin_recs:
        cid = r["gene_model_id"].split("|")[0]
        recs_by_case[cid].append(r)

    gate_rows_all: List[Dict[str, Any]] = []
    for cid, crecs in recs_by_case.items():
        tree_str, msa_map = case_msa_trees.get(cid, ("", {}))
        rows = gate.score_and_gate_records(crecs, tree_nwk_str=tree_str, aligned_cds_by_species=msa_map)
        gate_rows_all.extend(rows)

    gate_df = pd.DataFrame(gate_rows_all)
    gate_df["case_id"] = gate_df["gene_model_id"].apply(lambda s: s.split("|")[0])
    merged_skin = scores_df.merge(gate_df, on=["case_id", "species"], how="left", suffixes=("_v12", "_v13b"))
    merged_skin.to_csv(THIS_DIR / "skin_replay_v13b_gate_comparison.tsv", sep="\t", index=False)

    false_alarm_sp = ["ornAna2", "sarHar1", "HLphaCin1", "eriEur2", "sorAra2", "dasNov3", "HLproCap2"]
    fa_sub = merged_skin[merged_skin["species"].isin(false_alarm_sp)]
    v12_fa_flags = int((fa_sub["projection_below_cutoff"].astype(str) == "True").sum())
    v13_fa_flags = int((fa_sub["action"] != "PASS_ORTHOLOG").sum())

    awat2_bos = merged_skin[(merged_skin["gene"] == "AWAT2") & (merged_skin["species"] == "HLbosInd1")]
    pla2_dol = merged_skin[(merged_skin["gene"] == "PLA2G2F") & (merged_skin["species"] == "HLturTru3")]
    serp_bat = merged_skin[(merged_skin["gene"] == "SERPINB7") & (merged_skin["species"] == "HLpteVam2")]
    klk7_bat = merged_skin[(merged_skin["gene"] == "KLK7") & (merged_skin["species"] == "myoLuc2")]
    crct1_opo = merged_skin[(merged_skin["gene"] == "CRCT1") & (merged_skin["species"] == "monDom5")]
    pof1b_sub = merged_skin[merged_skin["gene"] == "POF1B"]
    lgals7_pang = merged_skin[(merged_skin["gene"] == "LGALS7") & (merged_skin["species"].isin(["HLmanJav1", "manPen1"]))]

    forensic["v13_suites"]["skin_replay_before_after"] = {
        "total_replayed_records": int(len(merged_skin)),
        "false_alarm_7species_total": int(len(fa_sub)),
        "false_alarm_7species_v12_flagged": v12_fa_flags,
        "false_alarm_7species_v13b_flagged": v13_fa_flags,
        "awat2_HLbosInd1": awat2_bos[["species", "projection_score", "p_transcript", "delta_paralog_whole", "action", "reason"]].to_dict("records"),
        "pla2g2f_HLturTru3": pla2_dol[["species", "projection_score", "p_transcript", "delta_paralog_whole", "action", "reason"]].to_dict("records"),
        "serpinb7_HLpteVam2": serp_bat[["case_id", "projection_score", "p_transcript", "min_exon_p", "mask_exons", "action", "reason"]].to_dict("records"),
        "klk7_myoLuc2": klk7_bat[["case_id", "projection_score", "p_transcript", "action", "reason"]].to_dict("records"),
        "crct1_monDom5": crct1_opo[["case_id", "projection_score", "p_transcript", "action", "reason"]].to_dict("records"),
        "lgals7_pangolin": lgals7_pang[["species", "projection_score", "p_transcript", "action", "reason", "is_tandem_family_caution", "sister_ds_ratio"]].to_dict("records"),
        "pof1b_total": int(len(pof1b_sub)),
        "pof1b_v13b_flagged": int((pof1b_sub["action"] != "PASS_ORTHOLOG").sum()),
        "action_counts": merged_skin["action"].value_counts().to_dict(),
    }

    (THIS_DIR / "v13_forensic_audit_master.json").write_text(json.dumps(forensic, indent=2), encoding="utf-8")

    # Write comprehensive Markdown Report
    md = ["# V13 Forensic Analysis & Benchmark Report\n"]
    md.append(f"- **Tree Val-Tuned Thresholds (Zero-Leakage Val):** XGBoost = `{best_t_xgb:.2f}`, LightGBM = `{best_t_lgb:.2f}`\n")
    md.append("## 1. Head-to-Head Summary on Zero-Leakage Ensembl 6-Species Validation\n")
    md.append("| Model | rn6 F1 | bisBis1 F1 | myoLuc2 F1 | phyCat1 F1 | monDom5 F1 | ornAna2 F1 | Pooled 6-Sp F1 (FP/FN) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---|")
    p2 = phase2_res["v12_quickwins"]
    for label, key in [
        ("V12 Standalone E1", "v12_standalone_E1"),
        ("V12 Standalone V3", "v12_standalone_V3"),
        ("V12 Clade-Guided E1+V3", "v12_clade_guided_E1_V3"),
        ("V12 Batch-Blind (p25) E1+V3", "v12_batch_blind_p25_E1_V3"),
    ]:
        p6 = p2["val_6sp_pooled"][key]
        md.append(
            f"| {label} | {p2['val_rn6'][key]['f1']:.4f} | {p2['val_bisBis1'][key]['f1']:.4f} "
            f"| {p2['val_myoLuc2'][key]['f1']:.4f} | {p2['val_phyCat1'][key]['f1']:.4f} "
            f"| {p2['val_monDom5'][key]['f1']:.4f} | {p2['val_ornAna2'][key]['f1']:.4f} "
            f"| {p6['f1']:.4f} ({p6['fp']}/{p6['fn']}) |"
        )
    vs = forensic["v13_suites"]
    for label, key in [
        ("XGBoost (t=0.50)", "xgboost_t050"),
        (f"XGBoost (val-tuned t={best_t_xgb:.2f})", "xgboost_val_tuned"),
        ("LightGBM (t=0.50)", "lightgbm_t050"),
        (f"LightGBM (val-tuned t={best_t_lgb:.2f})", "lightgbm_val_tuned"),
        ("V13-A Unified (Zero-Leakage)", "v13a_unified"),
        ("V13-A Dual-Expert (Zero-Leakage)", "v13a_dual_batch_blind"),
        ("V13-B Unified + DIAMOND (Zero-Leakage)", "v13b_unified"),
    ]:
        p6 = vs["val_6sp_pooled"][key]
        md.append(
            f"| {label} | {vs['val_rn6'][key]['f1']:.4f} | {vs['val_bisBis1'][key]['f1']:.4f} "
            f"| {vs['val_myoLuc2'][key]['f1']:.4f} | {vs['val_phyCat1'][key]['f1']:.4f} "
            f"| {vs['val_monDom5'][key]['f1']:.4f} | {vs['val_ornAna2'][key]['f1']:.4f} "
            f"| {p6['f1']:.4f} ({p6['fp']}/{p6['fn']}) |"
        )

    if "mm10_catalog" in vs:
        md.append("\n## 2. Mouse `mm10` Full Catalog (`N=88,870`)\n")
        md.append("| Category | V13-A Unified Pass% | V13-A Dual Pass% | V13-B Unified Pass% |")
        md.append("|---|---:|---:|---:|")
        for cat in ("ortholog_one2one", "ortholog_one2many", "ortholog_many2many", "GLOBAL_CATALOG"):
            c = vs["mm10_catalog"][cat]
            md.append(f"| {cat} | {c['v13a_unified']['pass_pct']:.2f}% | {c['v13a_dual_batch_blind']['pass_pct']:.2f}% | {c['v13b_unified']['pass_pct']:.2f}% |")

    sk = vs["skin_replay_before_after"]
    md.append("\n## 3. Skin Audit Replay (Before V12 vs After V13-B + OrthologyGate)\n")
    md.append(f"- **7 Distant/Basal Taxa False Alarms:** V12 = `{sk['false_alarm_7species_v12_flagged']}/{sk['false_alarm_7species_total']}` -> V13-B + Gate = `{sk['false_alarm_7species_v13b_flagged']}/{sk['false_alarm_7species_total']}`")
    md.append(f"- **Zebu `AWAT2` (`HLbosInd1`):** `{sk['awat2_HLbosInd1']}`")
    md.append(f"- **Bottlenose `PLA2G2F` (`HLturTru3`):** `{sk['pla2g2f_HLturTru3']}`")
    md.append(f"- **Flying Fox `SERPINB7` (`HLpteVam2`):** `{sk['serpinb7_HLpteVam2']}`")
    md.append(f"- **Pangolin `LGALS7`:** `{sk['lgals7_pangolin']}`")
    md.append(f"- **Clean Control `POF1B`:** `{sk['pof1b_v13b_flagged']}/{sk['pof1b_total']}` flagged")
    md.append(f"- **Overall Action Distribution:** `{sk['action_counts']}`\n")

    (THIS_DIR / "V13_ANALYSIS_AND_BENCHMARK_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (THIS_DIR / "PHASE5_DONE").write_text("OK\n", encoding="utf-8")
    logger.info("Phase 5 Forensic Evaluation complete!")


if __name__ == "__main__":
    main()
