#!/usr/bin/env python3
# requires: torch>=2.0, pandas>=2.0, numpy>=1.24, scikit-learn>=1.3, biopython>=1.81
"""
run_phase5_1_polish.py — Phase 5.1 Polish & Calibration Pass (GPU cuda:0 + 72 CPU workers).

1. Step 1A: 50/50 Balanced-Val threshold tuning for V13-A & V13-B Unified (zero retraining).
2. Step 1B: Train V13-B_Balanced on cuda:0 with asymmetric focal loss
   (alpha_pos=0.20, alpha_neg=0.80, gamma_pos=1.0, gamma_neg=2.0), 50/50 balanced clade
   sampling, and 50/50 balanced Val F1 epoch selection.
3. Suite 4: Mouse mm10 Dual-Mode (V13-B_Balanced strict 1:1 vs V13-A + Fixed OrthologyGate).
4. Suite 5: Real-World 3,216 Skin Audit Replay + POF1B + GPAM/GPAT4/LPIN1 +
   archived Cetacean ALOX12B (ENST00000647874) & Bottlenose PLA2G2F (ENST00000375102).
"""

import argparse
import csv
import json
import logging
import os
import pickle
import random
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
from torch.utils.data import DataLoader, WeightedRandomSampler

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent
PIPE_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PIPE_ROOT / "02_v12_quickwins_and_baselines"))
sys.path.insert(0, str(PIPE_ROOT / "03_v13_model"))
sys.path.insert(0, str(PIPE_ROOT / "04_geneloss_orthology_gate"))

import exon_confidence_profiler_v12_fixed as v12_fix
import orthology_gate as og
import v13_features as vf
from train_v13 import (
    OUTGROUP_SPECIES,
    V13Dataset,
    asymmetric_focal_loss,
    collate_v13,
    masked_exon_focal_loss,
    preprocess_v13_matrices,
)
from v13_model import V13ExonRNN

SEED = 42
logger = logging.getLogger("phase5_1_polish")


def seed_everything(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def predict_probs(
    model: V13ExonRNN,
    X_sc: List[np.ndarray],
    clocks_std: np.ndarray,
    V_arr: np.ndarray,
    y_arr: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    ds = V13Dataset(X_sc, y_arr, clocks_std, V_arr, jitter_clock=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v13, num_workers=0)
    probs = []
    model.eval()
    with torch.no_grad():
        for x_pad, lengths, _, c_st, v_m in loader:
            logits, _, _, _, _ = model(x_pad.to(device), lengths, c_st.to(device), v_m.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
    return np.concatenate(probs, axis=0)


def load_ckpt(path: Path, device: torch.device) -> Tuple[V13ExonRNN, Dict[str, Any]]:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    m = V13ExonRNN(
        input_dim=ckpt["input_dim"],
        macro_dim=ckpt["macro_dim"],
        clock_dim=4,
        hidden_dim=128,
        num_layers=2,
        dropout=0.2,
        tau=0.10,
        veto_idx=12,
    ).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    return m, ckpt


def build_balanced_val_indices(y_val: np.ndarray, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_val == 1)[0]
    neg_idx = np.where(y_val == 0)[0]
    n_bal = min(len(pos_idx), len(neg_idx))
    pos_sub = rng.choice(pos_idx, size=n_bal, replace=False)
    neg_sub = rng.choice(neg_idx, size=n_bal, replace=False)
    return np.sort(np.concatenate([pos_sub, neg_sub]))


def tune_threshold(y_true: np.ndarray, p_prob: np.ndarray) -> float:
    best_t, best_f1 = 0.50, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = float(f1_score(y_true, (p_prob >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def train_v13b_balanced(
    tr_records: List[Dict[str, Any]],
    va_records: List[Dict[str, Any]],
    tr_clocks: np.ndarray,
    va_clocks: np.ndarray,
    bal_val_idx: np.ndarray,
    device: torch.device,
    epochs: int = 30,
) -> Tuple[V13ExonRNN, Dict[str, Any], Dict[str, Any]]:
    seed_everything(SEED)
    X_tr, c_tr, V_tr, y_tr, prep = preprocess_v13_matrices(tr_records, "v13b", tr_clocks, fit=True)
    X_va, c_va, V_va, y_va, _ = preprocess_v13_matrices(va_records, "v13b", va_clocks, fit=False, prep=prep)

    # 50/50 Class-Balanced Clade Sampling
    strata = [f"{'out' if r['species'] in OUTGROUP_SPECIES else 'pl'}_{r['label']}" for r in tr_records]
    counts: Dict[str, int] = {}
    for s in strata:
        counts[s] = counts.get(s, 0) + 1
    weights = np.array([1.0 / max(counts[s], 1) for s in strata], dtype=np.float64)
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_records), replacement=True)

    tr_ds = V13Dataset(X_tr, y_tr, c_tr, V_tr, jitter_clock=True)
    g = torch.Generator()
    g.manual_seed(SEED)
    tr_loader = DataLoader(tr_ds, batch_size=256, sampler=sampler, collate_fn=collate_v13, num_workers=0, generator=g)

    input_dim = X_tr[0].shape[1] - 1
    macro_dim = V_tr.shape[1]
    model = V13ExonRNN(
        input_dim=input_dim, macro_dim=macro_dim, clock_dim=4,
        hidden_dim=128, num_layers=2, dropout=0.2, tau=0.10, veto_idx=12,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epochs * len(tr_loader), pct_start=0.3, anneal_strategy="cos"
    )

    best_bal_f1 = -1.0
    best_state = None
    best_metrics = None

    logger.info("Training V13-B_Balanced on %s (N_train=%d, N_val_bal=%d, alpha=0.20/0.80, gamma=1.0/2.0)...",
                device, len(tr_records), len(bal_val_idx))

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for x_pad, lengths, targets, c_st, v_m in tr_loader:
            x_pad = x_pad.to(device)
            targets_d = targets.to(device)
            c_st_d = c_st.to(device)
            v_m_d = v_m.to(device)

            optimizer.zero_grad()
            logit_trans, ex_logits, _, _, _ = model(x_pad, lengths, c_st_d, v_m_d)
            mask = (torch.arange(ex_logits.size(1), device=device).unsqueeze(0) < lengths.to(device).unsqueeze(1))
            loss = (
                asymmetric_focal_loss(logit_trans, targets_d, gamma_pos=1.0, gamma_neg=2.0, alpha_pos=0.20, alpha_neg=0.80)
                + 0.30 * masked_exon_focal_loss(ex_logits, targets_d, mask, gamma_pos=1.0, gamma_neg=2.0, alpha_pos=0.20, alpha_neg=0.80)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += float(loss.item())

        p_va = predict_probs(model, X_va, c_va, V_va, y_va, device)
        bal_m = compute_metrics(y_va[bal_val_idx], p_va[bal_val_idx], 0.50)
        if bal_m["f1"] > best_bal_f1:
            best_bal_f1 = bal_m["f1"]
            best_metrics = dict(bal_m)
            best_metrics["best_epoch"] = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            logger.info("[V13-B_Balanced] Ep %02d/%02d | loss=%.4f | bal_val_F1=%.4f (Spec=%.4f, best=%.4f @ ep%d)",
                        epoch, epochs, tot_loss / max(len(tr_loader), 1), bal_m["f1"], bal_m["spec"], best_bal_f1, best_metrics["best_epoch"])

    ckpt_path = THIS_DIR / "v13b_balanced_best.pth"
    ckpt_payload = {
        "model_state_dict": best_state,
        "prep": prep,
        "input_dim": input_dim,
        "macro_dim": macro_dim,
        "variant": "v13b",
        "best_balanced_val_metrics": best_metrics,
        "seed": SEED,
    }
    torch.save(ckpt_payload, str(ckpt_path))
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, ckpt_payload, best_metrics


def extract_single_gene_fasta_records(
    gene_name: str,
    tid: str,
    fasta_path: Path,
    exon_lens: List[int],
    data_root: Path,
    n_workers: int,
) -> List[Dict[str, Any]]:
    seqs = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fasta_path), "fasta")}
    ref_full = seqs.get("hg38")
    if ref_full is None:
        return []
    keep_ref = [idx for idx, b in enumerate(ref_full) if b != "-"]
    ref_cds = "".join(ref_full[idx] for idx in keep_ref)
    ex_stops = np.cumsum(exon_lens).tolist()

    rows = []
    for sp, q_full in seqs.items():
        if sp == "hg38":
            continue
        q_cds = "".join(q_full[idx] for idx in keep_ref)
        gmid = f"{gene_name}|{sp}"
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
        return []
    return vf.extract_v13_base_features(pd.DataFrame(rows), data_root, n_workers=n_workers)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Phase 5.1 Polish & Calibration Pass.")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--diamond_bin", default="/home/macatamo/keshav/v13_orthology_pipeline/.venv/bin/diamond")
    parser.add_argument("--n_workers", type=int, default=72)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Phase 5.1 running on device=%s, n_workers=%d", device, args.n_workers)
    data_root = v12_fix.detect_data_root(args.data_root)

    dmnd_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane.dmnd"
    self_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_self_paralogs.tsv"
    self_table = vf.load_self_paralog_table(self_p)

    # Load cached curated + validation records and backfill exon_nontarget_best_bs if missing
    curated_cache = PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_curated_pooled.pkl"
    val_cache = PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_ensembl_val.pkl"
    with curated_cache.open("rb") as fh:
        curated_recs: List[Dict[str, Any]] = pickle.load(fh)
    with val_cache.open("rb") as fh:
        val_recs_by_sp: Dict[str, List[Dict[str, Any]]] = pickle.load(fh)

    zero_m = json.loads((PIPE_ROOT / "00_existing_data_audit" / "v13_zero_leakage_manifest.json").read_text(encoding="utf-8"))
    tr_tids = set(zero_m["train_transcripts"])
    va_tids = set(zero_m["val_transcripts"])
    te_tids = set(zero_m["test_transcripts"])

    tr_recs = [r for r in curated_recs if r["transcript_id"] in tr_tids]
    va_recs = [r for r in curated_recs if r["transcript_id"] in va_tids]
    tr_clocks = vf.build_calibrated_clocks(tr_recs, by_species=True)
    va_clocks = vf.build_calibrated_clocks(va_recs, by_species=True)
    y_va = np.array([r["label"] for r in va_recs], dtype=np.int64)
    bal_val_idx = build_balanced_val_indices(y_va, SEED)

    # Load existing V13-A and V13-B Unified
    m_v13a, ck_v13a = load_ckpt(PIPE_ROOT / "03_v13_model" / "v13a_unified_best.pth", device)
    m_v13b, ck_v13b = load_ckpt(PIPE_ROOT / "03_v13_model" / "v13b_unified_best.pth", device)

    # Step 1A: 50/50 Balanced-Val Threshold Tuning
    Xa_va, ca_va, Va_va, _, _ = preprocess_v13_matrices(va_recs, "v13a", va_clocks, fit=False, prep=ck_v13a["prep"])
    Xb_va, cb_va, Vb_va, _, _ = preprocess_v13_matrices(va_recs, "v13b", va_clocks, fit=False, prep=ck_v13b["prep"])
    t_opt_v13a = tune_threshold(y_va[bal_val_idx], predict_probs(m_v13a, Xa_va, ca_va, Va_va, y_va, device)[bal_val_idx])
    t_opt_v13b = tune_threshold(y_va[bal_val_idx], predict_probs(m_v13b, Xb_va, cb_va, Vb_va, y_va, device)[bal_val_idx])
    logger.info("Step 1A Balanced-Val t_opt: V13-A=%.2f, V13-B=%.2f", t_opt_v13a, t_opt_v13b)

    # Step 1B: Train V13-B_Balanced on GPU
    m_v13b_bal, ck_v13b_bal, bal_ckpt_metrics = train_v13b_balanced(
        tr_recs, va_recs, tr_clocks, va_clocks, bal_val_idx, device, epochs=args.epochs
    )

    # Evaluate Step 1A + Step 1B across Curated Disjoint, Non-Placental Disjoint, and Ensembl 6-Species
    rec_by_gmid = {r["gene_model_id"]: r for r in curated_recs}

    def eval_records(sub_recs: List[Dict[str, Any]], by_sp: bool) -> Dict[str, Any]:
        clocks = vf.build_calibrated_clocks(sub_recs, by_species=by_sp)
        y = np.array([r["label"] for r in sub_recs], dtype=np.int64)
        Xa, ca, Va, _, _ = preprocess_v13_matrices(sub_recs, "v13a", clocks, fit=False, prep=ck_v13a["prep"])
        Xb, cb, Vb, _, _ = preprocess_v13_matrices(sub_recs, "v13b", clocks, fit=False, prep=ck_v13b["prep"])
        Xbb, cbb, Vbb, _, _ = preprocess_v13_matrices(sub_recs, "v13b", clocks, fit=False, prep=ck_v13b_bal["prep"])
        pa = predict_probs(m_v13a, Xa, ca, Va, y, device)
        pb = predict_probs(m_v13b, Xb, cb, Vb, y, device)
        pbb = predict_probs(m_v13b_bal, Xbb, cbb, Vbb, y, device)
        return {
            "v13a_t050": compute_metrics(y, pa, 0.50),
            "v13a_topt": compute_metrics(y, pa, t_opt_v13a),
            "v13b_t050": compute_metrics(y, pb, 0.50),
            "v13b_topt": compute_metrics(y, pb, t_opt_v13b),
            "v13b_balanced_t050": compute_metrics(y, pbb, 0.50),
        }

    benchmarks: Dict[str, Any] = {}
    for bname, csv_p, disj in [
        ("curated_placental_disjoint", data_root / "Training_data" / "test_curated.csv", True),
        ("non_placental_disjoint", data_root / "non_placental_training_data" / "test_non_placental_v3.csv", True),
    ]:
        gmids = pd.read_csv(csv_p, usecols=["gene_model_id", "transcript_id"]).drop_duplicates("gene_model_id")
        if disj:
            gmids = gmids[gmids["transcript_id"].isin(te_tids)]
        sub = [rec_by_gmid[g] for g in gmids["gene_model_id"] if g in rec_by_gmid]
        benchmarks[bname] = eval_records(sub, by_sp=True)

    pooled_y, pooled_p = [], defaultdict(list)
    for sp in ("rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"):
        recs = val_recs_by_sp[sp]
        y = np.array([r["label"] for r in recs], dtype=np.int64)
        clocks = vf.build_calibrated_clocks(recs, by_species=False)
        Xa, ca, Va, _, _ = preprocess_v13_matrices(recs, "v13a", clocks, fit=False, prep=ck_v13a["prep"])
        Xb, cb, Vb, _, _ = preprocess_v13_matrices(recs, "v13b", clocks, fit=False, prep=ck_v13b["prep"])
        Xbb, cbb, Vbb, _, _ = preprocess_v13_matrices(recs, "v13b", clocks, fit=False, prep=ck_v13b_bal["prep"])
        pa = predict_probs(m_v13a, Xa, ca, Va, y, device)
        pb = predict_probs(m_v13b, Xb, cb, Vb, y, device)
        pbb = predict_probs(m_v13b_bal, Xbb, cbb, Vbb, y, device)
        benchmarks[f"val_{sp}"] = {
            "v13a_t050": compute_metrics(y, pa, 0.50),
            "v13a_topt": compute_metrics(y, pa, t_opt_v13a),
            "v13b_t050": compute_metrics(y, pb, 0.50),
            "v13b_topt": compute_metrics(y, pb, t_opt_v13b),
            "v13b_balanced_t050": compute_metrics(y, pbb, 0.50),
        }
        pooled_y.extend(y.tolist())
        pooled_p["pa"].extend(pa.tolist())
        pooled_p["pb"].extend(pb.tolist())
        pooled_p["pbb"].extend(pbb.tolist())

    py_arr = np.array(pooled_y, dtype=np.int64)
    benchmarks["val_6sp_pooled"] = {
        "v13a_t050": compute_metrics(py_arr, np.array(pooled_p["pa"]), 0.50),
        "v13a_topt": compute_metrics(py_arr, np.array(pooled_p["pa"]), t_opt_v13a),
        "v13b_t050": compute_metrics(py_arr, np.array(pooled_p["pb"]), 0.50),
        "v13b_topt": compute_metrics(py_arr, np.array(pooled_p["pb"]), t_opt_v13b),
        "v13b_balanced_t050": compute_metrics(py_arr, np.array(pooled_p["pbb"]), 0.50),
    }

    # Step 2 (Suite 4): Mouse mm10 Dual-Mode (N=88,870)
    mm10_csv = data_root / "mm10_eval_data" / "mm10_orthology_eval_raw.csv"
    mm10_cache = PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_mm10.pkl"
    mm10_summary: Dict[str, Any] = {}
    if mm10_csv.exists():
        df_mm10 = pd.read_csv(mm10_csv)
        if "gene_model_id" not in df_mm10.columns:
            df_mm10["gene_model_id"] = df_mm10["transcript_id"].astype(str)
        if "species" not in df_mm10.columns:
            df_mm10["species"] = "mm10"
        df_mm10["label"] = 1

        if mm10_cache.exists():
            with mm10_cache.open("rb") as fh:
                mm10_recs = pickle.load(fh)
        else:
            mm10_recs = vf.extract_v13_base_features(df_mm10, data_root, n_workers=args.n_workers)
            vf.compute_diamond_competitive_features(mm10_recs, dmnd_p, self_table, args.diamond_bin, n_threads=args.n_workers)
            with mm10_cache.open("wb") as fh:
                pickle.dump(mm10_recs, fh)

        # Backfill exon_has_nontarget_hsp if needed
        if "exon_has_nontarget_hsp" not in mm10_recs[0]:
            vf.compute_diamond_competitive_features(mm10_recs, dmnd_p, self_table, args.diamond_bin, n_threads=args.n_workers)
            with mm10_cache.open("wb") as fh:
                pickle.dump(mm10_recs, fh)

        otype_df = df_mm10[["gene_model_id", "orthology_type"]].drop_duplicates("gene_model_id")
        otype_map = dict(zip(otype_df["gene_model_id"], otype_df["orthology_type"]))
        otypes = np.array([otype_map.get(r["gene_model_id"], "unknown") for r in mm10_recs])

        # Mode 1: V13-B_Balanced (strict 1-to-1)
        cl_m = vf.build_calibrated_clocks(mm10_recs, by_species=False)
        Xbb_m, cbb_m, Vbb_m, _, _ = preprocess_v13_matrices(mm10_recs, "v13b", cl_m, fit=False, prep=ck_v13b_bal["prep"])
        p_mm10_bal = predict_probs(m_v13b_bal, Xbb_m, cbb_m, Vbb_m, np.ones(len(mm10_recs), dtype=np.int64), device)

        # Mode 2: V13-A Unified + Fixed OrthologyGate (catalog mode)
        gate_v13a = og.OrthologyGate(
            str(PIPE_ROOT / "03_v13_model" / "v13a_unified_best.pth"),
            str(dmnd_p), str(self_p), diamond_bin=args.diamond_bin, n_threads=args.n_workers, device=str(device), variant="v13a",
        )
        mm10_gate_rows = gate_v13a.score_and_gate_records(mm10_recs, skip_diamond=True)
        mm10_actions = np.array([r["action"] for r in mm10_gate_rows])

        for cat in ("ortholog_one2one", "ortholog_one2many", "ortholog_many2many", "GLOBAL_CATALOG"):
            mask = np.ones(len(mm10_recs), dtype=bool) if cat == "GLOBAL_CATALOG" else (otypes == cat)
            n_cat = int(np.sum(mask))
            acts = mm10_actions[mask]
            act_cnts = {a: int(np.sum(acts == a)) for a in ("PASS_ORTHOLOG", "HOLD_TANDEM_REVIEW", "MASK_CHIMERIC_EXON", "REJECT_PARALOG")}
            mm10_summary[cat] = {
                "n": n_cat,
                "v13b_balanced_pass_pct": round(100.0 * float(np.mean(p_mm10_bal[mask] >= 0.50)), 2),
                "v13a_gate_actions": act_cnts,
                "v13a_gate_pass_or_hold_pct": round(100.0 * (act_cnts["PASS_ORTHOLOG"] + act_cnts["HOLD_TANDEM_REVIEW"] + act_cnts["MASK_CHIMERIC_EXON"]) / max(n_cat, 1), 2),
                "v13a_gate_pass_only_pct": round(100.0 * act_cnts["PASS_ORTHOLOG"] / max(n_cat, 1), 2),
            }

    # Step 3 (Suite 5): Real-World Skin Audit Replay + ALOX12B + PLA2G2F + GPAM/GPAT4/LPIN1
    bundle_dir = EVAL_DIR / "skin_replay_bundle"
    raw_fasta_dir = Path("/home/macatamo/keshav/virag_pipeline/output_curated_modules/fasta")
    ann_path = bundle_dir / "homo_sapiens_v116_mane_transcripts.txt"
    exon_lens: Dict[str, List[int]] = {}
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            f = line.split("\t")
            exon_lens[f[0]] = [int(p.split("-")[1]) - int(p.split("-")[0]) for p in f[7].split(",")]
            if f[2] == "-":
                exon_lens[f[0]] = exon_lens[f[0]][::-1]

    # Reuse build_skin_replay_records logic from run_phase5_forensic_eval
    sys.path.insert(0, str(EVAL_DIR))
    from run_phase5_forensic_eval import build_skin_replay_records
    skin_recs, scores_df, case_msa_trees = build_skin_replay_records(bundle_dir, data_root, args.n_workers, raw_fasta_dir=raw_fasta_dir)

    gate_bal = og.OrthologyGate(
        str(THIS_DIR / "v13b_balanced_best.pth"),
        str(dmnd_p), str(self_p), diamond_bin=args.diamond_bin, n_threads=args.n_workers, device=str(device), variant="v13b",
    )

    recs_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in skin_recs:
        recs_by_case[r["gene_model_id"].split("|")[0]].append(r)

    gate_rows_all = []
    for cid, crecs in recs_by_case.items():
        t_str, msa_m = case_msa_trees.get(cid, ("", {}))
        gate_rows_all.extend(gate_bal.score_and_gate_records(crecs, tree_nwk_str=t_str, aligned_cds_by_species=msa_m))

    gate_df = pd.DataFrame(gate_rows_all)
    gate_df["case_id"] = gate_df["gene_model_id"].apply(lambda s: s.split("|")[0])
    merged_skin = scores_df.merge(gate_df, on=["case_id", "species"], how="left", suffixes=("_v12", "_v13b_bal"))
    merged_skin.to_csv(THIS_DIR / "skin_replay_v13b_balanced_gate.tsv", sep="\t", index=False)

    # Clade-stratified Before (V12) vs After (V13-B_Balanced + Fixed Gate)
    per_sp_df = pd.read_csv(bundle_dir / "per_species.tsv", sep="\t", keep_default_na=False)
    sp_order = dict(zip(per_sp_df["assembly"], per_sp_df["order"]))
    def to_clade(o):
        if o == "Monotremata": return "Monotremes"
        if o == "Marsupialia": return "Marsupials"
        if o in ("Afrotheria", "Xenarthra"): return "Afrotheria/Xenarthra"
        if o == "Eulipotyphla": return "Eulipotyphla"
        return "Core Placentals"
    merged_skin["clade"] = merged_skin["species"].map(sp_order).map(to_clade)
    clade_summary = {}
    for cl in ("Monotremes", "Marsupials", "Afrotheria/Xenarthra", "Eulipotyphla", "Core Placentals"):
        sub = merged_skin[merged_skin["clade"] == cl]
        clade_summary[cl] = {
            "n": int(len(sub)),
            "v12_score_flagged": int((sub["projection_below_cutoff"].astype(str) == "True").sum()),
            "v13b_bal_non_pass": int((sub["action"] != "PASS_ORTHOLOG").sum()),
            "actions": sub["action"].value_counts().to_dict(),
        }

    fa_7 = ["ornAna2", "sarHar1", "HLphaCin1", "eriEur2", "sorAra2", "dasNov3", "HLproCap2"]
    fa_sub = merged_skin[merged_skin["species"].isin(fa_7)]

    # Archived Cetacean ALOX12B (ENST00000647874) & Bottlenose PLA2G2F (ENST00000375102)
    cetaceans = ["HLbalMys1", "HLdelLeu1", "HLorcOrc1", "HLturTru3", "balAcu1", "lipVex1", "phyCat1"]
    archived_verdicts: Dict[str, Any] = {}
    for gname, gtid, target_sps in [
        ("ALOX12B", "ENST00000647874", cetaceans),
        ("PLA2G2F", "ENST00000375102", ["HLturTru3"] + [s for s in cetaceans if s != "HLturTru3"]),
    ]:
        fa_p = raw_fasta_dir / f"{gtid}.fa"
        if fa_p.exists() and gtid in exon_lens:
            grecs = extract_single_gene_fasta_records(gname, gtid, fa_p, exon_lens[gtid], data_root, args.n_workers)
            grows = gate_bal.score_and_gate_records(grecs)
            archived_verdicts[gname] = [r for r in grows if r["species"] in target_sps]

    pof1b_sub = merged_skin[merged_skin["gene"] == "POF1B"]
    skin_verdicts = {
        "clade_summary": clade_summary,
        "false_alarm_7species_total": int(len(fa_sub)),
        "false_alarm_7species_v12": int((fa_sub["projection_below_cutoff"].astype(str) == "True").sum()),
        "false_alarm_7species_v13b_bal_non_pass": int((fa_sub["action"] != "PASS_ORTHOLOG").sum()),
        "pof1b_total": int(len(pof1b_sub)),
        "pof1b_non_pass": int((pof1b_sub["action"] != "PASS_ORTHOLOG").sum()),
        "awat2_HLbosInd1": merged_skin[(merged_skin["gene"] == "AWAT2") & (merged_skin["species"] == "HLbosInd1")][["species", "p_transcript", "delta_paralog_whole", "action", "reason"]].to_dict("records"),
        "serpinb7_HLpteVam2": merged_skin[(merged_skin["gene"] == "SERPINB7") & (merged_skin["species"] == "HLpteVam2")][["case_id", "p_transcript", "mask_exons", "action", "reason"]].to_dict("records"),
        "klk7_myoLuc2": merged_skin[(merged_skin["gene"] == "KLK7") & (merged_skin["species"] == "myoLuc2")][["case_id", "p_transcript", "mask_exons", "action", "reason"]].to_dict("records"),
        "crct1_monDom5": merged_skin[(merged_skin["gene"] == "CRCT1") & (merged_skin["species"] == "monDom5")][["case_id", "p_transcript", "action", "reason"]].to_dict("records"),
        "lgals7_pangolin": merged_skin[(merged_skin["gene"] == "LGALS7") & (merged_skin["species"].isin(["HLmanJav1", "manPen1"]))][["species", "p_transcript", "action", "reason", "is_tandem_family_caution", "sister_ds_ratio"]].to_dict("records"),
        "overall_action_counts": merged_skin["action"].value_counts().to_dict(),
        "archived_alox12b_pla2g2f": archived_verdicts,
    }

    out_json = {
        "seed": SEED,
        "step1a_balanced_val_thresholds": {"t_opt_v13a": round(t_opt_v13a, 4), "t_opt_v13b": round(t_opt_v13b, 4)},
        "step1b_v13b_balanced_val_metrics": bal_ckpt_metrics,
        "benchmarks": benchmarks,
        "mm10_dual_mode": mm10_summary,
        "skin_replay": skin_verdicts,
    }
    (THIS_DIR / "phase5_1_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Write final Markdown report
    md = ["# Phase 5.1 Polish & Calibration Report\n"]
    md.append(f"- **Balanced-Val Optimal Thresholds (Step 1A):** `V13-A t_opt = {t_opt_v13a:.2f}`, `V13-B t_opt = {t_opt_v13b:.2f}`")
    md.append(f"- **`V13-B_Balanced` (Step 1B, Best Balanced Val Ep {bal_ckpt_metrics['best_epoch']}):** `F1={bal_ckpt_metrics['f1']:.4f}`, `Spec={bal_ckpt_metrics['spec']:.4f}`\n")
    md.append("## 1. Zero-Leakage Benchmarks (Step 1A `t_opt` + Step 1B `V13-B_Balanced`)\n")
    md.append("| Benchmark | V13-B (`t=0.50`) F1 (FP/FN) | V13-B (`t_opt`) F1 (FP/FN) | **`V13-B_Balanced` (`t=0.50`) F1 (FP/FN)** | **`V13-B_Balanced` Spec / Rec** |")
    md.append("|---|---|---|---|---|")
    for bkey in ("curated_placental_disjoint", "non_placental_disjoint", "val_rn6", "val_bisBis1", "val_myoLuc2", "val_phyCat1", "val_monDom5", "val_ornAna2", "val_6sp_pooled"):
        b = benchmarks[bkey]
        r0, ro, rb = b["v13b_t050"], b["v13b_topt"], b["v13b_balanced_t050"]
        md.append(
            f"| {bkey} | {r0['f1']:.4f} ({r0['fp']}/{r0['fn']}) | {ro['f1']:.4f} ({ro['fp']}/{ro['fn']}) "
            f"| **{rb['f1']:.4f}** ({rb['fp']}/{rb['fn']}) | {rb['spec']:.4f} / {rb['rec']:.4f} |"
        )

    if mm10_summary:
        md.append("\n## 2. Mouse `mm10` Dual-Mode (`N=88,870`)\n")
        md.append("| Category | `V13-B_Balanced` (1:1) Pass% | `V13-A + Gate` Pass+Hold% | `V13-A + Gate` Actions (PASS / HOLD / MASK / REJECT) |")
        md.append("|---|---:|---:|---|")
        for cat, c in mm10_summary.items():
            ac = c["v13a_gate_actions"]
            md.append(f"| {cat} | {c['v13b_balanced_pass_pct']:.2f}% | {c['v13a_gate_pass_or_hold_pct']:.2f}% | {ac['PASS_ORTHOLOG']} / {ac['HOLD_TANDEM_REVIEW']} / {ac['MASK_CHIMERIC_EXON']} / {ac['REJECT_PARALOG']} |")

    md.append("\n## 3. Skin Audit Replay (`V13-B_Balanced` + Fixed `OrthologyGate`)\n")
    md.append(f"- **7 Distant/Basal Taxa:** V12 = `{skin_verdicts['false_alarm_7species_v12']}/{skin_verdicts['false_alarm_7species_total']}` -> V13-B_Bal + Gate = `{skin_verdicts['false_alarm_7species_v13b_bal_non_pass']}/{skin_verdicts['false_alarm_7species_total']}`")
    md.append(f"- **Clean Control `POF1B`:** `{skin_verdicts['pof1b_non_pass']}/{skin_verdicts['pof1b_total']}` non-PASS")
    md.append(f"- **Overall Actions (3,216):** `{skin_verdicts['overall_action_counts']}`")
    for k in ("awat2_HLbosInd1", "serpinb7_HLpteVam2", "klk7_myoLuc2", "crct1_monDom5", "lgals7_pangolin"):
        md.append(f"- **{k}:** `{skin_verdicts[k]}`")
    for gname, rows in archived_verdicts.items():
        md.append(f"\n### Archived Raw CESAR Projections: `{gname}`\n")
        for r in rows:
            md.append(f"- `{r['species']}`: `p={r['p_transcript']}`, `delta_whole={r['delta_paralog_whole']}`, `mask_exons={r['mask_exons']}`, **`{r['action']}`** (`{r['reason']}`)")

    (THIS_DIR / "PHASE5_1_FINAL_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (THIS_DIR / "PHASE5_1_DONE").write_text("OK\n", encoding="utf-8")
    logger.info("Phase 5.1 complete!")


if __name__ == "__main__":
    main()
