#!/usr/bin/env python3
# requires: torch>=2.0, pandas>=2.0, numpy>=1.24, scikit-learn>=1.3
"""
train_v13.py — Staged V13 Training (V13-A & V13-B) on Strictly Zero-Leakage Splits.

CPU & GPU Safety:
  - Enforces CUDA_VISIBLE_DEVICES="" (CPU-only, protects strata on GPU).
  - Caps each PyTorch training process to OMP_NUM_THREADS=12 / torch.set_num_threads(12).
  - Uses 40 workers for initial feature extraction + DIAMOND lookup, then runs V13-A
    and V13-B training concurrently (2 x 12 = 24 threads <= 48).
"""

import argparse
import json
import logging
import multiprocessing
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

THIS_DIR = Path(__file__).resolve().parent
PIPE_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(PIPE_ROOT / "02_v12_quickwins_and_baselines"))

import exon_confidence_profiler_v12_fixed as v12_fix
import v13_features as vf
from v13_model import V13ExonRNN

SEED = 42
OUTGROUP_SPECIES = {"monDom5", "sarHar1", "ornAna1", "ornAna2", "HLphaCin1"}
logger = logging.getLogger("train_v13")


def seed_everything(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class V13Dataset(Dataset):
    def __init__(
        self,
        X: List[np.ndarray],
        y: np.ndarray,
        clocks: np.ndarray,
        v_macro: np.ndarray,
        jitter_clock: bool = False,
    ) -> None:
        self.X = X
        self.y = y
        self.clocks = clocks
        self.v_macro = v_macro
        self.jitter_clock = jitter_clock

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        c = self.clocks[idx].copy()
        if self.jitter_clock:
            # Batch d_genome jitter simulation on relative clocks (indices 1 and 3)
            j = np.random.uniform(0.85, 1.15)
            c[1] *= j
            c[3] *= j
        return (
            torch.as_tensor(self.X[idx], dtype=torch.float32),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(c, dtype=torch.float32),
            torch.as_tensor(self.v_macro[idx], dtype=torch.float32),
        )


def collate_v13(batch):
    xs, ys, cs, vms = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    max_len = int(max(lengths))
    feat_dim = xs[0].shape[1]
    x_pad = torch.zeros(len(xs), max_len, feat_dim, dtype=torch.float32)
    for i, x in enumerate(xs):
        x_pad[i, : len(x)] = x
    return (
        x_pad,
        lengths,
        torch.tensor(ys, dtype=torch.float32),
        torch.stack(cs),
        torch.stack(vms),
    )


def masked_exon_focal_loss(
    exon_logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    gamma_pos: float = 1.0,
    gamma_neg: float = 5.0,
    alpha_pos: float = 0.15,
    alpha_neg: float = 0.85,
) -> torch.Tensor:
    ex_t = targets.unsqueeze(1).expand_as(exon_logits)
    p = torch.clamp(torch.sigmoid(exon_logits), 1e-7, 1.0 - 1e-7)
    pos_l = -alpha_pos * ((1.0 - p) ** gamma_pos) * torch.log(p) * ex_t
    neg_l = -alpha_neg * (p ** gamma_neg) * torch.log(1.0 - p) * (1.0 - ex_t)
    return torch.sum((pos_l + neg_l) * mask) / torch.sum(mask).clamp(min=1.0)


def asymmetric_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_pos: float = 1.0,
    gamma_neg: float = 5.0,
    alpha_pos: float = 0.15,
    alpha_neg: float = 0.85,
) -> torch.Tensor:
    p = torch.clamp(torch.sigmoid(logits), 1e-7, 1.0 - 1e-7)
    pos_l = -alpha_pos * ((1.0 - p) ** gamma_pos) * torch.log(p) * targets
    neg_l = -alpha_neg * (p ** gamma_neg) * torch.log(1.0 - p) * (1.0 - targets)
    return torch.mean(pos_l + neg_l)


def preprocess_v13_matrices(
    records: List[Dict[str, Any]],
    variant: str,
    clocks_raw: np.ndarray,
    fit: bool = True,
    prep: Optional[Dict[str, Any]] = None,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Build scaled X_list, clock_std, V_macro_arr, y_arr for V13-A or V13-B.
    Continuous exon indices: 0..16 (V12 cont) + 22..25 (4 frame/indel) [+ 26 (delta_paralog_exon)].
    Discrete/pos exon indices: 17..21 (3 V12 disc + delta_exon + total_exons).
    """
    n_v12_cont = 17
    disc_idx = [17, 18, 19, 20, 21]
    extra_cont_idx = [22, 23, 24, 25]

    raw_X = []
    raw_vm = []
    y_arr = np.array([r["label"] for r in records], dtype=np.int64)

    for r in records:
        xa = r["X_exon_v13a"]
        if variant == "v13b":
            x_full = np.hstack([xa, r["exon_delta_paralog"]])
            cont_cols = list(range(n_v12_cont)) + extra_cont_idx + [26]
        else:
            x_full = xa
            cont_cols = list(range(n_v12_cont)) + extra_cont_idx
        raw_X.append((x_full[:, cont_cols], x_full[:, disc_idx]))

        vm_v12 = r["V_macro_v12"]  # (L, 4)
        raw_vm.append((vm_v12, r["V_struct_extra"], r.get("macro_diamond")))

    flat_cont = np.vstack([c for c, _ in raw_X])
    flat_vm12 = np.vstack([v for v, _, _ in raw_vm])

    if fit:
        imputer = SimpleImputer(strategy="median")
        flat_cont_imp = imputer.fit_transform(flat_cont)
        scaler = StandardScaler()
        flat_cont_sc = scaler.fit_transform(flat_cont_imp)
        macro_medians = np.nan_to_num(np.nanmedian(flat_vm12, axis=0), nan=0.0)
        c_mean = np.mean(clocks_raw, axis=0)
        c_std = np.where(np.std(clocks_raw, axis=0) < 1e-6, 1.0, np.std(clocks_raw, axis=0))
        prep = {
            "imputer": imputer,
            "scaler": scaler,
            "macro_medians": macro_medians,
            "c_mean": c_mean,
            "c_std": c_std,
            "variant": variant,
        }
    else:
        imputer = prep["imputer"]
        scaler = prep["scaler"]
        macro_medians = prep["macro_medians"]
        c_mean = prep["c_mean"]
        c_std = prep["c_std"]
        flat_cont_sc = scaler.transform(imputer.transform(flat_cont))

    X_scaled: List[np.ndarray] = []
    cursor = 0
    for c_mat, d_mat in raw_X:
        L = len(c_mat)
        sc_slice = flat_cont_sc[cursor : cursor + L]
        # Re-assemble with VETO_IDX=12 preserved in the exact slot 12
        # sc_slice[:, :17] has V12 cont (idx 12 is max_kaks_window), sc_slice[:, 17:] has extra cont
        combined = np.hstack([sc_slice[:, :17], d_mat, sc_slice[:, 17:]]).astype(np.float32)
        X_scaled.append(combined)
        cursor += L

    V_list = []
    for vm12, v_ext, v_dmnd in raw_vm:
        imp12 = np.where(np.isnan(vm12), macro_medians, vm12)
        mean12 = np.mean(imp12, axis=0)
        if variant == "v13b":
            V_list.append(np.concatenate([mean12, v_ext, v_dmnd]).astype(np.float32))
        else:
            V_list.append(np.concatenate([mean12, v_ext]).astype(np.float32))

    V_arr = np.array(V_list, dtype=np.float32)
    clocks_std = ((clocks_raw - c_mean) / c_std).astype(np.float32)
    return X_scaled, clocks_std, V_arr, y_arr, prep


def eval_v13_model(
    model: V13ExonRNN,
    X_sc: List[np.ndarray],
    clocks_std: np.ndarray,
    V_arr: np.ndarray,
    y_arr: np.ndarray,
    batch_size: int = 256,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    ds = V13Dataset(X_sc, y_arr, clocks_std, V_arr, jitter_clock=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_v13, num_workers=0)
    probs = []
    model.eval()
    with torch.no_grad():
        for x_pad, lengths, _, c_st, v_m in loader:
            logits, _, _, _, _ = model(x_pad, lengths, c_st, v_m)
            probs.append(torch.sigmoid(logits).numpy().reshape(-1))
    p = np.concatenate(probs, axis=0)
    preds = (p >= 0.50).astype(int)
    auc = float(roc_auc_score(y_arr, p)) if len(np.unique(y_arr)) > 1 else float("nan")
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_arr, preds, labels=[0, 1]).ravel()]
    metrics = {
        "n": int(len(y_arr)),
        "auc": round(auc, 5),
        "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 5),
        "prec": round(float(precision_score(y_arr, preds, zero_division=0)), 5),
        "rec": round(float(recall_score(y_arr, preds, zero_division=0)), 5),
        "spec": round(float(tn / max(tn + fp, 1)), 5),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
    return p, metrics


def train_single_v13_job(job_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Train one V13 model in an isolated 12-thread CPU process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "12"
    os.environ["MKL_NUM_THREADS"] = "12"
    torch.set_num_threads(12)
    torch.set_num_interop_threads(2)
    seed_everything(SEED)

    name = job_cfg["name"]
    variant = job_cfg["variant"]
    tr_records = job_cfg["train_records"]
    va_records = job_cfg["val_records"]
    tr_clocks = job_cfg["train_clocks"]
    va_clocks = job_cfg["val_clocks"]
    epochs = job_cfg["epochs"]
    out_ckpt = Path(job_cfg["ckpt_path"])

    X_tr, c_tr, V_tr, y_tr, prep = preprocess_v13_matrices(tr_records, variant, tr_clocks, fit=True)
    X_va, c_va, V_va, y_va, _ = preprocess_v13_matrices(va_records, variant, va_clocks, fit=False, prep=prep)

    # Balanced multi-clade + pos/neg sampling
    weights = np.ones(len(tr_records), dtype=np.float64)
    if job_cfg.get("balanced_clade", True):
        strata = [
            f"{'out' if r['species'] in OUTGROUP_SPECIES else 'pl'}_{r['label']}"
            for r in tr_records
        ]
        counts: Dict[str, int] = {}
        for s in strata:
            counts[s] = counts.get(s, 0) + 1
        for i, s in enumerate(strata):
            weights[i] = 1.0 / max(counts[s], 1)

    sampler = WeightedRandomSampler(weights, num_samples=len(tr_records), replacement=True)
    tr_ds = V13Dataset(X_tr, y_tr, c_tr, V_tr, jitter_clock=True)
    g = torch.Generator()
    g.manual_seed(SEED)
    tr_loader = DataLoader(tr_ds, batch_size=256, sampler=sampler, collate_fn=collate_v13, num_workers=0, generator=g)

    input_dim = X_tr[0].shape[1] - 1  # minus VETO_IDX=12
    macro_dim = V_tr.shape[1]
    model = V13ExonRNN(input_dim=input_dim, macro_dim=macro_dim, clock_dim=4, hidden_dim=128, num_layers=2, dropout=0.2, tau=0.10, veto_idx=12)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epochs * len(tr_loader), pct_start=0.3, anneal_strategy="cos"
    )

    best_val_f1 = -1.0
    best_state = None
    best_metrics = None

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for x_pad, lengths, targets, c_st, v_m in tr_loader:
            optimizer.zero_grad()
            logit_trans, ex_logits, _, _, _ = model(x_pad, lengths, c_st, v_m)
            mask = torch.arange(ex_logits.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
            loss = asymmetric_focal_loss(logit_trans, targets) + 0.30 * masked_exon_focal_loss(ex_logits, targets, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += float(loss.item())

        _, val_m = eval_v13_model(model, X_va, c_va, V_va, y_va)
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_metrics = dict(val_m)
            best_metrics["best_epoch"] = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            logger.info("[%s] Epoch %02d/%02d | loss=%.4f | val_F1=%.4f (best=%.4f @ ep%d)",
                        name, epoch, epochs, tot_loss / max(len(tr_loader), 1), val_m["f1"], best_val_f1, best_metrics["best_epoch"])

    ckpt_payload = {
        "model_state_dict": best_state,
        "prep": prep,
        "input_dim": input_dim,
        "macro_dim": macro_dim,
        "variant": variant,
        "best_val_metrics": best_metrics,
        "seed": SEED,
    }
    torch.save(ckpt_payload, str(out_ckpt))
    logger.info("[%s] Saved best checkpoint -> %s (val F1=%.4f)", name, out_ckpt, best_val_f1)
    return {"name": name, "ckpt_path": str(out_ckpt), "val_metrics": best_metrics}


def prepare_cached_datasets(data_root: Path, diamond_bin: str, n_workers: int) -> Path:
    cache_dir = THIS_DIR / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    curated_cache = cache_dir / "v13_curated_pooled.pkl"
    val_cache = cache_dir / "v13_ensembl_val.pkl"

    dmnd_path = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane.dmnd"
    self_tsv = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_self_paralogs.tsv"
    self_table = vf.load_self_paralog_table(self_tsv)

    if not curated_cache.exists():
        dfs = []
        for p in (
            data_root / "Training_data" / "train_curated.csv",
            data_root / "Training_data" / "test_curated.csv",
            data_root / "non_placental_training_data" / "train_non_placental_v3.csv",
            data_root / "non_placental_training_data" / "test_non_placental_v3.csv",
        ):
            logger.info("Loading %s for V13 feature extraction...", p)
            dfs.append(pd.read_csv(p))
        df_all = pd.concat(dfs, ignore_index=True)
        # Deduplicate exact (gene_model_id, exon_number) across pooled CSVs
        df_all = df_all.drop_duplicates(subset=["gene_model_id", "exon_number"]).reset_index(drop=True)
        records = vf.extract_v13_base_features(df_all, data_root, n_workers=n_workers)
        vf.compute_diamond_competitive_features(records, dmnd_path, self_table, diamond_bin, n_threads=n_workers)
        with curated_cache.open("wb") as fh:
            pickle.dump(records, fh)
        logger.info("Cached %d curated V13 models -> %s", len(records), curated_cache)

    if not val_cache.exists():
        val_dict: Dict[str, List[Dict[str, Any]]] = {}
        for sp in ("rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"):
            p = data_root / "ensembl_validation" / f"raw_validation_data_{sp}.csv"
            df = pd.read_csv(p)
            grp_ts = df.groupby(["transcript_id", "species"])
            is_new_lbl = grp_ts["label"].diff().fillna(0) != 0
            is_drop_ex = grp_ts["exon_number"].diff().fillna(1) <= 0
            df["instance_idx"] = (is_new_lbl | is_drop_ex).groupby([df["transcript_id"], df["species"]]).cumsum()
            lbl_tag = df["label"].map({1: "ortho", 0: "para"}).fillna("unk")
            df["gene_model_id"] = df["transcript_id"].astype(str) + "_" + df["species"].astype(str) + "_" + lbl_tag + "_" + df["instance_idx"].astype(str)
            recs = vf.extract_v13_base_features(df, data_root, n_workers=n_workers)
            vf.compute_diamond_competitive_features(recs, dmnd_path, self_table, diamond_bin, n_threads=n_workers)
            val_dict[sp] = recs
        with val_cache.open("wb") as fh:
            pickle.dump(val_dict, fh)
        logger.info("Cached Ensembl 6-species V13 features -> %s", val_cache)

    return curated_cache


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Train V13-A and V13-B models on zero-leakage split.")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--diamond_bin", default="/home/macatamo/keshav/v13_orthology_pipeline/.venv/bin/diamond")
    parser.add_argument("--n_workers", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    data_root = v12_fix.detect_data_root(args.data_root)
    curated_cache = prepare_cached_datasets(data_root, args.diamond_bin, args.n_workers)

    with curated_cache.open("rb") as fh:
        all_records: List[Dict[str, Any]] = pickle.load(fh)

    zero_m = json.loads((PIPE_ROOT / "00_existing_data_audit" / "v13_zero_leakage_manifest.json").read_text(encoding="utf-8"))
    tr_tids = set(zero_m["train_transcripts"])
    va_tids = set(zero_m["val_transcripts"])

    tr_records = [r for r in all_records if r["transcript_id"] in tr_tids]
    va_records = [r for r in all_records if r["transcript_id"] in va_tids]
    tr_clocks = vf.build_calibrated_clocks(tr_records, by_species=True)
    va_clocks = vf.build_calibrated_clocks(va_records, by_species=True)

    logger.info("Zero-leakage V13 splits: Train=%d models, Val=%d models", len(tr_records), len(va_records))

    # Stage 1 concurrent batch: V13-A Unified + V13-B Unified (2 x 12 = 24 threads)
    jobs_batch1 = [
        {
            "name": "V13-A_Unified",
            "variant": "v13a",
            "train_records": tr_records,
            "val_records": va_records,
            "train_clocks": tr_clocks,
            "val_clocks": va_clocks,
            "epochs": args.epochs,
            "balanced_clade": True,
            "ckpt_path": str(THIS_DIR / "v13a_unified_best.pth"),
        },
        {
            "name": "V13-B_Unified",
            "variant": "v13b",
            "train_records": tr_records,
            "val_records": va_records,
            "train_clocks": tr_clocks,
            "val_clocks": va_clocks,
            "epochs": args.epochs,
            "balanced_clade": True,
            "ckpt_path": str(THIS_DIR / "v13b_unified_best.pth"),
        },
    ]

    with multiprocessing.Pool(processes=2) as pool:
        res_batch1 = pool.map(train_single_v13_job, jobs_batch1)

    # Dual-Expert V13-A ablation check (Placental expert + Outgroup expert)
    pl_tr_idx = [i for i, r in enumerate(tr_records) if r["species"] not in OUTGROUP_SPECIES]
    pl_va_idx = [i for i, r in enumerate(va_records) if r["species"] not in OUTGROUP_SPECIES]
    out_va_idx = [i for i, r in enumerate(va_records) if r["species"] in OUTGROUP_SPECIES]

    jobs_batch2 = [
        {
            "name": "V13-A_Dual_Placental",
            "variant": "v13a",
            "train_records": [tr_records[i] for i in pl_tr_idx],
            "val_records": [va_records[i] for i in pl_va_idx],
            "train_clocks": tr_clocks[pl_tr_idx],
            "val_clocks": va_clocks[pl_va_idx],
            "epochs": args.epochs,
            "balanced_clade": False,
            "ckpt_path": str(THIS_DIR / "v13a_dual_placental_best.pth"),
        },
        {
            "name": "V13-A_Dual_Outgroup",
            "variant": "v13a",
            "train_records": tr_records,
            "val_records": [va_records[i] for i in out_va_idx],
            "train_clocks": tr_clocks,
            "val_clocks": va_clocks[out_va_idx],
            "epochs": args.epochs,
            "balanced_clade": True,
            "ckpt_path": str(THIS_DIR / "v13a_dual_outgroup_best.pth"),
        },
    ]

    with multiprocessing.Pool(processes=2) as pool:
        res_batch2 = pool.map(train_single_v13_job, jobs_batch2)

    summary = {"seed": SEED, "models": res_batch1 + res_batch2}
    (THIS_DIR / "v13_training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (THIS_DIR / "PHASE3_DONE").write_text("OK\n", encoding="utf-8")
    logger.info("Phase 3 complete!")


if __name__ == "__main__":
    main()
