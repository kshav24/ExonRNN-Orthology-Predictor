#!/usr/bin/env python3
# requires: torch>=2.0, pandas>=2.0, numpy>=1.24, scikit-learn>=1.3
"""
exon_confidence_profiler_v12_fixed.py — Patched V12 Inference (Phase 2 Quick Wins).

Fixes vs legacy exon_confidence_profiler.py:
  1. Defaults --checkpoint_non_placental to V3 (dl_v12_v3_best_seed.pth) instead of V4.
  2. Adds Batch/Species-Level Blind Gating (d_genome = percentile(d_raw, 25) or median,
     or explicit --species_d_genome) instead of per-gene d_raw gating.
  3. Includes Koala (HLphaCin / phaCin) in the outgroup assembly list when --clade=auto.
  4. Parameterized --data_root (no hardcoded /mnt/c/work/... path).
"""

import argparse
import json
import logging
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("v12_fixed_profiler")


def detect_data_root(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit)
    for cand in (
        Path("/home/macatamo/keshav/profiler_testing"),
        Path("/mnt/c/work/profiler_testing"),
    ):
        if (cand / "dl_model" / "v12").is_dir():
            return cand
    raise FileNotFoundError("Cannot auto-detect profiler_testing data_root; pass --data_root")


def load_v12_modules(data_root: Path):
    dl_dir = str(data_root / "dl_model")
    v12_dir = str(data_root / "dl_model" / "v12")
    for p in (v12_dir, dl_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    import train_v12_fresh as v12_mod
    return v12_mod


def extract_dataset(csv_path: str, v12_mod, n_workers: int = 20):
    logger.info("Loading raw CSV: %s", csv_path)
    df = pd.read_csv(csv_path)

    has_label = "label" in df.columns
    if "gene_model_id" in df.columns:
        pass
    elif has_label:
        grp_tl = df.groupby(["transcript_id", "label"])
        is_drop_exon = grp_tl["exon_number"].diff().fillna(1) <= 0
        df["instance_idx"] = is_drop_exon.groupby([df["transcript_id"], df["label"]]).cumsum()
        df["gene_model_id"] = (
            df["transcript_id"].astype(str)
            + "_"
            + df["species"].astype(str)
            + "_lbl"
            + df["label"].astype(str)
            + "_inst"
            + df["instance_idx"].astype(str)
        )
    else:
        df["gene_model_id"] = df["transcript_id"].astype(str)
        df["label"] = 1

    df = df[df["ref_seq"].notna() & df["query_seq"].notna()].copy()
    is_pure_n = df["query_seq"].astype(str).apply(lambda s: all(c in "N?" for c in s.strip().upper()))
    df = df[~is_pure_n].copy()

    grouped = df.groupby("gene_model_id", sort=False)
    group_data_list = [(g_id, grp.copy()) for g_id, grp in grouped]

    t0 = time.time()
    with Pool(n_workers) as pool:
        results = pool.map(v12_mod._process_gene_model_group, group_data_list, chunksize=50)

    results = [r for r in results if r is not None]
    model_ids = [r[0] for r in results]
    X_raw = [r[1] for r in results]
    d_raw = np.array([r[2] for r in results], dtype=np.float32)
    y_raw = np.array([r[3] for r in results], dtype=np.int64) if has_label else None
    V_macro_raw = [r[4] for r in results]
    logger.info("Extracted %d models in %.1fs", len(results), time.time() - t0)
    return model_ids, X_raw, d_raw, y_raw, V_macro_raw


def apply_scaling(X_raw, V_macro_raw, d_raw, ckpt, n_cont: int):
    imputer_stats = ckpt["imputer_statistics"]
    scaler_mean = ckpt["scaler_mean"]
    scaler_scale = ckpt["scaler_scale"]
    macro_medians = ckpt["macro_medians"]
    d_mean = ckpt["d_mean"]
    d_std = ckpt["d_std"]

    X_scaled = []
    for x in X_raw:
        cont = x[:, :n_cont].copy()
        cont = np.where(np.isnan(cont), imputer_stats, cont)
        cont = (cont - scaler_mean) / scaler_scale
        disc = x[:, n_cont:]
        X_scaled.append(np.hstack([cont, disc]).astype(np.float32))

    V_macro_list = []
    for vm in V_macro_raw:
        imp_vm = np.where(np.isnan(vm), macro_medians, vm)
        V_macro_list.append(np.mean(imp_vm, axis=0))
    V_macro_arr = np.array(V_macro_list, dtype=np.float32)
    d_norm = (d_raw - d_mean) / d_std
    return X_scaled, V_macro_arr, d_norm


class EvalExonDataset(Dataset):
    def __init__(self, X, y, d, vm):
        self.X, self.y, self.d, self.vm = X, y, d, vm

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        y_val = self.y[idx] if self.y is not None else 0
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.long),
            torch.tensor(self.d[idx], dtype=torch.float32),
            torch.tensor(self.vm[idx], dtype=torch.float32),
        )


def collate_eval(batch):
    xs, ys, ds, vms = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    padded_x = pad_sequence(xs, batch_first=True, padding_value=0.0)
    return padded_x, torch.stack(ys), torch.stack(ds), torch.stack(vms), lengths


def run_model_forward(model, X_sc, d_sc, V_sc, y_arr, device, batch_size: int = 256):
    dataset = EvalExonDataset(X_sc, y_arr, d_sc, V_sc)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_eval, num_workers=0)
    p_trans_list, p_ex_list, attn_list = [], [], []
    with torch.no_grad():
        for x, _, d, vm, l in loader:
            x, d, vm = x.to(device), d.to(device), vm.to(device)
            logits, ex_logits, attn_w, _, _ = model(x, l, d, vm)
            p_trans_list.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
            p_ex = torch.sigmoid(ex_logits).cpu().numpy()
            attn = attn_w.squeeze(-1).cpu().numpy()
            l_np = l.cpu().numpy()
            for b in range(len(l_np)):
                ne = int(l_np[b])
                p_ex_list.append(p_ex[b, :ne])
                attn_list.append(attn[b, :ne])
    return {
        "p_trans": np.concatenate(p_trans_list, axis=0),
        "p_ex": p_ex_list,
        "attn": attn_list,
    }


def compute_batch_d_genome(d_raw: np.ndarray, stat: str = "p25") -> float:
    if len(d_raw) == 0:
        return 0.0
    if stat == "median":
        return float(np.median(d_raw))
    return float(np.percentile(d_raw, 25))


def sigmoid_gate(val: float, center: float, slope: float) -> float:
    z = max(min((val - center) / max(slope, 1e-5), 30.0), -30.0)
    return float(1.0 / (1.0 + np.exp(-z)))


def profile_gene_models_v12_fixed(
    model_plac,
    ckpt_plac,
    X_raw,
    d_raw: np.ndarray,
    V_raw,
    y_raw,
    model_ids: List[str],
    device: torch.device,
    v12_mod,
    model_non=None,
    ckpt_non=None,
    clade: str = "batch_blind",
    d_genome_stat: str = "p25",
    species_d_genome: Optional[float] = None,
    gate_center: Optional[float] = None,
    gate_slope: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict]:
    n_cont = len(v12_mod.CONT_FEATS)
    X_sc_plac, V_sc_plac, d_sc_plac = apply_scaling(X_raw, V_raw, d_raw, ckpt_plac, n_cont)
    res_plac = run_model_forward(model_plac, X_sc_plac, d_sc_plac, V_sc_plac, y_raw, device)

    res_non = None
    if model_non is not None and ckpt_non is not None:
        X_sc_non, V_sc_non, d_sc_non = apply_scaling(X_raw, V_raw, d_raw, ckpt_non, n_cont)
        res_non = run_model_forward(model_non, X_sc_non, d_sc_non, V_sc_non, y_raw, device)

    if gate_center is None:
        gate_center = 0.19 if d_genome_stat == "p25" else 0.30
    if gate_slope is None:
        gate_slope = 0.015 if d_genome_stat == "p25" else 0.025

    d_genome = float(species_d_genome) if species_d_genome is not None else compute_batch_d_genome(d_raw, d_genome_stat)
    g_batch = sigmoid_gate(d_genome, gate_center, gate_slope)

    records = []
    outgroup_tags = ("monDom", "ornAna", "sarHar", "HLphaCin", "phaCin", "galGal", "xenTro")
    placental_tags = ("hg38", "mm10", "rn6", "bisBis", "myoLuc", "phyCat", "canFam", "equCab", "bosTau")

    for i, m_id in enumerate(model_ids):
        k2p = float(d_raw[i])
        pt_plac = float(res_plac["p_trans"][i])
        if res_non is not None:
            pt_non = float(res_non["p_trans"][i])
            if clade == "placental":
                g = 0.0
            elif clade in ("non_placental", "marsupial", "monotreme", "outgroup"):
                g = 1.0
            elif clade == "batch_blind":
                g = g_batch
            elif clade == "per_gene_blind":
                g = sigmoid_gate(k2p, 0.425, 0.04)
            else:
                if any(og in str(m_id) for og in outgroup_tags):
                    g = 1.0
                elif any(pl in str(m_id) for pl in placental_tags):
                    g = 0.0
                else:
                    g = g_batch
            pt = (1.0 - g) * pt_plac + g * pt_non
        else:
            pt_non = np.nan
            g = 0.0
            pt = pt_plac

        rec = {
            "gene_model_id": m_id,
            "k2p_distance": k2p,
            "d_genome": d_genome,
            "gate_weight_non_placental": g,
            "p_transcript": pt,
            "p_transcript_placental": pt_plac,
            "p_transcript_non_placental": pt_non,
        }
        if y_raw is not None:
            rec["true_label"] = int(y_raw[i])
        records.append(rec)

    meta = {"d_genome": d_genome, "d_genome_stat": d_genome_stat, "g_batch": g_batch, "clade": clade}
    return pd.DataFrame(records), meta


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Patched V12 Exon Confidence Profiler.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--checkpoint_placental", default=None)
    parser.add_argument("--checkpoint_non_placental", default=None)
    parser.add_argument("--clade", default="batch_blind", choices=["batch_blind", "auto", "placental", "non_placental", "per_gene_blind"])
    parser.add_argument("--d_genome_stat", default="p25", choices=["p25", "median"])
    parser.add_argument("--species_d_genome", type=float, default=None)
    parser.add_argument("--n_workers", type=int, default=20)
    args = parser.parse_args()

    data_root = detect_data_root(args.data_root)
    v12_mod = load_v12_modules(data_root)
    device = torch.device("cpu")

    ckpt_plac_p = args.checkpoint_placental or str(data_root / "dl_model" / "v12" / "dl_v12_best_seed.pth")
    ckpt_non_p = args.checkpoint_non_placental or str(data_root / "dl_model" / "v12" / "dl_v12_v3_best_seed.pth")

    ckpt_plac = torch.load(ckpt_plac_p, map_location=device, weights_only=False)
    m_plac = v12_mod.DistanceMarginExonRNN(input_dim=21, hidden_dim=128, num_layers=2, dropout=0.2, macro_dim=4, tau=0.10, veto_idx=v12_mod.VETO_IDX)
    m_plac.load_state_dict(ckpt_plac["model_state_dict"])
    m_plac.eval()

    ckpt_non = torch.load(ckpt_non_p, map_location=device, weights_only=False)
    m_non = v12_mod.DistanceMarginExonRNN(input_dim=21, hidden_dim=128, num_layers=2, dropout=0.2, macro_dim=4, tau=0.10, veto_idx=v12_mod.VETO_IDX)
    m_non.load_state_dict(ckpt_non["model_state_dict"])
    m_non.eval()

    m_ids, X_raw, d_raw, y_raw, V_raw = extract_dataset(args.csv, v12_mod, n_workers=args.n_workers)
    df_out, meta = profile_gene_models_v12_fixed(
        m_plac, ckpt_plac, X_raw, d_raw, V_raw, y_raw, m_ids, device, v12_mod,
        model_non=m_non, ckpt_non=ckpt_non, clade=args.clade,
        d_genome_stat=args.d_genome_stat, species_d_genome=args.species_d_genome,
    )
    df_out.to_csv(args.out_csv, index=False)

    summary = {"meta": meta, "n_models": len(df_out)}
    if y_raw is not None:
        y = df_out["true_label"].values
        p = df_out["p_transcript"].values
        preds = (p >= 0.50).astype(int)
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, preds, labels=[0, 1]).ravel()]
        summary["metrics"] = {
            "auc": float(roc_auc_score(y, p)),
            "f1": float(f1_score(y, preds)),
            "prec": float(precision_score(y, preds)),
            "rec": float(recall_score(y, preds)),
            "spec": float(tn / max(tn + fp, 1)),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved %s and %s", args.out_csv, args.out_json)


if __name__ == "__main__":
    main()
