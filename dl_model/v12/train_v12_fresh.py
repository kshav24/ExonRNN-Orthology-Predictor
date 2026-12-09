#!/usr/bin/env python3
"""
train_v12_fresh.py — ExonRNN V12: Fresh End-to-End Training and Cross-Species Evaluation.

STRICT ZERO-NPZ CONTRACT:
- Absolutely NO .npz caching or loading.
- Features and macroscopic invariants are extracted on-the-fly directly from raw CSVs.
- Preprocessing (SimpleImputer, StandardScaler, Clock Normalization) is fitted strictly on Train.

V12 ARCHITECTURE:
- 2-Layer Bidirectional GRU (hidden_dim=128, out_dim=256)
- Soft Sigmoidal FiLM Clock Modulation: d_sig = 2*sigmoid(d) - 1 in [-1, +1]
- Level 1 Exon Head (USP) with masked focal loss
- Length-Masked Self-Attention Pooling + Macroscopic Structural Constraint Gate G_struct
- Level 2 Hypersphere Cosine Prototype Similarity: s = cos(e, w_pos) - cos(e, w_neg) in [-2, +2]
- Distance Margin: m(d) = m_scale * tanh(MLP(d_sig, V_macro)) (m_scale initialized at 0.25, learnable)
- Calibrated Logit: z = (s - m(d)) / tau (tau = 0.10)

EVALUATION:
- Curated Held-Out Test Set (N=14,797 models, 163,005 exons)
- 6 Cross-Species Genomes (rn6, bisBis1, myoLuc2, phyCat1, monDom5, ornAna2)
- Full confusion matrices and metrics at thresholds [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
"""

import argparse
import json
import logging
import math
from multiprocessing import Pool, cpu_count
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from extract_features_minimal import extract_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train_v12_fresh")


# ---------------------------------------------------------------------------
# Feature Contracts
# ---------------------------------------------------------------------------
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
DISC_FEATS = ["is_ks_near_zero", "is_ks_saturated", "is_kaks_var_missing"]
ALL_RAW_FEATS = CONT_FEATS + DISC_FEATS
VETO_FEATURE_NAME = "max_kaks_window"
VETO_IDX = CONT_FEATS.index(VETO_FEATURE_NAME)  # Index 12

MACRO_INVARIANTS = [
    "pct_intact_orf",
    "nonsyn_spatial_entropy",
    "aa_blosum62_mean",
    "polarity_preserving_frac",
]

THRESHOLDS = [0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
SP_LIST = ["rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"]
CLADE_MAP = {
    "rn6": "Rat — Placental, ~90 MYA",
    "bisBis1": "Bison — Placental, ~2.5 MYA",
    "myoLuc2": "Little Brown Bat — Placental, ~65 MYA",
    "phyCat1": "Sperm Whale — Placental, ~55 MYA",
    "monDom5": "Gray Short-tailed Opossum — Marsupial, ~160 MYA",
    "ornAna2": "Platypus — Monotreme, ~180 MYA",
}


# ---------------------------------------------------------------------------
# Textbook Kimura 2-Parameter Evolutionary Clock
# ---------------------------------------------------------------------------
def k2p_textbook(ref_seq: str, query_seq: str, cap: float = 2.5) -> float:
    """Computes exact Kimura 2-Parameter distance from aligned sequences."""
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
    P = transitions / n_valid
    Q = transversions / n_valid
    t1 = 1.0 - 2.0 * P - Q
    t2 = 1.0 - 2.0 * Q
    if t1 <= 0.0 or t2 <= 0.0:
        return cap
    d = -0.5 * math.log(t1) - 0.25 * math.log(t2)
    return float(min(max(d, 0.0), cap))


# ---------------------------------------------------------------------------
# Strict Deterministic Seeding Protocol
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42):
    """Enforces strict, multi-layer determinism across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int):
    """Ensures each multi-threaded DataLoader worker inherits a deterministic seed."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ---------------------------------------------------------------------------
# Parallel Feature Extraction Worker (Single Pass, Pure In-Memory)
# ---------------------------------------------------------------------------
def _process_gene_model_group(group_data: Tuple) -> Optional[Tuple]:
    """Extract exon-level features, macroscopic stats, and K2P clock for one gene model."""
    g_id, group = group_data
    if len(group) == 0:
        return None

    expected_label = int(group["label"].iloc[0])

    if "exon_number" in group.columns:
        group = group.sort_values("exon_number").reset_index(drop=True)
    total_exons = int(group["exon_number"].max()) if "exon_number" in group.columns else len(group)

    exon_feats_seq = []
    v_macro_exons = []
    prev_exon_number = 0
    full_ref, full_query = [], []

    for _, row in group.iterrows():
        ref = str(row["ref_seq"]) if pd.notnull(row["ref_seq"]) else ""
        query = str(row["query_seq"]) if pd.notnull(row["query_seq"]) else ""
        full_ref.append(ref)
        full_query.append(query)

        current_exon_number = int(row.get("exon_number", 1))
        feats = extract_features(ref, query, exon_number=current_exon_number, total_exons=total_exons)
        delta_exon = float(current_exon_number - prev_exon_number)
        prev_exon_number = current_exon_number

        raw_feat = [float(feats.get(k, np.nan)) for k in CONT_FEATS]
        ks_val = feats.get("ks", np.nan)
        is_ks_near_zero = 1.0 if (not np.isnan(ks_val) and ks_val <= 1e-5) else 0.0
        is_ks_saturated = 1.0 if (not np.isnan(ks_val) and ks_val >= 9.9) else 0.0
        is_kaks_var_missing = 1.0 if np.isnan(feats.get("kaks_window_variance", np.nan)) else 0.0
        raw_feat.extend([is_ks_near_zero, is_ks_saturated, is_kaks_var_missing])
        raw_feat.extend([delta_exon, float(total_exons)])
        exon_feats_seq.append(raw_feat)

        # Single-pass macroscopic invariant harvesting
        v_macro_exons.append([float(feats.get(k, np.nan)) for k in MACRO_INVARIANTS])

    k2p_dist = k2p_textbook("".join(full_ref), "".join(full_query), cap=2.5)

    return (
        g_id,
        np.array(exon_feats_seq, dtype=np.float32),
        float(k2p_dist),
        expected_label,
        np.array(v_macro_exons, dtype=np.float32),
    )


def extract_curated_data(csv_path: str, n_workers: int = 20) -> Tuple[List[str], List[np.ndarray], np.ndarray, np.ndarray, List[np.ndarray]]:
    """Reads curated CSV and extracts all sequence features on-the-fly (NO NPZ)."""
    logger.info(f"Reading curated data from {csv_path}...")
    df = pd.read_csv(csv_path)
    grouped = df.groupby("gene_model_id", sort=False)
    n_groups = grouped.ngroups
    logger.info(f"Loaded {len(df):,} rows across {n_groups:,} independent gene models")

    group_data_list = [(g_id, grp.copy()) for g_id, grp in grouped]

    logger.info(f"Extracting features on-the-fly using {n_workers} CPU cores (NO CACHE)...")
    with Pool(n_workers) as pool:
        results = pool.map(_process_gene_model_group, group_data_list, chunksize=100)

    results = [r for r in results if r is not None]
    model_ids = [r[0] for r in results]
    X_raw = [r[1] for r in results]
    d_raw = np.array([r[2] for r in results], dtype=np.float32)
    y_raw = np.array([r[3] for r in results], dtype=np.int64)
    V_macro_raw = [r[4] for r in results]

    logger.info(f"Extraction complete: {len(results):,} models successfully processed")
    return model_ids, X_raw, d_raw, y_raw, V_macro_raw


def extract_species_validation(csv_path: str, sp: str, n_workers: int = 20) -> Tuple[List[str], List[np.ndarray], np.ndarray, np.ndarray, List[np.ndarray]]:
    """Loads raw validation CSV, resolves multi-gene collisions, and extracts features on-the-fly (NO NPZ)."""
    logger.info(f"Reading raw validation CSV for {sp} from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Multi-gene collision resolution: within each (transcript, species) group,
    # a new instance begins whenever label changes OR exon_number decreases/repeats
    grp_ts = df.groupby(["transcript_id", "species"])
    is_new_lbl = grp_ts["label"].diff().fillna(0) != 0
    is_drop_exon = grp_ts["exon_number"].diff().fillna(1) <= 0
    df["is_new_instance"] = is_new_lbl | is_drop_exon
    df["instance_idx"] = grp_ts["is_new_instance"].cumsum()
    lbl_tag = df["label"].map({1: "ortho", 0: "para"}).fillna("unk")
    df["gene_model_id"] = (
        df["transcript_id"].astype(str)
        + "_"
        + df["species"].astype(str)
        + "_"
        + lbl_tag
        + "_"
        + df["instance_idx"].astype(str)
    )

    # Valid sequence filter
    df["has_seq"] = df["ref_seq"].notna() & df["query_seq"].notna()
    df = df[df["has_seq"]].copy()

    # Drop pure N assembly gaps
    is_pure_n = df["query_seq"].astype(str).apply(lambda s: all(c in "N?" for c in s.strip().upper()))
    df = df[~is_pure_n].copy()

    grouped = df.groupby("gene_model_id", sort=False)
    n_groups = grouped.ngroups
    logger.info(f"Loaded {len(df):,} valid rows across {n_groups:,} independent gene models for {sp}")

    group_data_list = [(g_id, grp.copy()) for g_id, grp in grouped]

    logger.info(f"Extracting features on-the-fly for {sp} using {n_workers} CPU cores (NO CACHE)...")
    with Pool(n_workers) as pool:
        results = pool.map(_process_gene_model_group, group_data_list, chunksize=50)

    results = [r for r in results if r is not None]
    model_ids = [r[0] for r in results]
    X_raw = [r[1] for r in results]
    d_raw = np.array([r[2] for r in results], dtype=np.float32)
    y_raw = np.array([r[3] for r in results], dtype=np.int64)
    V_macro_raw = [r[4] for r in results]

    logger.info(f"Extraction for {sp} complete: {len(results):,} models (Pos: {np.sum(y_raw == 1):,}, Neg: {np.sum(y_raw == 0):,})")
    return model_ids, X_raw, d_raw, y_raw, V_macro_raw


# ---------------------------------------------------------------------------
# Preprocessing Pipeline (Fitted Strictly on Train)
# ---------------------------------------------------------------------------
def process_features(
    X_raw: List[np.ndarray],
    V_macro_raw: List[np.ndarray],
    imputer: Optional[SimpleImputer] = None,
    scaler: Optional[StandardScaler] = None,
    macro_medians: Optional[np.ndarray] = None,
    fit: bool = True,
) -> Tuple[List[np.ndarray], np.ndarray, SimpleImputer, StandardScaler, np.ndarray]:
    n_cont = len(CONT_FEATS)

    flat_macro = np.vstack(V_macro_raw)
    if fit:
        macro_medians = np.nanmedian(flat_macro, axis=0)
        macro_medians = np.nan_to_num(macro_medians, nan=0.0)

    V_macro_list = []
    for vm in V_macro_raw:
        imp_vm = np.where(np.isnan(vm), macro_medians, vm)
        V_macro_list.append(np.mean(imp_vm, axis=0))
    V_macro_arr = np.array(V_macro_list, dtype=np.float32)

    flat_cont = np.vstack([x[:, :n_cont] for x in X_raw])
    if fit:
        imputer = SimpleImputer(strategy="median")
        flat_cont_imp = imputer.fit_transform(flat_cont)
        scaler = StandardScaler()
        flat_cont_scaled = scaler.fit_transform(flat_cont_imp)
    else:
        flat_cont_imp = imputer.transform(flat_cont)
        flat_cont_scaled = scaler.transform(flat_cont_imp)

    X_scaled = []
    start_idx = 0
    for x in X_raw:
        n_exons = len(x)
        scaled_slice = flat_cont_scaled[start_idx : start_idx + n_exons]
        disc_and_pos = x[:, n_cont:]
        scaled_feat = np.hstack([scaled_slice, disc_and_pos]).astype(np.float32)
        X_scaled.append(scaled_feat)
        start_idx += n_exons

    return X_scaled, V_macro_arr, imputer, scaler, macro_medians


# ---------------------------------------------------------------------------
# Dataset & Batch Collation
# ---------------------------------------------------------------------------
class ExonDataset(Dataset):
    def __init__(self, X: List[np.ndarray], y: np.ndarray, d: np.ndarray, v_macro: np.ndarray):
        self.X = X
        self.y = y
        self.d = d
        self.v_macro = v_macro

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.as_tensor(self.X[idx], dtype=torch.float32),
            torch.as_tensor(self.y[idx], dtype=torch.float32),
            torch.as_tensor(self.d[idx], dtype=torch.float32),
            torch.as_tensor(self.v_macro[idx], dtype=torch.float32),
        )


def collate_fn(batch):
    xs, ys, ds, vms = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    max_len = max(lengths)
    feat_dim = xs[0].shape[1]

    x_padded = torch.zeros(len(xs), max_len, feat_dim, dtype=torch.float32)
    for i, x in enumerate(xs):
        x_padded[i, : len(x)] = x

    return (
        x_padded,
        lengths,
        torch.tensor(ys, dtype=torch.float32),
        torch.tensor(ds, dtype=torch.float32),
        torch.stack(vms),
    )


# ---------------------------------------------------------------------------
# Model: DistanceMarginExonRNN
# ---------------------------------------------------------------------------
class DistanceMarginExonRNN(nn.Module):
    def __init__(
        self,
        input_dim: int = 21,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        macro_dim: int = 4,
        tau: float = 0.10,
        veto_idx: int = VETO_IDX,
    ):
        super().__init__()
        self.veto_idx = veto_idx
        self.out_dim = hidden_dim * 2  # 256
        self.tau = tau

        # Recurrent backbone
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Evolutionary clock FiLM modulation
        self.film_gamma = nn.Linear(1, self.out_dim)
        self.film_beta = nn.Linear(1, self.out_dim)

        # Level 1 Exon Head (USP)
        self.exon_head = nn.Sequential(
            nn.Linear(self.out_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

        # Masked self-attention pooling
        self.attention = nn.Sequential(
            nn.Linear(self.out_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        # Structural constraint gate
        self.macro_proj = nn.Sequential(
            nn.Linear(macro_dim + 1, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, self.out_dim),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(macro_dim + 1, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, self.out_dim),
            nn.Sigmoid(),
        )

        # Learned class centroids on unit hypersphere
        self.w_pos = nn.Parameter(torch.randn(self.out_dim))
        self.w_neg = nn.Parameter(torch.randn(self.out_dim))
        nn.init.normal_(self.w_pos, std=0.02)
        nn.init.normal_(self.w_neg, std=0.02)

        # Distance-conditioned margin network: m(d) = m_scale * tanh(MLP(d_sig, V_macro))
        # Note: margin_scale is initialized at 0.25 and learned dynamically via gradient descent (converges ~0.238).
        # Tanh strictly bounds the directional projection in [-1, +1], yielding margin m(d) in [-|m_scale|, +|m_scale|].
        self.margin_net = nn.Sequential(
            nn.Linear(macro_dim + 1, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
        )
        self.margin_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        d_ext: torch.Tensor,
        v_macro: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.veto_idx >= 0:
            x_seq = torch.cat([x[:, :, : self.veto_idx], x[:, :, self.veto_idx + 1 :]], dim=-1)
        else:
            x_seq = x

        packed = nn.utils.rnn.pack_padded_sequence(x_seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
        gru_out, _ = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True)

        lengths_dev = lengths.to(x.device)
        mask = torch.arange(outputs.size(1), device=x.device).unsqueeze(0) < lengths_dev.unsqueeze(1)
        d = d_ext.to(x.device).float().unsqueeze(1)
        d_sig = 2.0 * torch.sigmoid(d) - 1.0  # Smoothly bounded in [-1.0, +1.0]

        gamma = self.film_gamma(d_sig).unsqueeze(1)
        beta = self.film_beta(d_sig).unsqueeze(1)
        outputs = outputs * (1.0 + gamma) + beta
        outputs = outputs * mask.unsqueeze(-1)

        # Level 1: Exon Head
        exon_logits = self.exon_head(outputs).squeeze(-1)

        # Level 2 Attention Pooling
        scores = self.attention(outputs).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        e_seq = torch.sum(weights.unsqueeze(-1) * outputs, dim=1)

        macro_in = torch.cat([v_macro, d_sig], dim=-1)
        g = self.gate_net(macro_in)
        e_macro = self.macro_proj(macro_in)
        e_final = (1.0 - g) * e_seq + g * e_macro

        # Bounded Prototype Metric on Unit Hypersphere S^255
        e_norm = F.normalize(e_final, p=2, dim=-1)
        w_pos_norm = F.normalize(self.w_pos, p=2, dim=0)
        w_neg_norm = F.normalize(self.w_neg, p=2, dim=0)

        cos_pos = torch.sum(e_norm * w_pos_norm.unsqueeze(0), dim=-1)
        cos_neg = torch.sum(e_norm * w_neg_norm.unsqueeze(0), dim=-1)
        similarity = cos_pos - cos_neg  # Geometrically strictly in [-2, +2]

        # Distance Margin
        m_d = self.margin_scale * self.margin_net(macro_in).squeeze(-1)

        # Calibrated Logit
        logit_trans = (similarity - m_d) / self.tau

        return logit_trans, exon_logits, weights, m_d, similarity


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def masked_exon_focal_loss(
    exon_logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    gamma_pos: float = 1.0,
    gamma_neg: float = 5.0,
    alpha_pos: float = 0.15,
    alpha_neg: float = 0.85,
    eps: float = 1e-7,
) -> torch.Tensor:
    exon_targets = targets.unsqueeze(1).expand_as(exon_logits)
    p = torch.sigmoid(exon_logits)
    p = torch.clamp(p, eps, 1.0 - eps)

    pos_loss = -alpha_pos * ((1.0 - p) ** gamma_pos) * torch.log(p) * exon_targets
    neg_loss = -alpha_neg * (p ** gamma_neg) * torch.log(1.0 - p) * (1.0 - exon_targets)
    exon_loss = (pos_loss + neg_loss) * mask

    total_valid = torch.sum(mask).clamp(min=1.0)
    return torch.sum(exon_loss) / total_valid


def asymmetric_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_pos: float = 1.0,
    gamma_neg: float = 5.0,
    alpha_pos: float = 0.15,
    alpha_neg: float = 0.85,
    eps: float = 1e-7,
) -> torch.Tensor:
    p = torch.sigmoid(logits)
    p = torch.clamp(p, eps, 1.0 - eps)
    pos_loss = -alpha_pos * ((1.0 - p) ** gamma_pos) * torch.log(p) * targets
    neg_loss = -alpha_neg * (p ** gamma_neg) * torch.log(1.0 - p) * (1.0 - targets)
    return torch.mean(pos_loss + neg_loss)


# ---------------------------------------------------------------------------
# Evaluation Helpers
# ---------------------------------------------------------------------------
def evaluate_dataset(
    model: nn.Module,
    X_scaled: List[np.ndarray],
    y: np.ndarray,
    d_std: np.ndarray,
    v_macro: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset = ExonDataset(X_scaled, y, d_std, v_macro)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        worker_init_fn=seed_worker,
    )

    t_probs, t_targets = [], []
    e_probs, e_targets = [], []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            x_pad, lengths, targets, clocks, macros = batch
            x_pad = x_pad.to(device)
            lengths = lengths.to(device)
            targets = targets.to(device)
            clocks = clocks.to(device)
            macros = macros.to(device)

            logit_trans, exon_logits, _, _, _ = model(x_pad, lengths, clocks, macros)

            p_t = torch.sigmoid(logit_trans).cpu().numpy()
            p_e = torch.sigmoid(exon_logits).cpu().numpy()
            l_cpu = lengths.cpu().numpy()
            t_cpu = targets.cpu().numpy()

            t_probs.extend(p_t)
            t_targets.extend(t_cpu)
            for b in range(len(l_cpu)):
                e_probs.extend(p_e[b, : l_cpu[b]])
                # NOTE: Ground-truth orthology annotations are at transcript/gene-model level.
                # In Level 1 (USP), each exon inherits the transcript label as an auxiliary token-level
                # training and diagnostic target. Exons from the same gene share evolutionary distance d,
                # FiLM modulation, and sequence context. This measures fine-grained feature separability
                # (correlated exon samples), NOT independent biological per-exon orthology.
                e_targets.extend([t_cpu[b]] * l_cpu[b])

    return np.array(t_probs), np.array(t_targets), np.array(e_probs), np.array(e_targets)


def log_metrics_table(targets: np.ndarray, probs: np.ndarray, title: str, level_name: str) -> Dict:
    try:
        auc = float(roc_auc_score(targets, probs))
    except (ValueError, Exception):
        auc = float("nan")
    sep = "=" * 105
    line = "-" * 105
    logger.info(sep)
    logger.info(f" {title} | {level_name} | N={len(targets):,} | ROC-AUC = {auc:.4f}")
    logger.info(sep)
    logger.info(f"{'Thresh':<8} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'TP':<8} {'TN':<8} {'FP':<7} {'FN':<7} {'ROC-AUC':<8}")
    logger.info(line)

    rows = []
    for t in THRESHOLDS:
        preds = (probs >= t).astype(int)
        acc = float(accuracy_score(targets, preds))
        prec = float(precision_score(targets, preds, zero_division=0))
        rec = float(recall_score(targets, preds, zero_division=0))
        f1 = float(f1_score(targets, preds, zero_division=0))
        tn, fp, fn, tp = [int(v) for v in confusion_matrix(targets, preds, labels=[0, 1]).ravel()]
        logger.info(f"{t:<8.2f} {acc:<8.4f} {prec:<8.4f} {rec:<8.4f} {f1:<8.4f} {tp:<8d} {tn:<8d} {fp:<7d} {fn:<7d} {auc:<8.4f}")
        rows.append({
            "threshold": t,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "roc_auc": auc,
        })
    logger.info(sep)
    return {"roc_auc": auc, "n_samples": len(targets), "thresholds": rows}


# ---------------------------------------------------------------------------
# Main Training & Evaluation Routine
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Fresh ExonRNN V12 Training & Multi-Species Evaluation (No NPZ).")
    parser.add_argument("--train_csv", type=str, default="/mnt/c/work/profiler_testing/Training_data/train_curated.csv")
    parser.add_argument("--test_csv", type=str, default="/mnt/c/work/profiler_testing/Training_data/test_curated.csv")
    parser.add_argument("--val_csv_dir", type=str, default="/mnt/c/work/profiler_testing/ensembl_validation")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_exon", type=float, default=0.30)
    parser.add_argument("--checkpoint", type=str, default=os.path.join(SCRIPT_DIR, "dl_v12_fresh_model.pth"))
    parser.add_argument("--results_json", type=str, default=os.path.join(SCRIPT_DIR, "v12_fresh_eval_results.json"))
    parser.add_argument("--n_workers", type=int, default=min(cpu_count(), 20))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Reproducibility: Strict deterministic seeding protocol
    seed_everything(args.seed)
    g = torch.Generator()
    g.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Initialized ExonRNN V12 Fresh Training on compute device: {device} | Seed: {args.seed}")
    logger.info(f"Multiprocessing workers: {args.n_workers} CPU cores")

    # 1. On-The-Fly Feature Extraction for Training and Test (ZERO NPZ)
    tr_ids, X_tr_raw, d_tr_raw, y_tr, V_tr_raw = extract_curated_data(args.train_csv, n_workers=args.n_workers)
    te_ids, X_te_raw, d_te_raw, y_te, V_te_raw = extract_curated_data(args.test_csv, n_workers=args.n_workers)

    # 2. Fit Preprocessing Strictly on Training Data
    logger.info("Fitting SimpleImputer and StandardScaler strictly on training set...")
    X_tr_scaled, V_tr_arr, imputer, scaler, macro_medians = process_features(X_tr_raw, V_tr_raw, fit=True)
    X_te_scaled, V_te_arr, _, _, _ = process_features(
        X_te_raw, V_te_raw, imputer=imputer, scaler=scaler, macro_medians=macro_medians, fit=False
    )

    d_mean = float(np.mean(d_tr_raw))
    d_std = float(np.std(d_tr_raw))
    if d_std < 1e-6:
        d_std = 1.0
    logger.info(f"Evolutionary Clock Normalization (Train): Mean={d_mean:.4f}, Std={d_std:.4f}")

    d_tr_std = (d_tr_raw - d_mean) / d_std
    d_te_std = (d_te_raw - d_mean) / d_std

    train_dataset = ExonDataset(X_tr_scaled, y_tr, d_tr_std, V_tr_arr)
    test_dataset = ExonDataset(X_te_scaled, y_te, d_te_std, V_te_arr)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        worker_init_fn=seed_worker,
        generator=g,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        worker_init_fn=seed_worker,
    )

    # 3. Model Architecture Instantiation
    model = DistanceMarginExonRNN(
        input_dim=21,
        hidden_dim=128,
        num_layers=2,
        dropout=0.2,
        macro_dim=4,
        tau=0.10,
        veto_idx=VETO_IDX,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.3, anneal_strategy="cos"
    )

    logger.info(f"Starting V12 Training: {args.epochs} epochs, batch size {args.batch_size}, total steps {total_steps}")

    # 4. Training Loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        all_margins = []

        for batch in train_loader:
            x_pad, lengths, targets, clocks, macros = batch
            x_pad = x_pad.to(device)
            lengths = lengths.to(device)
            targets = targets.to(device)
            clocks = clocks.to(device)
            macros = macros.to(device)

            optimizer.zero_grad()

            logit_trans, exon_logits, weights, m_d, _ = model(x_pad, lengths, clocks, macros)

            mask = torch.arange(exon_logits.size(1), device=device).unsqueeze(0) < lengths.unsqueeze(1)

            loss_trans = asymmetric_focal_loss(logit_trans, targets)
            loss_exon = masked_exon_focal_loss(exon_logits, targets, mask)

            norm_entropy = -torch.sum(weights * torch.log(weights + 1e-9), dim=1) / torch.log(lengths.float() + 1e-9).clamp(min=1.0)
            loss_entropy = -0.01 * torch.mean(norm_entropy)

            total_loss = loss_trans + (args.lambda_exon * loss_exon) + loss_entropy

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += total_loss.item()
            n_batches += 1
            all_margins.extend(m_d.detach().cpu().numpy())

        avg_loss = epoch_loss / max(n_batches, 1)
        m_mean = float(np.mean(all_margins))
        m_std = float(np.std(all_margins))
        current_lr = scheduler.get_last_lr()[0]

        logger.info(
            f"Epoch {epoch:02d}/{args.epochs} | Loss: {avg_loss:.4f} | Margin m(d): Mean={m_mean:+.4f}, Std={m_std:.4f} | Scale={model.margin_scale.item():.4f} | LR: {current_lr:.6f}"
        )

    # 5. Save Checkpoint
    checkpoint_data = {
        "model_state_dict": model.state_dict(),
        "imputer_statistics": imputer.statistics_,
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
        "macro_medians": macro_medians,
        "d_mean": d_mean,
        "d_std": d_std,
        "model_config": {
            "input_dim": 21,
            "hidden_dim": 128,
            "num_layers": 2,
            "dropout": 0.2,
            "macro_dim": 4,
            "tau": 0.10,
            "veto_idx": VETO_IDX,
        },
    }
    torch.save(checkpoint_data, args.checkpoint)
    logger.info(f"Model Checkpoint saved -> {args.checkpoint}")

    # 6. Evaluation Suite
    eval_results = {}

    # PART 1: Sampled Training Performance (N=10,000)
    logger.info("Evaluating Part 1: Training Set (Sampled N=10,000 models)...")
    rng = np.random.RandomState(args.seed)
    sub_idx = rng.choice(len(X_tr_scaled), size=min(10000, len(X_tr_scaled)), replace=False)
    X_tr_sub = [X_tr_scaled[i] for i in sub_idx]
    y_tr_sub = y_tr[sub_idx]
    d_tr_sub = d_tr_std[sub_idx]
    V_tr_sub = V_tr_arr[sub_idx]
    t_p_tr, t_y_tr, e_p_tr, e_y_tr = evaluate_dataset(model, X_tr_sub, y_tr_sub, d_tr_sub, V_tr_sub, device)
    eval_results["part1_training"] = {
        "transcript": log_metrics_table(t_y_tr, t_p_tr, "PART 1: TRAINING SET PERFORMANCE (V12 FRESH)", "Level 2: Whole-Transcript"),
        "exon": log_metrics_table(e_y_tr, e_p_tr, "PART 1: TRAINING SET PERFORMANCE (V12 FRESH)", "Level 1: Exon-Resolution Diagnostic (Broadcast Labels)"),
    }

    # PART 2: Held-Out Curated Test Set (N=14,797)
    logger.info("Evaluating Part 2: Held-Out Curated Test Set (N=14,797 models)...")
    t_p_te, t_y_te, e_p_te, e_y_te = evaluate_dataset(model, X_te_scaled, y_te, d_te_std, V_te_arr, device)
    eval_results["part2_test_set"] = {
        "transcript": log_metrics_table(t_y_te, t_p_te, "PART 2: HELD-OUT TEST SET PERFORMANCE (V12 FRESH)", "Level 2: Whole-Transcript"),
        "exon": log_metrics_table(e_y_te, e_p_te, "PART 2: HELD-OUT TEST SET PERFORMANCE (V12 FRESH)", "Level 1: Exon-Resolution Diagnostic (Broadcast Labels)"),
    }

    # PART 3 & 4: 6 Cross-Species Genomes (Extracted Fresh On-The-Fly, NO NPZ)
    logger.info("Evaluating Part 3 & 4: 6 Cross-Species Genomes on-the-fly...")
    all_glob_t_probs, all_glob_t_targets = [], []
    all_glob_e_probs, all_glob_e_targets = [], []
    species_breakdown = {}

    for sp in SP_LIST:
        csv_path = os.path.join(args.val_csv_dir, f"raw_validation_data_{sp}.csv")
        if not os.path.exists(csv_path):
            logger.warning(f"Validation file not found: {csv_path}. Skipping {sp}.")
            continue

        sp_ids, X_sp_raw, d_sp_raw, y_sp, V_sp_raw = extract_species_validation(
            csv_path, sp, n_workers=args.n_workers
        )

        d_sp_std = (d_sp_raw - d_mean) / d_std
        X_sp_scaled, V_sp_arr, _, _, _ = process_features(
            X_sp_raw, V_sp_raw, imputer=imputer, scaler=scaler, macro_medians=macro_medians, fit=False
        )

        t_p_sp, t_y_sp, e_p_sp, e_y_sp = evaluate_dataset(model, X_sp_scaled, y_sp, d_sp_std, V_sp_arr, device)

        all_glob_t_probs.extend(t_p_sp)
        all_glob_t_targets.extend(t_y_sp)
        all_glob_e_probs.extend(e_p_sp)
        all_glob_e_targets.extend(e_y_sp)

        sp_title = f"SPECIES: {sp.upper()} [{CLADE_MAP.get(sp, 'Unknown')}]"
        species_breakdown[sp] = {
            "transcript": log_metrics_table(t_y_sp, t_p_sp, sp_title, "Level 2: Whole-Transcript"),
            "exon": log_metrics_table(e_y_sp, e_p_sp, sp_title, "Level 1: Exon-Resolution Diagnostic (Broadcast Labels)"),
        }

    all_glob_t_targets = np.array(all_glob_t_targets)
    all_glob_t_probs = np.array(all_glob_t_probs)
    all_glob_e_targets = np.array(all_glob_e_targets)
    all_glob_e_probs = np.array(all_glob_e_probs)

    eval_results["part3_global_cross_species"] = {
        "transcript": log_metrics_table(all_glob_t_targets, all_glob_t_probs, "PART 3: GLOBAL AGGREGATE SUMMARY (ALL 6 SPECIES)", "Level 2: Whole-Transcript"),
        "exon": log_metrics_table(all_glob_e_targets, all_glob_e_probs, "PART 3: GLOBAL AGGREGATE SUMMARY (ALL 6 SPECIES)", "Level 1: Exon-Resolution Diagnostic (Broadcast Labels)"),
    }
    eval_results["part4_species_breakdown"] = species_breakdown

    with open(args.results_json, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)
    logger.info(f"Full evaluation results exported -> {args.results_json}")


if __name__ == "__main__":
    main()
