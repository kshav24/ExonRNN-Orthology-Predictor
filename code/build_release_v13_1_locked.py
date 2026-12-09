#!/usr/bin/env python3
# requires: torch>=2.9, pandas>=2.0, numpy>=1.26, scikit-learn>=1.5, biopython>=1.81
"""
build_release_v13_1_locked.py — Atomic V13.1 Re-Extraction, GPU Retraining & Immutable Freeze.

Builds RELEASE_V13_1_LOCKED/ from scratch without touching RELEASE_V13_LOCKED/:
  1. Populates real HGNC gene_symbol in enst_to_meta.tsv & human_mane_proteins.fa + rebuilds .dmnd.
  2. Extracts brand-new synchronized feature caches in feature_cache_v13_1/ using final v13_features.py.
  3. Builds prevalence-safe species_clock_table.json strictly from Train split + neutral 120-mammal tree.
  4. Retrains V13-B_Balanced and V13-A_Unified on GPU (cuda:0) strictly on v13_zero_leakage_manifest.json.
  5. Exports all 7 raw_predictions/*.tsv, RELEASE_MANIFEST.json (incl. AUC, t=0.50/0.80/0.90,
     stratified mm10 FULL vs STRICTLY_DISJOINT_FROM_TV), and RELEASE_SHA256SUMS.txt.
"""

import argparse
import hashlib
import json
import logging
import pickle
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from Bio import Phylo, SeqIO
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

THIS_DIR = Path(__file__).resolve().parent
EVAL_DIR = THIS_DIR.parent
PIPE_ROOT = EVAL_DIR.parent

for sub in (
    "02_v12_quickwins_and_baselines",
    "03_v13_model",
    "04_geneloss_orthology_gate",
    "05_forensic_eval",
    "05_forensic_eval/phase5_1_polish",
    "05_forensic_eval/phase5_2_bugfix",
):
    p = str(PIPE_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import exon_confidence_profiler_v12_fixed as v12_fix
import orthology_gate as og
import v13_features as vf
from run_phase5_1_followup_audit import compute_strict_metrics, load_exon_lengths
from run_phase5_1_polish import build_balanced_val_indices, extract_single_gene_fasta_records, predict_probs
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
logger = logging.getLogger("build_v13_1")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_hgnc_assets(assets_dir: Path, data_root: Path, diamond_bin: str, n_workers: int) -> Dict[str, Path]:
    """Populate real HGNC gene_symbol in enst_to_meta.tsv & human_mane_proteins.fa and rebuild .dmnd."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    src_meta = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "enst_to_meta.tsv"
    src_fa = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane_proteins.fa"
    src_self = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_self_paralogs.tsv"
    src_ensg = data_root / "training_data_pipeline" / "ensg_to_enst.tsv"
    src_tree = data_root / "skin_analyis" / "tree_hg38_assembly_120mammal.nh"

    mane_sum = data_root / "skin_analyis" / "MANE.GRCh38.v1.5.summary.txt"
    o2o_csv = data_root / "training_data_pipeline" / "one_to_one_orthologs.csv"

    enst_sym: Dict[str, str] = {}
    ensg_sym: Dict[str, str] = {}
    if mane_sum.exists():
        df_ms = pd.read_csv(mane_sum, sep="\t", keep_default_na=False)
        for r in df_ms.itertuples(index=False):
            t = str(r.Ensembl_nuc).split(".")[0]
            g = str(r.Ensembl_Gene).split(".")[0]
            sym = str(r.symbol).strip()
            if sym and sym != "NA":
                if t:
                    enst_sym[t] = sym
                if g:
                    ensg_sym[g] = sym
    if o2o_csv.exists():
        df_o = pd.read_csv(o2o_csv, usecols=["human_gene_id", "human_gene_name"], keep_default_na=False)
        for r in df_o.itertuples(index=False):
            g = str(r.human_gene_id).split(".")[0]
            sym = str(r.human_gene_name).strip()
            if g and sym and sym != "NA" and g not in ensg_sym:
                ensg_sym[g] = sym

    df_meta = pd.read_csv(src_meta, sep="\t", keep_default_na=False)
    new_syms = []
    for r in df_meta.itertuples(index=False):
        t = str(r.enst_id).split(".")[0]
        g = str(r.ensg_id).split(".")[0]
        sym = enst_sym.get(t) or ensg_sym.get(g) or str(r.gene_symbol)
        new_syms.append(sym if sym else "NA")
    df_meta["gene_symbol"] = new_syms
    n_non_na = int((df_meta["gene_symbol"] != "NA").sum())
    logger.info("Populated HGNC symbols in enst_to_meta.tsv: %d / %d (%.2f%%)",
                n_non_na, len(df_meta), 100.0 * n_non_na / max(len(df_meta), 1))
    if n_non_na / max(len(df_meta), 1) < 0.99:
        raise RuntimeError(f"Expected >=99% non-NA symbols in enst_to_meta.tsv, got {n_non_na}/{len(df_meta)}")

    out_meta = assets_dir / "enst_to_meta.tsv"
    df_meta.to_csv(out_meta, sep="\t", index=False)

    # Update human_mane_proteins.fa headers (>ENST ENSG SYMBOL)
    out_fa = assets_dir / "human_mane_proteins.fa"
    with src_fa.open("r", encoding="utf-8") as fin, out_fa.open("w", encoding="utf-8") as fout:
        for line in fin:
            if line.startswith(">"):
                parts = line[1:].strip().split()
                tid = parts[0].split(".")[0]
                ensg = parts[1].split(".")[0] if len(parts) > 1 else ""
                sym = enst_sym.get(tid) or ensg_sym.get(ensg) or (parts[2] if len(parts) > 2 else "NA")
                fout.write(f">{parts[0]} {ensg} {sym}\n")
            else:
                fout.write(line)

    out_dmnd = assets_dir / "human_mane_proteins.dmnd"
    subprocess.run(
        [diamond_bin, "makedb", "--in", str(out_fa), "-d", str(out_dmnd), "--threads", str(n_workers)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out_self = assets_dir / "human_self_paralogs.tsv"
    out_ensg = assets_dir / "ensg_to_enst.tsv"
    out_tree = assets_dir / "tree_hg38_assembly_120mammal.nh"
    shutil.copy2(src_self, out_self)
    shutil.copy2(src_ensg, out_ensg)
    shutil.copy2(src_tree, out_tree)

    return {
        "meta": out_meta,
        "fa": out_fa,
        "dmnd": out_dmnd,
        "self_tsv": out_self,
        "ensg_tsv": out_ensg,
        "tree_nh": out_tree,
    }


def extract_all_fresh_caches(
    cache_dir: Path,
    data_root: Path,
    assets: Dict[str, Path],
    diamond_bin: str,
    n_workers: int,
) -> Tuple[Path, Path, Path]:
    """Extract brand-new synchronized feature caches from raw CSVs using updated v13_features.py."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    curated_cache = cache_dir / "v13_1_curated_pooled.pkl"
    val_cache = cache_dir / "v13_1_ensembl_val.pkl"
    mm10_cache = cache_dir / "v13_1_mm10.pkl"

    db_map, full_map, _ = vf.load_enst_to_ensg_map(
        assets["fa"], extra_tsvs=[assets["ensg_tsv"], data_root / "training_data_pipeline" / "updatedensGene.gp"]
    )
    self_table = vf.load_self_paralog_table(assets["self_tsv"], db_enst_to_ensg=db_map)

    if not curated_cache.exists():
        dfs = []
        for p in (
            data_root / "Training_data" / "train_curated.csv",
            data_root / "Training_data" / "test_curated.csv",
            data_root / "non_placental_training_data" / "train_non_placental_v3.csv",
            data_root / "non_placental_training_data" / "test_non_placental_v3.csv",
        ):
            logger.info("Loading %s...", p)
            dfs.append(pd.read_csv(p))
        df_all = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["gene_model_id", "exon_number"]).reset_index(drop=True)
        cur_recs = vf.extract_v13_base_features(df_all, data_root, n_workers=n_workers)
        vf.compute_diamond_competitive_features(
            cur_recs, assets["dmnd"], self_table, diamond_bin,
            n_threads=n_workers, mane_fasta=assets["fa"], enst_to_ensg=full_map, db_enst_to_ensg=db_map,
        )
        with curated_cache.open("wb") as fh:
            pickle.dump(cur_recs, fh)
        logger.info("Saved %d curated models -> %s", len(cur_recs), curated_cache)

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
            df["gene_model_id"] = (
                df["transcript_id"].astype(str) + "_" + df["species"].astype(str) + "_" + lbl_tag + "_" + df["instance_idx"].astype(str)
            )
            recs = vf.extract_v13_base_features(df, data_root, n_workers=n_workers)
            vf.compute_diamond_competitive_features(
                recs, assets["dmnd"], self_table, diamond_bin,
                n_threads=n_workers, mane_fasta=assets["fa"], enst_to_ensg=full_map, db_enst_to_ensg=db_map,
            )
            val_dict[sp] = recs
        with val_cache.open("wb") as fh:
            pickle.dump(val_dict, fh)
        logger.info("Saved Ensembl 6-species cache -> %s", val_cache)

    if not mm10_cache.exists():
        mm10_csv = data_root / "mm10_eval_data" / "mm10_orthology_eval_raw.csv"
        df_mm10 = pd.read_csv(mm10_csv)
        if "gene_model_id" not in df_mm10.columns:
            df_mm10["gene_model_id"] = df_mm10["transcript_id"].astype(str)
        if "species" not in df_mm10.columns:
            df_mm10["species"] = "mm10"
        df_mm10["label"] = 1
        ref_gene_map = dict(
            zip(
                df_mm10.drop_duplicates("gene_model_id")["gene_model_id"],
                df_mm10.drop_duplicates("gene_model_id")["ref_gene_id"],
            )
        )
        mm10_recs = vf.extract_v13_base_features(df_mm10, data_root, n_workers=n_workers)
        for r in mm10_recs:
            rg = str(ref_gene_map.get(r["gene_model_id"], "")).split(".")[0]
            if rg.startswith("ENSG"):
                r["gene_id"] = rg
                r["ref_gene_id"] = rg
        vf.compute_diamond_competitive_features(
            mm10_recs, assets["dmnd"], self_table, diamond_bin,
            n_threads=n_workers, mane_fasta=assets["fa"], enst_to_ensg=full_map, db_enst_to_ensg=db_map,
        )
        with mm10_cache.open("wb") as fh:
            pickle.dump(mm10_recs, fh)
        logger.info("Saved mm10 cache (%d models) -> %s", len(mm10_recs), mm10_cache)

    return curated_cache, val_cache, mm10_cache


def validate_cache_contract(recs: List[Dict[str, Any]], label: str) -> None:
    req = ("target_bitscore", "best_paralog_bitscore", "exon_nt_identity", "exon_aa_identity", "target_in_mane_db")
    for r in recs:
        for k in req:
            if k not in r:
                raise RuntimeError(f"Cache {label} missing key {k!r} on {r['gene_model_id']}")
        x = r["X_exon_v13a"]
        if len(x) == 0:
            raise RuntimeError(f"Cache {label} has 0-exon record {r['gene_model_id']}")
        if float(x[0, 25]) > 0.5 or float(x[-1, 25]) > 0.5:
            raise RuntimeError(f"Cache {label} retained terminal '---' exon on {r['gene_model_id']}")
    logger.info("Validated V13.1 cache contract for %s (%d records, 0 terminal '---').", label, len(recs))


def build_neutral_species_clock_table(
    tr_records: List[Dict[str, Any]],
    tree_nh: Path,
    out_json: Path,
) -> Dict[str, Dict[str, float]]:
    """Build prevalence-safe neutral clock table strictly from Train split + 120-mammal tree."""
    tree = Phylo.read(str(tree_nh), "newick")
    tips = {t.name: t for t in tree.get_terminals()}
    if "hg38" not in tips:
        raise RuntimeError(f"Neutral tree {tree_nh} missing hg38 tip")

    by_sp_k2p: Dict[str, List[float]] = defaultdict(list)
    by_sp_aa: Dict[str, List[float]] = defaultdict(list)
    for r in tr_records:
        by_sp_k2p[r["species"]].append(float(r["d_k2p"]))
        by_sp_aa[r["species"]].append(float(r["d_aa"]))

    species_table: Dict[str, Dict[str, Any]] = {}
    k2p_ratios = []
    aa_ratios = []
    for sp in sorted(by_sp_k2p.keys()):
        dg = max(float(np.percentile(by_sp_k2p[sp], 25)), 0.02)
        daag = max(float(np.percentile(by_sp_aa[sp], 25)), 0.02)
        species_table[sp] = {
            "d_genome": round(dg, 5),
            "d_aa_genome": round(daag, 5),
            "source": "train_split_p25",
        }
        if sp in tips:
            td = float(tree.distance(tips["hg38"], tips[sp]))
            if td > 0:
                k2p_ratios.append(dg / td)
                aa_ratios.append(daag / td)

    slope_k2p = float(np.median(k2p_ratios))
    slope_aa = float(np.median(aa_ratios))

    for sp, node in sorted(tips.items()):
        if sp == "hg38" or sp in species_table:
            continue
        td = float(tree.distance(tips["hg38"], node))
        species_table[sp] = {
            "d_genome": round(max(slope_k2p * td, 0.02), 5),
            "d_aa_genome": round(max(slope_aa * td, 0.02), 5),
            "source": "neutral_120mammal_tree_scaled_from_train",
        }

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "zero_test_data_used": True,
        "calibration_sources": {
            "train_species_count": len(by_sp_k2p),
            "neutral_tree": tree_nh.name,
            "slope_k2p_per_branch_unit": round(slope_k2p, 6),
            "slope_aa_per_branch_unit": round(slope_aa, 6),
        },
        "species": species_table,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Built species_clock_table.json (%d assemblies, slope_k2p=%.4f, slope_aa=%.4f)",
                len(species_table), slope_k2p, slope_aa)
    return species_table


def train_model_gpu(
    name: str,
    variant: str,
    tr_records: List[Dict[str, Any]],
    va_records: List[Dict[str, Any]],
    tr_clocks: np.ndarray,
    va_clocks: np.ndarray,
    alpha_pos: float,
    alpha_neg: float,
    gamma_pos: float,
    gamma_neg: float,
    balanced_val_select: bool,
    bal_val_idx: np.ndarray,
    ckpt_path: Path,
    device: torch.device,
    epochs: int = 30,
) -> Tuple[V13ExonRNN, Dict[str, Any]]:
    seed_everything(SEED)
    X_tr, c_tr, V_tr, y_tr, prep = preprocess_v13_matrices(tr_records, variant, tr_clocks, fit=True)
    X_va, c_va, V_va, y_va, _ = preprocess_v13_matrices(va_records, variant, va_clocks, fit=False, prep=prep)

    strata = [f"{'out' if r['species'] in OUTGROUP_SPECIES else 'pl'}_{r['label']}" for r in tr_records]
    counts: Dict[str, int] = {}
    for s in strata:
        counts[s] = counts.get(s, 0) + 1
    weights = np.array([1.0 / max(counts[s], 1) for s in strata], dtype=np.float64)
    sampler = WeightedRandomSampler(weights, num_samples=len(tr_records), replacement=True)

    tr_ds = V13Dataset(X_tr, y_tr, c_tr, V_tr, jitter_clock=True)
    gen = torch.Generator()
    gen.manual_seed(SEED)
    tr_loader = DataLoader(tr_ds, batch_size=256, sampler=sampler, collate_fn=collate_v13, num_workers=0, generator=gen)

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

    best_f1 = -1.0
    best_state = None
    best_metrics: Dict[str, Any] = {}
    sel_idx = bal_val_idx if balanced_val_select else np.arange(len(y_va))

    logger.info("Training %s on %s (N_train=%d, N_val_sel=%d, alpha=%.2f/%.2f, gamma=%.1f/%.1f)...",
                name, device, len(tr_records), len(sel_idx), alpha_pos, alpha_neg, gamma_pos, gamma_neg)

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
            mask = torch.arange(ex_logits.size(1), device=device).unsqueeze(0) < lengths.to(device).unsqueeze(1)
            loss = (
                asymmetric_focal_loss(logit_trans, targets_d, gamma_pos=gamma_pos, gamma_neg=gamma_neg, alpha_pos=alpha_pos, alpha_neg=alpha_neg)
                + 0.30 * masked_exon_focal_loss(ex_logits, targets_d, mask, gamma_pos=gamma_pos, gamma_neg=gamma_neg, alpha_pos=alpha_pos, alpha_neg=alpha_neg)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += float(loss.item())

        p_va = predict_probs(model, X_va, c_va, V_va, y_va, device)
        y_sel, p_sel = y_va[sel_idx], p_va[sel_idx]
        f1_cur = float(f1_score(y_sel, (p_sel >= 0.50).astype(int), zero_division=0))
        if f1_cur > best_f1:
            best_f1 = f1_cur
            best_metrics = compute_strict_metrics(y_sel, p_sel, 0.50)
            best_metrics["auc"] = round(float(roc_auc_score(y_sel, p_sel)), 5)
            best_metrics["best_epoch"] = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == epochs:
            logger.info("[%s] Ep %02d/%02d | loss=%.4f | val_F1=%.4f (best=%.4f @ ep%d)",
                        name, epoch, epochs, tot_loss / max(len(tr_loader), 1), f1_cur, best_f1, best_metrics["best_epoch"])

    ckpt_payload = {
        "model_state_dict": best_state,
        "prep": prep,
        "input_dim": input_dim,
        "macro_dim": macro_dim,
        "variant": variant,
        "best_val_metrics": best_metrics,
        "seed": SEED,
    }
    torch.save(ckpt_payload, str(ckpt_path))
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    return model, ckpt_payload


def benchmark_metrics_with_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    auc_val = round(float(roc_auc_score(y_true, y_prob)), 6) if len(np.unique(y_true)) > 1 else float("nan")
    out: Dict[str, Any] = {"auc": auc_val}
    for t in (0.50, 0.80, 0.90):
        m = compute_strict_metrics(y_true, y_prob, t)
        m["auc"] = auc_val
        out[f"t_{t:.2f}"] = m
    return out


def build_skin_replay_records_aligned(
    bundle_dir: Path,
    data_root: Path,
    n_workers: int,
    raw_fasta_dir: Path = Path("/home/macatamo/keshav/virag_pipeline/output_curated_modules/fasta"),
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, Tuple[str, Dict[str, str]]]]:
    """Build skin replay records & preserve ALIGNED CDS (with gaps) for Layer 4 4-fold dS."""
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
        # Preserve alignment gaps so homologous codons stay aligned in _pairwise_4fold_ds
        case_msa_trees[cid] = (tree_str, fit_seqs)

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

    df_skin = pd.DataFrame(rows)
    records = vf.extract_v13_base_features(df_skin, data_root, n_workers=n_workers)
    return records, scores_df, case_msa_trees


def write_sha256sums(rel_dir: Path) -> None:
    sums_p = rel_dir / "RELEASE_SHA256SUMS.txt"
    files = sorted(p for p in rel_dir.rglob("*") if p.is_file() and p.name != "RELEASE_SHA256SUMS.txt")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(rel_dir).as_posix()}" for p in files]
    sums_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(["sha256sum", "-c", "RELEASE_SHA256SUMS.txt"], cwd=str(rel_dir), check=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", handlers=[logging.StreamHandler(sys.stdout)])
    parser = argparse.ArgumentParser(description="Build atomic synchronized RELEASE_V13_1_LOCKED.")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--diamond_bin", default="/home/macatamo/keshav/v13_orthology_pipeline/.venv/bin/diamond")
    parser.add_argument("--n_workers", type=int, default=72)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Building RELEASE_V13_1_LOCKED on device=%s, n_workers=%d", device, args.n_workers)
    data_root = v12_fix.detect_data_root(args.data_root)

    assets_dir = THIS_DIR / "assets"
    assets = build_hgnc_assets(assets_dir, data_root, args.diamond_bin, args.n_workers)

    cache_dir = PIPE_ROOT / "feature_cache_v13_1"
    curated_cache, val_cache, mm10_cache = extract_all_fresh_caches(
        cache_dir, data_root, assets, args.diamond_bin, args.n_workers
    )

    with curated_cache.open("rb") as fh:
        curated_recs: List[Dict[str, Any]] = pickle.load(fh)
    with val_cache.open("rb") as fh:
        val_by_sp: Dict[str, List[Dict[str, Any]]] = pickle.load(fh)
    with mm10_cache.open("rb") as fh:
        mm10_recs: List[Dict[str, Any]] = pickle.load(fh)

    validate_cache_contract(curated_recs, "curated_pooled")
    for sp, rlist in val_by_sp.items():
        validate_cache_contract(rlist, f"ensembl_{sp}")
    validate_cache_contract(mm10_recs, "mm10")

    zero_m_src = PIPE_ROOT / "00_existing_data_audit" / "v13_zero_leakage_manifest.json"
    zero_m = json.loads(zero_m_src.read_text(encoding="utf-8"))
    tr_tids = set(zero_m["train_transcripts"])
    va_tids = set(zero_m["val_transcripts"])
    te_tids = set(zero_m["test_transcripts"])

    tr_recs = [r for r in curated_recs if r["transcript_id"] in tr_tids]
    va_recs = [r for r in curated_recs if r["transcript_id"] in va_tids]

    clock_json = assets_dir / "species_clock_table.json"
    clock_table = build_neutral_species_clock_table(tr_recs, assets["tree_nh"], clock_json)

    tr_clocks = vf.build_calibrated_clocks(tr_recs, clock_table=clock_table)
    va_clocks = vf.build_calibrated_clocks(va_recs, clock_table=clock_table)
    y_va = np.array([r["label"] for r in va_recs], dtype=np.int64)
    bal_val_idx = build_balanced_val_indices(y_va, SEED)

    # Retrain both models on GPU
    ckpt_b_path = assets_dir / "v13b_balanced_best.pth"
    ckpt_a_path = assets_dir / "v13a_unified_best.pth"
    m_bal, ck_bal = train_model_gpu(
        "V13-B_Balanced", "v13b", tr_recs, va_recs, tr_clocks, va_clocks,
        alpha_pos=0.20, alpha_neg=0.80, gamma_pos=1.0, gamma_neg=2.0,
        balanced_val_select=True, bal_val_idx=bal_val_idx, ckpt_path=ckpt_b_path,
        device=device, epochs=args.epochs,
    )
    m_v13a, ck_v13a = train_model_gpu(
        "V13-A_Unified", "v13a", tr_recs, va_recs, tr_clocks, va_clocks,
        alpha_pos=0.15, alpha_neg=0.85, gamma_pos=1.0, gamma_neg=5.0,
        balanced_val_select=False, bal_val_idx=bal_val_idx, ckpt_path=ckpt_a_path,
        device=device, epochs=args.epochs,
    )

    # Stage atomic RELEASE_V13_1_LOCKED directory
    rel_dir = PIPE_ROOT / "RELEASE_V13_1_LOCKED"
    if rel_dir.exists():
        shutil.rmtree(rel_dir)
    ckpt_dir = rel_dir / "checkpoints"
    code_dir = rel_dir / "code"
    split_dir = rel_dir / "splits"
    raw_dir = rel_dir / "raw_predictions"
    for d in (ckpt_dir, code_dir, split_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    for src in (
        ckpt_b_path, ckpt_a_path, assets["dmnd"], assets["fa"], assets["self_tsv"],
        assets["ensg_tsv"], assets["meta"], clock_json, assets["tree_nh"],
    ):
        shutil.copy2(src, ckpt_dir / src.name)

    for src in (
        PIPE_ROOT / "03_v13_model" / "v13_features.py",
        PIPE_ROOT / "03_v13_model" / "v13_model.py",
        PIPE_ROOT / "03_v13_model" / "train_v13.py",
        PIPE_ROOT / "02_v12_quickwins_and_baselines" / "exon_confidence_profiler_v12_fixed.py",
        PIPE_ROOT / "04_geneloss_orthology_gate" / "orthology_gate.py",
        PIPE_ROOT / "04_geneloss_orthology_gate" / "test_orthology_gate.py",
        EVAL_DIR / "run_phase5_forensic_eval.py",
        EVAL_DIR / "phase5_1_polish" / "run_phase5_1_polish.py",
        EVAL_DIR / "phase5_1_polish" / "run_phase5_1_followup_audit.py",
        EVAL_DIR / "phase5_2_bugfix" / "run_phase5_2_bugfix.py",
        THIS_DIR / "build_release_v13_1_locked.py",
    ):
        shutil.copy2(src, code_dir / src.name)
    shutil.copy2(zero_m_src, split_dir / "v13_zero_leakage_manifest.json")

    # -------------------------------------------------------------------------
    # Export Benchmarks (Suite 1, 2, 3)
    # -------------------------------------------------------------------------
    rec_by_gmid = {r["gene_model_id"]: r for r in curated_recs}

    def score_recs(recs: List[Dict[str, Any]]) -> pd.DataFrame:
        clocks = vf.build_calibrated_clocks(recs, clock_table=clock_table)
        y = np.array([r["label"] for r in recs], dtype=np.int64)
        Xb, cb, Vb, _, _ = preprocess_v13_matrices(recs, "v13b", clocks, fit=False, prep=ck_bal["prep"])
        Xa, ca, Va, _, _ = preprocess_v13_matrices(recs, "v13a", clocks, fit=False, prep=ck_v13a["prep"])
        p_b = predict_probs(m_bal, Xb, cb, Vb, y, device)
        p_a = predict_probs(m_v13a, Xa, ca, Va, y, device)
        return pd.DataFrame({
            "gene_model_id": [r["gene_model_id"] for r in recs],
            "transcript_id": [r["transcript_id"] for r in recs],
            "species": [r["species"] for r in recs],
            "label": y,
            "p_v13b_bal": np.round(p_b, 6),
            "p_v13a": np.round(p_a, 6),
            "d_k2p": [round(float(r["d_k2p"]), 4) for r in recs],
            "d_aa": [round(float(r["d_aa"]), 4) for r in recs],
            "delta_paralog_whole": [round(float(r["macro_diamond"][2]), 4) for r in recs],
        })

    bench_metrics: Dict[str, Any] = {}
    for sname, csv_p, out_name in [
        ("curated_placental_disjoint", data_root / "Training_data" / "test_curated.csv", "curated_placental_disjoint_preds.tsv"),
        ("non_placental_disjoint", data_root / "non_placental_training_data" / "test_non_placental_v3.csv", "non_placental_disjoint_preds.tsv"),
    ]:
        gmids = pd.read_csv(csv_p, usecols=["gene_model_id", "transcript_id"]).drop_duplicates("gene_model_id")
        gmids = gmids[gmids["transcript_id"].isin(te_tids)]
        sub = [rec_by_gmid[g] for g in gmids["gene_model_id"] if g in rec_by_gmid]
        df_out = score_recs(sub)
        df_out.to_csv(raw_dir / out_name, sep="\t", index=False)
        bench_metrics[sname] = benchmark_metrics_with_auc(df_out["label"].to_numpy(), df_out["p_v13b_bal"].to_numpy())

    ens_dfs = []
    for sp in ("rn6", "bisBis1", "myoLuc2", "phyCat1", "monDom5", "ornAna2"):
        df_sp = score_recs(val_by_sp[sp])
        ens_dfs.append(df_sp)
        bench_metrics[f"val_{sp}"] = benchmark_metrics_with_auc(df_sp["label"].to_numpy(), df_sp["p_v13b_bal"].to_numpy())
    df_ens = pd.concat(ens_dfs, ignore_index=True)
    df_ens.to_csv(raw_dir / "ensembl_6sp_preds.tsv", sep="\t", index=False)
    bench_metrics["val_6sp_pooled"] = benchmark_metrics_with_auc(df_ens["label"].to_numpy(), df_ens["p_v13b_bal"].to_numpy())

    # -------------------------------------------------------------------------
    # Export Mouse mm10 Catalog (Suite 4) with Train/Val Stratification
    # -------------------------------------------------------------------------
    gate_bal = og.OrthologyGate(
        str(ckpt_dir / "v13b_balanced_best.pth"),
        str(ckpt_dir / "human_mane_proteins.dmnd"),
        str(ckpt_dir / "human_self_paralogs.tsv"),
        diamond_bin=args.diamond_bin, n_threads=args.n_workers, device=str(device),
        variant="v13b", mode="strict_relax", mane_fasta=str(ckpt_dir / "human_mane_proteins.fa"),
        species_clock_table=str(ckpt_dir / "species_clock_table.json"),
    )
    gate_v13a = og.OrthologyGate(
        str(ckpt_dir / "v13a_unified_best.pth"),
        str(ckpt_dir / "human_mane_proteins.dmnd"),
        str(ckpt_dir / "human_self_paralogs.tsv"),
        diamond_bin=args.diamond_bin, n_threads=args.n_workers, device=str(device),
        variant="v13a", mode="strict_relax", mane_fasta=str(ckpt_dir / "human_mane_proteins.fa"),
        species_clock_table=str(ckpt_dir / "species_clock_table.json"),
    )

    mm10_csv = data_root / "mm10_eval_data" / "mm10_orthology_eval_raw.csv"
    df_meta_mm = pd.read_csv(mm10_csv, usecols=["transcript_id", "orthology_type"]).drop_duplicates("transcript_id")
    otype_map = dict(zip(df_meta_mm["transcript_id"], df_meta_mm["orthology_type"]))

    _, full_map, _ = vf.load_enst_to_ensg_map(ckpt_dir / "human_mane_proteins.fa", extra_tsvs=[ckpt_dir / "ensg_to_enst.tsv"])
    tv_ensg = {full_map.get(t.split(".")[0], "") for t in (tr_tids | va_tids)} - {""}

    b_sr = gate_bal.score_and_gate_records(mm10_recs, skip_diamond=True, mode="strict_relax")
    b_bal = gate_bal.score_and_gate_records(mm10_recs, skip_diamond=True, mode="balanced")
    a_sr = gate_v13a.score_and_gate_records(mm10_recs, skip_diamond=True, mode="strict_relax")
    a_bal = gate_v13a.score_and_gate_records(mm10_recs, skip_diamond=True, mode="balanced")

    df_mm = pd.DataFrame({
        "gene_model_id": [r["gene_model_id"] for r in mm10_recs],
        "transcript_id": [r["transcript_id"] for r in mm10_recs],
        "ref_gene_id": [r.get("ref_gene_id", "") for r in mm10_recs],
        "orthology_type": [otype_map[r["gene_model_id"]] for r in mm10_recs],
        "in_train_val_ensg": [str(r.get("ref_gene_id", "")).split(".")[0] in tv_ensg for r in mm10_recs],
        "target_in_mane_db": [bool(r.get("target_in_mane_db", True)) for r in mm10_recs],
        "p_v13b_bal": [x["p_transcript"] for x in b_sr],
        "p_v13a": [x["p_transcript"] for x in a_sr],
        "d_k2p": [x["d_k2p"] for x in b_sr],
        "d_aa": [x["d_aa"] for x in b_sr],
        "delta_paralog_whole": [x["delta_paralog_whole"] for x in b_sr],
        "best_paralog_bitscore": [x["best_paralog_bitscore"] for x in b_sr],
        "dup_vs_spec_ratio": [x["dup_vs_spec_ratio"] for x in b_sr],
        "is_tandem_family_caution": [x["is_tandem_family_caution"] for x in b_sr],
        "v13b_strict_action": [x["action"] for x in b_sr],
        "v13b_strict_reason": [x["reason"] for x in b_sr],
        "v13b_balanced_action": [x["action"] for x in b_bal],
        "v13b_balanced_reason": [x["reason"] for x in b_bal],
        "v13a_strict_action": [x["action"] for x in a_sr],
        "v13a_strict_reason": [x["reason"] for x in a_sr],
        "v13a_balanced_action": [x["action"] for x in a_bal],
        "v13a_balanced_reason": [x["reason"] for x in a_bal],
    })
    df_mm.to_csv(raw_dir / "mm10_catalog_preds.tsv", sep="\t", index=False)

    def summarize_mm_sub(sub_df: pd.DataFrame) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for cat in ("ortholog_one2one", "ortholog_one2many", "ortholog_many2many", "GLOBAL_CATALOG"):
            s = sub_df if cat == "GLOBAL_CATALOG" else sub_df[sub_df["orthology_type"] == cat]
            n_s = int(len(s))
            out[cat] = {
                "n": n_s,
                "v13b_balanced_t050_pass_pct": round(100.0 * float(np.mean(s["p_v13b_bal"] >= 0.50)), 2) if n_s else 0.0,
                "v13b_balanced_t080_pass_pct": round(100.0 * float(np.mean(s["p_v13b_bal"] >= 0.80)), 2) if n_s else 0.0,
                "v13b_strict_actions": s["v13b_strict_action"].value_counts().to_dict(),
                "v13b_balanced_actions": s["v13b_balanced_action"].value_counts().to_dict(),
                "v13a_strict_actions": s["v13a_strict_action"].value_counts().to_dict(),
                "v13a_balanced_actions": s["v13a_balanced_action"].value_counts().to_dict(),
            }
        return out

    mm10_summary = {
        "FULL": summarize_mm_sub(df_mm),
        "STRICTLY_DISJOINT_FROM_TV": summarize_mm_sub(df_mm[~df_mm["in_train_val_ensg"]]),
        "IN_TRAIN_VAL_ENSG": summarize_mm_sub(df_mm[df_mm["in_train_val_ensg"]]),
    }

    # -------------------------------------------------------------------------
    # Export Suite 5: Live Skin 3,216 + ALOX12B/PLA2G2F (neutral 120-mammal tree) + Sebum Controls
    # -------------------------------------------------------------------------
    bundle_dir = EVAL_DIR / "skin_replay_bundle"
    raw_fasta_dir = Path("/home/macatamo/keshav/virag_pipeline/output_curated_modules/fasta")
    skin_recs, scores_df, case_msa_trees = build_skin_replay_records_aligned(
        bundle_dir, data_root, args.n_workers, raw_fasta_dir=raw_fasta_dir
    )
    recs_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in skin_recs:
        recs_by_case[r["gene_model_id"].split("|")[0]].append(r)

    skin_sr_rows, skin_bal_rows = [], []
    for cid, crecs in recs_by_case.items():
        t_str, msa_m = case_msa_trees.get(cid, ("", {}))
        rsr = gate_bal.score_and_gate_records(crecs, tree_nwk_str=t_str, aligned_cds_by_species=msa_m, skip_diamond=False, mode="strict_relax")
        rba = gate_bal.score_and_gate_records(crecs, tree_nwk_str=t_str, aligned_cds_by_species=msa_m, skip_diamond=True, mode="balanced")
        bal_map = {x["gene_model_id"]: (x["action"], x["reason"]) for x in rba}
        for x in rsr:
            x["mode"] = "strict_relax+balanced"
            x["balanced_action"], x["balanced_reason"] = bal_map[x["gene_model_id"]]
        skin_sr_rows.extend(rsr)

    gdf = pd.DataFrame(skin_sr_rows)
    gdf["case_id"] = gdf["gene_model_id"].apply(lambda s: s.split("|")[0])
    merged_skin = scores_df.merge(gdf, on=["case_id", "species"], how="left", suffixes=("_v12", "_v13b"))
    merged_skin.to_csv(raw_dir / "skin_3216_strict_and_balanced.tsv", sep="\t", index=False)

    # Archived ALOX12B & PLA2G2F using neutral tree_hg38_assembly_120mammal.nh
    exon_lens = load_exon_lengths(bundle_dir, data_root)
    cetaceans = ["HLbalMys1", "HLdelLeu1", "HLorcOrc1", "HLturTru3", "balAcu1", "lipVex1", "phyCat1"]
    neutral_tree_nwk = (ckpt_dir / "tree_hg38_assembly_120mammal.nh").read_text(encoding="utf-8").strip()
    arch_rows: List[Dict[str, Any]] = []
    alox_actions: List[str] = []
    pla_cet_rows: Dict[str, Any] = {}

    for gname, gtid in [("ALOX12B", "ENST00000647874"), ("PLA2G2F", "ENST00000375102")]:
        fa_p = raw_fasta_dir / f"{gtid}.fa"
        grecs = extract_single_gene_fasta_records(gname, gtid, fa_p, exon_lens[gtid], data_root, args.n_workers)
        if gname == "ALOX12B":
            sub_recs = [r for r in grecs if r["species"] in cetaceans]
            t_arg, cds_arg = None, None
        else:
            # Score full mammalian alignment so Layer 4 has neutral background rates across 94+ mammals,
            # then emit the 7 cetacean rows
            sub_recs = grecs
            t_arg = neutral_tree_nwk
            cds_arg = {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(str(fa_p), "fasta") if rec.id != "hg38"}

        rsr = gate_bal.score_and_gate_records(sub_recs, tree_nwk_str=t_arg, aligned_cds_by_species=cds_arg, skip_diamond=False, mode="strict_relax")
        rba = gate_bal.score_and_gate_records(sub_recs, tree_nwk_str=t_arg, aligned_cds_by_species=cds_arg, skip_diamond=True, mode="balanced")
        bal_map = {x["gene_model_id"]: (x["action"], x["reason"]) for x in rba}
        for x in rsr:
            if x["species"] not in cetaceans:
                continue
            x["gene"] = gname
            x["balanced_action"], x["balanced_reason"] = bal_map[x["gene_model_id"]]
            if gname == "ALOX12B":
                alox_actions.append(x["action"])
            else:
                pla_cet_rows[x["species"]] = {"strict": x["action"], "balanced": x["balanced_action"], "reason": x["reason"]}
            arch_rows.append(x)

    if len(alox_actions) != 6 or any(a != "REJECT_PARALOG" for a in alox_actions):
        raise RuntimeError(f"Expected 6/6 ALOX12B REJECT_PARALOG, got {alox_actions}")
    pd.DataFrame(arch_rows).to_csv(raw_dir / "skin_alox12b_pla2g2f.tsv", sep="\t", index=False)

    # Sebum controls: GPAM, GPAT4, LPIN1
    sebum_root = Path("/home/macatamo/keshav/virag_pipeline/output_skin_candidates_sebum_relax_projection_20261120/parts")
    sebum_rows: List[Dict[str, Any]] = []
    for gname, gtid in [("GPAM", "ENST00000348367"), ("GPAT4", "ENST00000396987"), ("LPIN1", "ENST00000674199")]:
        grecs = extract_single_gene_fasta_records(gname, gtid, sebum_root / gtid / "fasta" / f"{gtid}.fa", exon_lens[gtid], data_root, args.n_workers)
        rsr = gate_bal.score_and_gate_records(grecs, skip_diamond=False, mode="strict_relax")
        rba = gate_bal.score_and_gate_records(grecs, skip_diamond=True, mode="balanced")
        bal_map = {x["gene_model_id"]: (x["action"], x["reason"]) for x in rba}
        for x in rsr:
            x["gene"] = gname
            x["mode"] = "strict_relax+balanced"
            x["balanced_action"], x["balanced_reason"] = bal_map[x["gene_model_id"]]
        sebum_rows.extend(rsr)
    sebum_df = pd.DataFrame(sebum_rows)
    sebum_df.to_csv(raw_dir / "skin_sebum_controls.tsv", sep="\t", index=False)

    awat2_bov = merged_skin[(merged_skin["gene"] == "AWAT2") & (merged_skin["species"].isin(["HLbosInd1", "bosMut1", "bosTau8", "bubBub1"]))]
    serp_bats = merged_skin[(merged_skin["case_id"] == "Bats:SERPINB7") & (merged_skin["species"].isin(["HLpteVam2", "pteAle1"]))]
    fa_7 = ["ornAna2", "sarHar1", "HLphaCin1", "eriEur2", "sorAra2", "dasNov3", "HLproCap2"]
    fa_df = merged_skin[merged_skin["species"].isin(fa_7)]

    skin_summary = {
        "alox12b_all_reject_paralog": True,
        "alox12b_count": len(alox_actions),
        "pla2g2f_layer4_tree_used": "checkpoints/tree_hg38_assembly_120mammal.nh",
        "pla2g2f_cetaceans": pla_cet_rows,
        "awat2_bovids": awat2_bov[["species", "p_transcript", "action", "balanced_action", "reason"]].to_dict("records"),
        "serpinb7_bats": serp_bats[["species", "p_transcript", "action", "balanced_action", "reason"]].to_dict("records"),
        "skin_3216": {
            "n": int(len(merged_skin)),
            "strict_relax_actions": merged_skin["action"].value_counts().to_dict(),
            "balanced_actions": merged_skin["balanced_action"].value_counts().to_dict(),
            "distant_7taxa_strict_relax": fa_df["action"].value_counts().to_dict(),
            "distant_7taxa_balanced": fa_df["balanced_action"].value_counts().to_dict(),
        },
        "pof1b": {
            "n": int((merged_skin["gene"] == "POF1B").sum()),
            "strict_relax": merged_skin[merged_skin["gene"] == "POF1B"]["action"].value_counts().to_dict(),
            "balanced": merged_skin[merged_skin["gene"] == "POF1B"]["balanced_action"].value_counts().to_dict(),
        },
        "sebum_by_gene": {
            g: {
                "n": int(len(grp)),
                "strict_relax": grp["action"].value_counts().to_dict(),
                "balanced": grp["balanced_action"].value_counts().to_dict(),
            }
            for g, grp in sebum_df.groupby("gene")
        },
    }

    manifest = {
        "release_name": "RELEASE_V13_1_LOCKED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fixes_applied": [
            "Terminal '---' exon truncation stripping prior to feature extraction (internal deletions preserved)",
            "Prevalence-safe neutral species_clock_table.json (Train-calibrated + 120-mammal neutral tree, zero test leakage)",
            "Layer 4 REJECT_PARALOG tip pruning before sister-dS check + 3-taxon cousin triangulation",
            "Layer 2 chimera mask guard: never mask exons with aligned nt or aa identity >= 0.85",
            "Neutral tree_hg38_assembly_120mammal.nh for archived PLA2G2F Layer 4",
            "Synchronized feature_cache_v13_1 + GPU retraining + HGNC gene symbols in enst_to_meta.tsv & human_mane_proteins.fa",
        ],
        "models": {
            "primary_1to1_strict_gate": {
                "checkpoint": "checkpoints/v13b_balanced_best.pth",
                "variant": "v13b",
                "best_val_metrics": ck_bal["best_val_metrics"],
            },
            "catalog_mode": {
                "checkpoint": "checkpoints/v13a_unified_best.pth",
                "variant": "v13a",
                "best_val_metrics": ck_v13a["best_val_metrics"],
            },
        },
        "zero_leakage_splits": {
            "train_transcripts": len(zero_m["train_transcripts"]),
            "val_transcripts": len(zero_m["val_transcripts"]),
            "test_transcripts": len(zero_m["test_transcripts"]),
        },
        "verified_metrics": {
            "benchmarks": bench_metrics,
            "mm10_catalog": mm10_summary,
            "skin_and_controls": skin_summary,
        },
    }
    (rel_dir / "RELEASE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_sha256sums(rel_dir)
    logger.info("RELEASE_V13_1_LOCKED build & sha256sum verification complete!")


if __name__ == "__main__":
    main()
