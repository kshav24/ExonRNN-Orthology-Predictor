#!/usr/bin/env python3
# requires: torch>=2.9, pandas>=2.0, numpy>=1.26, biopython>=1.81
"""Phase 5.2 Bugfix Re-Scoring:
- Suite 4 (mm10 N=88,870) with ENSG-keyed DIAMOND + fixed OrthologyGate (strict_relax & balanced)
- Suite 5 (3,216 skin rows + ALOX12B + PLA2G2F + GPAM/GPAT4/LPIN1) with strict_relax & balanced modes
"""

import argparse
import json
import logging
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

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
from run_phase5_1_followup_audit import load_exon_lengths
from run_phase5_forensic_eval import build_skin_replay_records
from train_v13 import preprocess_v13_matrices

logger = logging.getLogger(__name__)


def summarize_mm10_actions(
    otypes: np.ndarray,
    p_bal: np.ndarray,
    actions_bal_sr: np.ndarray,
    actions_bal_bal: np.ndarray,
    actions_v13a_sr: np.ndarray,
    actions_v13a_bal: np.ndarray,
) -> Dict[str, Any]:
    """Summarize mm10 pass rates & gate action counts per orthology category."""
    action_keys = (
        "PASS_ORTHOLOG",
        "HOLD_BORDERLINE_REVIEW",
        "HOLD_TANDEM_REVIEW",
        "MASK_CHIMERIC_EXON",
        "REJECT_PARALOG",
    )
    out: Dict[str, Any] = {}
    for cat in ("ortholog_one2one", "ortholog_one2many", "ortholog_many2many", "GLOBAL_CATALOG"):
        mask = np.ones(len(otypes), dtype=bool) if cat == "GLOBAL_CATALOG" else (otypes == cat)
        n_cat = int(np.sum(mask))

        def count_dict(arr: np.ndarray) -> Dict[str, int]:
            sub = arr[mask]
            return {k: int(np.sum(sub == k)) for k in action_keys}

        out[cat] = {
            "n": n_cat,
            "v13b_balanced_t050_pass_pct": round(100.0 * float(np.mean(p_bal[mask] >= 0.50)), 2),
            "v13b_balanced_t080_pass_pct": round(100.0 * float(np.mean(p_bal[mask] >= 0.80)), 2),
            "v13b_gate_strict_relax": count_dict(actions_bal_sr),
            "v13b_gate_balanced": count_dict(actions_bal_bal),
            "v13a_gate_strict_relax": count_dict(actions_v13a_sr),
            "v13a_gate_balanced": count_dict(actions_v13a_bal),
        }
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Phase 5.2 Bugfix Pass (Wrapper & ENSG DIAMOND Fix).")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--diamond_bin", default="/home/macatamo/keshav/v13_orthology_pipeline/.venv/bin/diamond")
    parser.add_argument("--n_workers", type=int, default=72)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Phase 5.2 running on device=%s, n_workers=%d", device, args.n_workers)
    data_root = v12_fix.detect_data_root(args.data_root)

    dmnd_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane.dmnd"
    self_p = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_self_paralogs.tsv"
    mane_fa = PIPE_ROOT / "02_v12_quickwins_and_baselines" / "human_mane_proteins.fa"
    bal_ckpt = EVAL_DIR / "phase5_1_polish" / "v13b_balanced_best.pth"
    v13a_ckpt = PIPE_ROOT / "03_v13_model" / "v13a_unified_best.pth"

    db_map, full_map, _ = vf.load_enst_to_ensg_map(mane_fa)
    self_table = vf.load_self_paralog_table(self_p, db_enst_to_ensg=db_map)

    # =========================================================================
    # SUITE 4: Mouse mm10 (N=88,870) — ENSG-Keyed DIAMOND + Gate Diagnostic
    # =========================================================================
    mm10_csv = data_root / "mm10_eval_data" / "mm10_orthology_eval_raw.csv"
    mm10_cache = PIPE_ROOT / "03_v13_model" / "feature_cache" / "v13_mm10.pkl"
    df_mm10_meta = pd.read_csv(
        mm10_csv, usecols=["transcript_id", "ref_gene_id", "ref_transcript_id", "orthology_type"]
    ).drop_duplicates("transcript_id")
    otype_map = dict(zip(df_mm10_meta["transcript_id"], df_mm10_meta["orthology_type"]))
    ref_gene_map = dict(zip(df_mm10_meta["transcript_id"], df_mm10_meta["ref_gene_id"]))

    with mm10_cache.open("rb") as fh:
        mm10_recs: List[Dict[str, Any]] = pickle.load(fh)

    otypes = np.array([otype_map[r["gene_model_id"]] for r in mm10_recs])
    before_neg1 = int(sum(1 for r in mm10_recs if float(r["macro_diamond"][2]) <= -0.999))
    before_hold_trigger = int(
        sum(
            1
            for r in mm10_recs
            if float(r["macro_diamond"][5]) >= 0.5
            or (
                bool(r.get("has_diamond_hits", True))
                and float(r["macro_diamond"][2]) <= 0.05
                and float(r["macro_diamond"][4]) >= 0.95
            )
        )
    )
    before_one2one_hold = int(
        sum(
            1
            for r, ot in zip(mm10_recs, otypes)
            if ot == "ortholog_one2one"
            and (
                float(r["macro_diamond"][5]) >= 0.5
                or (
                    bool(r.get("has_diamond_hits", True))
                    and float(r["macro_diamond"][2]) <= 0.05
                    and float(r["macro_diamond"][4]) >= 0.95
                )
            )
        )
    )

    for r in mm10_recs:
        rg = str(ref_gene_map.get(r["gene_model_id"], "")).split(".")[0]
        if rg.startswith("ENSG"):
            r["gene_id"] = rg
            r["ref_gene_id"] = rg

    vf.compute_diamond_competitive_features(
        mm10_recs,
        dmnd_p,
        self_table,
        args.diamond_bin,
        n_threads=args.n_workers,
        mane_fasta=mane_fa,
        enst_to_ensg=full_map,
        db_enst_to_ensg=db_map,
    )

    after_has_hits = int(sum(1 for r in mm10_recs if r.get("has_diamond_hits")))
    after_target_pos = int(sum(1 for r in mm10_recs if float(r.get("target_bitscore", 0.0)) > 0.0))
    after_delta_pos = int(sum(1 for r in mm10_recs if float(r["macro_diamond"][2]) > 0.0))
    logger.info(
        "mm10 DIAMOND Before/After: before_neg1=%d/%d -> after_has_hits=%d, target_bs>0=%d, delta>0=%d",
        before_neg1, len(mm10_recs), after_has_hits, after_target_pos, after_delta_pos,
    )

    m_bal, ck_bal = load_ckpt(bal_ckpt, device)
    mm10_clocks = vf.build_calibrated_clocks(mm10_recs, by_species=False)
    X_mm10, c_mm10, V_mm10, _, _ = preprocess_v13_matrices(mm10_recs, "v13b", mm10_clocks, fit=False, prep=ck_bal["prep"])
    p_mm10_bal = predict_probs(m_bal, X_mm10, c_mm10, V_mm10, np.ones(len(mm10_recs), dtype=np.int64), device)

    gate_bal = og.OrthologyGate(
        str(bal_ckpt), str(dmnd_p), str(self_p), diamond_bin=args.diamond_bin,
        n_threads=args.n_workers, device=str(device), variant="v13b", mode="strict_relax",
    )
    gate_v13a = og.OrthologyGate(
        str(v13a_ckpt), str(dmnd_p), str(self_p), diamond_bin=args.diamond_bin,
        n_threads=args.n_workers, device=str(device), variant="v13a", mode="strict_relax",
    )

    mm10_bal_sr = np.array([r["action"] for r in gate_bal.score_and_gate_records(mm10_recs, skip_diamond=True, mode="strict_relax")])
    mm10_bal_bal = np.array([r["action"] for r in gate_bal.score_and_gate_records(mm10_recs, skip_diamond=True, mode="balanced")])
    mm10_v13a_sr = np.array([r["action"] for r in gate_v13a.score_and_gate_records(mm10_recs, skip_diamond=True, mode="strict_relax")])
    mm10_v13a_bal = np.array([r["action"] for r in gate_v13a.score_and_gate_records(mm10_recs, skip_diamond=True, mode="balanced")])

    mm10_summary = summarize_mm10_actions(otypes, p_mm10_bal, mm10_bal_sr, mm10_bal_bal, mm10_v13a_sr, mm10_v13a_bal)
    mm10_diag = {
        "n_total": len(mm10_recs),
        "before_delta_neg1": before_neg1,
        "before_hold_trigger_total": before_hold_trigger,
        "before_one2one_hold_trigger": before_one2one_hold,
        "after_has_diamond_hits": after_has_hits,
        "after_target_bitscore_gt0": after_target_pos,
        "after_delta_whole_gt0": after_delta_pos,
        "after_v13a_strict_relax_one2one_hold_tandem": mm10_summary["ortholog_one2one"]["v13a_gate_strict_relax"]["HOLD_TANDEM_REVIEW"],
        "after_v13b_strict_relax_one2one_hold_tandem": mm10_summary["ortholog_one2one"]["v13b_gate_strict_relax"]["HOLD_TANDEM_REVIEW"],
    }

    # =========================================================================
    # SUITE 5: 3,216 Skin Rows + ALOX12B + PLA2G2F + GPAM/GPAT4/LPIN1
    # =========================================================================
    bundle_dir = EVAL_DIR / "skin_replay_bundle"
    raw_fasta_dir = Path("/home/macatamo/keshav/virag_pipeline/output_curated_modules/fasta")
    skin_recs, scores_df, case_msa_trees = build_skin_replay_records(
        bundle_dir, data_root, args.n_workers, raw_fasta_dir=raw_fasta_dir
    )

    recs_by_case: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in skin_recs:
        recs_by_case[r["gene_model_id"].split("|")[0]].append(r)

    rows_sr, rows_bal = [], []
    for cid, crecs in recs_by_case.items():
        t_str, msa_m = case_msa_trees.get(cid, ("", {}))
        rows_sr.extend(gate_bal.score_and_gate_records(crecs, tree_nwk_str=t_str, aligned_cds_by_species=msa_m, skip_diamond=False, mode="strict_relax"))
        rows_bal.extend(gate_bal.score_and_gate_records(crecs, tree_nwk_str=t_str, aligned_cds_by_species=msa_m, skip_diamond=True, mode="balanced"))

    def merge_and_save_skin(grows: List[Dict[str, Any]], fname: str) -> pd.DataFrame:
        gdf = pd.DataFrame(grows)
        gdf["case_id"] = gdf["gene_model_id"].apply(lambda s: s.split("|")[0])
        merged = scores_df.merge(gdf, on=["case_id", "species"], how="left", suffixes=("_v12", "_v13b"))
        merged.to_csv(THIS_DIR / fname, sep="\t", index=False)
        return merged

    merged_sr = merge_and_save_skin(rows_sr, "skin_replay_p52_strict_relax.tsv")
    merged_bal = merge_and_save_skin(rows_bal, "skin_replay_p52_balanced.tsv")

    # Archived ALOX12B & PLA2G2F
    exon_lens = load_exon_lengths(bundle_dir, data_root)
    cetaceans = ["HLbalMys1", "HLdelLeu1", "HLorcOrc1", "HLturTru3", "balAcu1", "lipVex1", "phyCat1"]
    arch_rows_all: List[Dict[str, Any]] = []
    for gname, gtid in [("ALOX12B", "ENST00000647874"), ("PLA2G2F", "ENST00000375102")]:
        grecs = extract_single_gene_fasta_records(gname, gtid, raw_fasta_dir / f"{gtid}.fa", exon_lens[gtid], data_root, args.n_workers)
        sub_recs = [r for r in grecs if r["species"] in cetaceans]
        rsr = gate_bal.score_and_gate_records(sub_recs, skip_diamond=False, mode="strict_relax")
        rba = gate_bal.score_and_gate_records(sub_recs, skip_diamond=True, mode="balanced")
        bal_map = {x["gene_model_id"]: (x["action"], x["reason"]) for x in rba}
        for x in rsr:
            x["gene"] = gname
            x["balanced_action"], x["balanced_reason"] = bal_map[x["gene_model_id"]]
        arch_rows_all.extend(rsr)
    pd.DataFrame(arch_rows_all).to_csv(THIS_DIR / "archived_alox12b_pla2g2f_p52.tsv", sep="\t", index=False)

    # Sebum controls: GPAM, GPAT4, LPIN1
    sebum_root = Path("/home/macatamo/keshav/virag_pipeline/output_skin_candidates_sebum_relax_projection_20261120/parts")
    sebum_rows_all: List[Dict[str, Any]] = []
    sebum_summary: Dict[str, Any] = {}
    for gname, gtid in [("GPAM", "ENST00000348367"), ("GPAT4", "ENST00000396987"), ("LPIN1", "ENST00000674199")]:
        grecs = extract_single_gene_fasta_records(
            gname, gtid, sebum_root / gtid / "fasta" / f"{gtid}.fa", exon_lens[gtid], data_root, args.n_workers
        )
        rsr = gate_bal.score_and_gate_records(grecs, skip_diamond=False, mode="strict_relax")
        rba = gate_bal.score_and_gate_records(grecs, skip_diamond=True, mode="balanced")
        bal_map = {x["gene_model_id"]: (x["action"], x["reason"]) for x in rba}
        for x in rsr:
            x["gene"] = gname
            x["balanced_action"], x["balanced_reason"] = bal_map[x["gene_model_id"]]
        sebum_rows_all.extend(rsr)
        sebum_summary[gname] = {
            "transcript_id": gtid,
            "n_scored": len(rsr),
            "strict_relax_actions": dict(Counter(x["action"] for x in rsr)),
            "balanced_actions": dict(Counter(x["balanced_action"] for x in rsr)),
        }
    pd.DataFrame(sebum_rows_all).to_csv(THIS_DIR / "sebum_controls_p52.tsv", sep="\t", index=False)

    fa_7 = ["ornAna2", "sarHar1", "HLphaCin1", "eriEur2", "sorAra2", "dasNov3", "HLproCap2"]
    skin_summary = {
        "n_total": int(len(merged_sr)),
        "strict_relax_overall_actions": merged_sr["action"].value_counts().to_dict(),
        "balanced_overall_actions": merged_bal["action"].value_counts().to_dict(),
        "pof1b_strict_relax_actions": merged_sr[merged_sr["gene"] == "POF1B"]["action"].value_counts().to_dict(),
        "pof1b_balanced_actions": merged_bal[merged_bal["gene"] == "POF1B"]["action"].value_counts().to_dict(),
        "distant_7taxa_strict_relax": merged_sr[merged_sr["species"].isin(fa_7)]["action"].value_counts().to_dict(),
        "distant_7taxa_balanced": merged_bal[merged_bal["species"].isin(fa_7)]["action"].value_counts().to_dict(),
        "distant_7taxa_per_species_strict_relax": {
            sp: grp["action"].value_counts().to_dict()
            for sp, grp in merged_sr[merged_sr["species"].isin(fa_7)].groupby("species")
        },
        "distant_7taxa_per_species_balanced": {
            sp: grp["action"].value_counts().to_dict()
            for sp, grp in merged_bal[merged_bal["species"].isin(fa_7)].groupby("species")
        },
        "sebum_controls": sebum_summary,
    }

    (THIS_DIR / "phase5_2_results.json").write_text(
        json.dumps({"mm10_diagnostics": mm10_diag, "mm10_summary": mm10_summary, "skin_summary": skin_summary}, indent=2),
        encoding="utf-8",
    )
    logger.info("Phase 5.2 bugfix re-scoring complete.")


if __name__ == "__main__":
    main()
