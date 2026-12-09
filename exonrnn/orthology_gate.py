#!/usr/bin/env python3
# requires: torch>=2.0, pandas>=2.0, numpy>=1.24, biopython>=1.81
"""
orthology_gate.py — 4-Layer ExonRNN + DIAMOND + Sister-dS Orthology Gate.

Sits downstream of CESAR exon realignment and upstream of GeneLossCaller / HyPhy RELAX:
  Layer 1: Neutral-clock-calibrated ExonRNN scoring (GPU or CPU)
  Layer 2: Exon-Level Chimera Masking (MASK_CHIMERIC_EXON) with >=85% identity protection
  Layer 3: Competitive Human MANE DIAMOND delta_paralog + Co-Ortholog/Tandem Guard
  Layer 4: Pruned Sister-Taxon Pairwise 4-fold dS Check + 3-Taxon Cousin Triangulation
"""

import csv
import logging
import math
import re
from io import StringIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from Bio import Phylo

from exonrnn import features as feat_mod
from exonrnn.model import ExonRNN, assign_confidence_tier

logger = logging.getLogger("exonrnn.orthology_gate")

FOUR_FOLD_PREFIXES = {"CT", "GT", "TC", "CC", "AC", "GC", "CG", "GG"}


def _normalize_gate_mode(mode: str) -> str:
    if mode in ("strict", "strict_relax"):
        return "strict_relax"
    if mode == "balanced":
        return "balanced"
    raise ValueError(f"Unsupported OrthologyGate mode: {mode!r} (expected 'strict' / 'strict_relax' or 'balanced')")


def _pairwise_4fold_ds(seq1: str, seq2: str, cap: float = 2.5) -> Tuple[float, int]:
    """Compute Jukes-Cantor corrected 4-fold dS (falling back to 3rd-pos if <15 4-fold sites)."""
    valid_4f, diff_4f = 0, 0
    valid_pos3, diff_pos3 = 0, 0
    n = min(len(seq1), len(seq2)) - 2
    for i in range(0, n, 3):
        c1 = seq1[i : i + 3].upper()
        c2 = seq2[i : i + 3].upper()
        if "-" in c1 or "-" in c2 or "N" in c1 or "N" in c2:
            continue
        valid_pos3 += 1
        if c1[2] != c2[2]:
            diff_pos3 += 1
        if c1[:2] == c2[:2] and c1[:2] in FOUR_FOLD_PREFIXES:
            valid_4f += 1
            if c1[2] != c2[2]:
                diff_4f += 1

    if valid_4f >= 15:
        p, n_sites = diff_4f / valid_4f, valid_4f
    elif valid_pos3 >= 15:
        p, n_sites = diff_pos3 / valid_pos3, valid_pos3
    else:
        return 0.0, 0

    if p >= 0.74:
        return cap, n_sites
    ds = -0.75 * math.log(max(1.0 - (4.0 / 3.0) * p, 1e-6))
    return float(min(max(ds, 0.0), cap)), n_sites


def _strip_tip_tag(name: str) -> str:
    return re.sub(r"\{.*\}$", "", (name or "").strip())


def compute_sister_ds_flags(
    tree_nwk_str: str,
    aligned_cds_by_species: Dict[str, str],
    ratio_threshold: float = 3.0,
    min_ds_obs: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """Layer 4: Leave-pair-out Sister-Taxon Pairwise dS Consistency Check with 3-taxon triangulation."""
    flags: Dict[str, Dict[str, Any]] = {}
    if not tree_nwk_str or len(aligned_cds_by_species) < 3:
        return flags

    tree = Phylo.read(StringIO(tree_nwk_str), "newick")
    for clade in tree.find_clades():
        if clade.branch_length is None:
            clade.branch_length = 1.0

    tips = tree.get_terminals()
    tip_by_name = {
        _strip_tip_tag(t.name): t
        for t in tips
        if _strip_tip_tag(t.name) in aligned_cds_by_species
    }
    if len(tip_by_name) < 3:
        return flags

    sp_list = sorted(tip_by_name.keys())
    nearest_info: Dict[str, Tuple[str, float, float]] = {}
    pair_rates: Dict[frozenset, float] = {}

    for sp1 in sp_list:
        best_sp2, best_td = None, float("inf")
        for sp2 in sp_list:
            if sp1 == sp2:
                continue
            td = float(tree.distance(tip_by_name[sp1], tip_by_name[sp2]))
            if td < best_td:
                best_td, best_sp2 = td, sp2
        if best_sp2 is None or best_td <= 1e-6:
            continue
        ds_obs, n_sites = _pairwise_4fold_ds(aligned_cds_by_species[sp1], aligned_cds_by_species[best_sp2])
        if n_sites >= 15:
            nearest_info[sp1] = (best_sp2, best_td, ds_obs)
            pair_rates[frozenset((sp1, best_sp2))] = ds_obs / max(best_td, 1e-4)

    if not nearest_info:
        return flags

    all_unordered = [(sp_list[i], sp_list[j]) for i in range(len(sp_list)) for j in range(i + 1, len(sp_list))]
    if len(all_unordered) > 250:
        step = max(len(all_unordered) // 250, 1)
        all_unordered = all_unordered[::step]

    for u, v in all_unordered:
        key = frozenset((u, v))
        if key in pair_rates:
            continue
        td = float(tree.distance(tip_by_name[u], tip_by_name[v]))
        if td <= 1e-6:
            continue
        ds_uv, n_sites = _pairwise_4fold_ds(aligned_cds_by_species[u], aligned_cds_by_species[v])
        if n_sites >= 15:
            pair_rates[key] = ds_uv / max(td, 1e-4)

    for sp1, (sp2, td, ds_obs) in nearest_info.items():
        pair_key = frozenset((sp1, sp2))
        bg_rates = [rate for k, rate in pair_rates.items() if k != pair_key] or list(pair_rates.values())
        median_bg_rate = max(float(np.median(bg_rates)), 0.05)
        ds_exp = median_bg_rate * td
        ratio = ds_obs / max(ds_exp, 0.01)
        if ratio >= ratio_threshold and ds_obs >= min_ds_obs:
            mrca = tree.common_ancestor(tip_by_name[sp1], tip_by_name[sp2])
            cousin_cands = sorted(
                (
                    (float(tree.distance(mrca, tip_by_name[c])), c)
                    for c in sp_list
                    if c not in (sp1, sp2)
                ),
                key=lambda x: x[0],
            )
            tri_info: Dict[str, Any] = {}
            is_clean_by_tri = False
            for _, cousin in cousin_cands:
                ds_1c, n_1c = _pairwise_4fold_ds(aligned_cds_by_species[sp1], aligned_cds_by_species[cousin])
                ds_2c, n_2c = _pairwise_4fold_ds(aligned_cds_by_species[sp2], aligned_cds_by_species[cousin])
                if n_1c < 15 or n_2c < 15:
                    continue
                td_1c = float(tree.distance(tip_by_name[sp1], tip_by_name[cousin]))
                ds_exp_1c = median_bg_rate * td_1c
                sp1_clean_vs_bg = (ds_1c < min_ds_obs) or ((ds_1c / max(ds_exp_1c, 0.01)) < ratio_threshold)
                sp2_is_outlier = (ds_2c / max(ds_1c, 0.02)) >= 1.5
                tri_info = {
                    "cousin": cousin,
                    "ds_self_cousin": round(ds_1c, 4),
                    "ds_sister_cousin": round(ds_2c, 4),
                }
                if sp1_clean_vs_bg and sp2_is_outlier:
                    is_clean_by_tri = True
                break
            if is_clean_by_tri:
                continue
            flags[sp1] = {
                "sister": sp2,
                "tree_dist": round(td, 4),
                "ds_obs": round(ds_obs, 4),
                "ds_exp": round(ds_exp, 4),
                "ds_ratio": round(ratio, 2),
                "flag": True,
                **tri_info,
            }
    return flags


def decide_gate_action(
    p_t: float,
    has_diamond_hits: bool,
    B_paralog: float,
    delta_whole: float,
    dup_vs_spec: float,
    is_tandem: float,
    mask_exons: List[int],
    sis_flag: bool,
    sis_info: Dict[str, Any],
    active_mode: str,
) -> Tuple[str, str]:
    """Apply Layer 1–4 paralog-safe tiered decision rules."""
    norm_mode = _normalize_gate_mode(active_mode)
    pass_cutoff = 0.80 if norm_mode == "strict_relax" else 0.50

    if p_t < 0.25:
        return "REJECT_PARALOG", "LOW_CONFIDENCE_DECOY"
    if has_diamond_hits and B_paralog >= 50.0 and delta_whole < -0.15:
        return "REJECT_PARALOG", "PARALOG_MISPROJECTION"
    if mask_exons:
        return "MASK_CHIMERIC_EXON", f"LOCALIZED_CHIMERA_EXONS_{','.join(map(str, mask_exons))}"
    if sis_flag:
        return "HOLD_SISTER_COPY_SWITCH", f"SISTER_DS_RATIO_{sis_info.get('ds_ratio', 0.0)}x_vs_{sis_info.get('sister', '')}"
    if (is_tandem >= 0.5 and -0.15 <= delta_whole <= 0.05) or (
        has_diamond_hits and -0.15 <= delta_whole <= 0.05 and dup_vs_spec >= 0.95
    ):
        return "HOLD_TANDEM_REVIEW", "AMBIGUOUS_TANDEM_OR_COORTHOLOG"
    if p_t < pass_cutoff:
        reason = "BORDERLINE_STRICT_REVIEW" if norm_mode == "strict_relax" else "BORDERLINE_BALANCED_REVIEW"
        return "HOLD_BORDERLINE_REVIEW", reason
    return "PASS_ORTHOLOG", "PASS"


class OrthologyGate:
    """4-Layer ExonRNN + DIAMOND + Sister-dS Orthology Gate."""

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        dmnd_path: Optional[str] = None,
        self_paralog_tsv: Optional[str] = None,
        diamond_bin: Optional[str] = None,
        n_threads: int = 4,
        device: str = "auto",
        model_mode: Optional[str] = None,
        mode: str = "strict",
        mane_fasta: Optional[str] = None,
        species_clock_table: Optional[str] = None,
    ) -> None:
        self.mode = _normalize_gate_mode(mode)
        if device == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if ckpt_path is None:
            fname = "exonrnn_sequence_only.pth" if model_mode == "sequence_only" else "exonrnn_orthology.pth"
            resolved_ckpt = feat_mod.DEFAULT_MODELS_DIR / fname
        else:
            resolved_ckpt = Path(ckpt_path)

        self.ckpt = torch.load(str(resolved_ckpt), map_location=self.device, weights_only=False)
        raw_mode = model_mode or self.ckpt.get("model_mode") or "orthology"
        self.model_mode = "sequence_only" if raw_mode == "sequence_only" else "orthology"

        self.model = ExonRNN(
            input_dim=self.ckpt["input_dim"],
            macro_dim=self.ckpt["macro_dim"],
            clock_dim=4,
            hidden_dim=128,
            num_layers=2,
            dropout=0.2,
            tau=0.10,
            veto_idx=12,
        ).to(self.device)
        self.model.load_state_dict(self.ckpt["model_state_dict"])
        self.model.eval()

        self.dmnd_path = Path(dmnd_path) if dmnd_path else (feat_mod.DEFAULT_MODELS_DIR / "human_mane_proteins.dmnd")
        self.mane_fasta = Path(mane_fasta) if mane_fasta else self.dmnd_path.with_name("human_mane_proteins.fa")
        if not self.mane_fasta.exists():
            self.mane_fasta = None

        self.db_enst_to_ensg, self.enst_to_ensg, _ = feat_mod.load_enst_to_ensg_map(self.mane_fasta)

        resolved_self = Path(self_paralog_tsv) if self_paralog_tsv else (feat_mod.DEFAULT_MODELS_DIR / "human_self_paralogs.tsv")
        if resolved_self.exists():
            self.self_table = feat_mod.load_self_paralog_table(resolved_self, db_enst_to_ensg=self.db_enst_to_ensg)
        else:
            self.self_table = {}

        ckpt_clock = resolved_ckpt.with_name("species_clock_table.json")
        clock_p = Path(species_clock_table) if species_clock_table else (ckpt_clock if ckpt_clock.exists() else None)
        self.species_clock_table = feat_mod.load_species_clock_table(clock_p)
        self.diamond_bin = diamond_bin
        self.n_threads = n_threads

    def score_and_gate_records(
        self,
        records: List[Dict[str, Any]],
        tree_nwk_str: Optional[str] = None,
        aligned_cds_by_species: Optional[Dict[str, str]] = None,
        d_genome_override: Optional[float] = None,
        d_aa_genome_override: Optional[float] = None,
        skip_diamond: bool = False,
        mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Run all 4 layers on extracted base records and return deterministic audit rows."""
        if not records:
            return []
        active_mode = _normalize_gate_mode(mode or self.mode)

        use_diamond = (self.model_mode == "orthology") and (not skip_diamond)
        if use_diamond:
            feat_mod.compute_diamond_competitive_features(
                records,
                self.dmnd_path,
                self.self_table,
                self.diamond_bin,
                n_threads=self.n_threads,
                mane_fasta=self.mane_fasta,
                enst_to_ensg=self.enst_to_ensg,
                db_enst_to_ensg=self.db_enst_to_ensg,
            )

        clocks_raw = feat_mod.build_calibrated_clocks(
            records,
            d_genome=d_genome_override,
            d_aa_genome=d_aa_genome_override,
            by_species=False,
            clock_table=self.species_clock_table,
        )
        x_sc, c_st, v_arr, _ = feat_mod.preprocess_matrices(
            records, self.model_mode, clocks_raw, prep=self.ckpt["prep"]
        )

        # Layer 1: ExonRNN forward pass
        p_trans_list: List[float] = []
        p_exons_list: List[np.ndarray] = []
        with torch.no_grad():
            if len(x_sc) <= 16:
                for i, x in enumerate(x_sc):
                    xt = torch.as_tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
                    lt = torch.tensor([len(x)], dtype=torch.long)
                    ct = torch.as_tensor(c_st[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                    vt = torch.as_tensor(v_arr[i], dtype=torch.float32, device=self.device).unsqueeze(0)
                    logit_t, ex_logits, _, _, _ = self.model(xt, lt, ct, vt)
                    p_trans_list.append(float(torch.sigmoid(logit_t).item()))
                    p_exons_list.append(torch.sigmoid(ex_logits).squeeze(0).cpu().numpy())
            else:
                batch_sz = 512
                feat_dim = x_sc[0].shape[1]
                for st in range(0, len(x_sc), batch_sz):
                    en = min(st + batch_sz, len(x_sc))
                    bs = en - st
                    lengths = [len(x_sc[j]) for j in range(st, en)]
                    max_l = max(lengths)
                    x_pad = torch.zeros((bs, max_l, feat_dim), dtype=torch.float32, device=self.device)
                    for k, j in enumerate(range(st, en)):
                        x_pad[k, : lengths[k]] = torch.as_tensor(x_sc[j], dtype=torch.float32, device=self.device)
                    lt = torch.tensor(lengths, dtype=torch.long)
                    ct = torch.as_tensor(c_st[st:en], dtype=torch.float32, device=self.device)
                    vt = torch.as_tensor(v_arr[st:en], dtype=torch.float32, device=self.device)
                    logits_b, ex_logits_b, _, _, _ = self.model(x_pad, lt, ct, vt)
                    pt_b = torch.sigmoid(logits_b).reshape(-1).cpu().numpy()
                    pex_b = torch.sigmoid(ex_logits_b).reshape(bs, max_l).cpu().numpy()
                    for k in range(bs):
                        p_trans_list.append(float(pt_b[k]))
                        p_exons_list.append(pex_b[k, : lengths[k]])

        # Pass 1: Layers 1–3 BEFORE Layer 4
        pre_records: List[Dict[str, Any]] = []
        rejected_species = set()
        for i, rec in enumerate(records):
            sp = rec["species"]
            p_t = p_trans_list[i]
            p_ex = p_exons_list[i]
            n_ex = len(p_ex)

            if self.model_mode == "orthology":
                md = rec["macro_diamond"]
                delta_whole = float(md[2])
                delta_min_ex = float(md[3])
                dup_vs_spec = float(md[4])
                is_tandem = float(md[5])
                has_diamond_hits = bool(rec.get("has_diamond_hits", (float(md[1]) > 0.0 or delta_whole > -0.999)))
                ex_deltas = rec["exon_delta_paralog"].reshape(-1)
                has_nontarget_arr = rec.get("exon_has_nontarget_hsp")
                nontarget_bs_arr = rec.get("exon_nontarget_best_bs")
                default_b_para = (
                    float(np.max(nontarget_bs_arr))
                    if (nontarget_bs_arr is not None and len(nontarget_bs_arr) > 0)
                    else 0.0
                )
                B_paralog = float(rec.get("best_paralog_bitscore", default_b_para))
            else:
                delta_whole = 0.0
                delta_min_ex = 0.0
                dup_vs_spec = 0.0
                is_tandem = 0.0
                has_diamond_hits = False
                ex_deltas = np.zeros(n_ex, dtype=np.float32)
                has_nontarget_arr = None
                nontarget_bs_arr = None
                B_paralog = 0.0

            ex_nt_id_arr = rec.get("exon_nt_identity")
            ex_aa_id_arr = rec.get("exon_aa_identity")

            pol = assign_confidence_tier(
                p_trans=p_t,
                p_exons=p_ex,
                delta_paralog_whole=delta_whole,
                delta_paralog_exons=ex_deltas,
                is_tandem_caution=is_tandem,
            )

            # Layer 2: Chimera exon check (never mask exons with >=85% aligned nt/aa identity)
            mask_exons: List[int] = []
            if p_t >= 0.25 and n_ex >= 2:
                for ex_i in range(n_ex):
                    nt_id = float(ex_nt_id_arr[ex_i]) if (ex_nt_id_arr is not None and ex_i < len(ex_nt_id_arr)) else 0.0
                    aa_id = float(ex_aa_id_arr[ex_i]) if (ex_aa_id_arr is not None and ex_i < len(ex_aa_id_arr)) else 0.0
                    if max(nt_id, aa_id) >= 0.85:
                        continue
                    pe = float(p_ex[ex_i])
                    flank_vals = [float(p_ex[j]) for j in (ex_i - 1, ex_i + 1) if 0 <= j < n_ex]
                    flank_med = float(np.median(flank_vals)) if flank_vals else 0.0
                    cond_neural = pe < 0.25 and flank_med >= 0.75
                    if self.model_mode == "orthology":
                        if has_nontarget_arr is not None and nontarget_bs_arr is not None:
                            cond_dmnd = (
                                pe < 0.65
                                and bool(has_nontarget_arr[ex_i])
                                and float(nontarget_bs_arr[ex_i]) >= 50.0
                                and float(ex_deltas[ex_i]) < -0.15
                            )
                        else:
                            cond_dmnd = pe < 0.65 and float(ex_deltas[ex_i]) < -0.15
                    else:
                        cond_dmnd = False
                    cond_short_frag = n_ex <= 4 and pe < 0.20
                    if cond_neural or cond_dmnd or cond_short_frag:
                        mask_exons.append(ex_i + 1)
                max_mask = (n_ex - 1) if n_ex <= 4 else max(2, n_ex // 3)
                if not (1 <= len(mask_exons) <= max_mask):
                    mask_exons = []

            is_layer13_reject = (p_t < 0.25) or (has_diamond_hits and B_paralog >= 50.0 and delta_whole < -0.15)
            if is_layer13_reject:
                rejected_species.add(sp)

            pre_records.append({
                "rec": rec,
                "sp": sp,
                "p_t": p_t,
                "p_ex": p_ex,
                "delta_whole": delta_whole,
                "delta_min_ex": delta_min_ex,
                "dup_vs_spec": dup_vs_spec,
                "is_tandem": is_tandem,
                "has_diamond_hits": has_diamond_hits,
                "B_paralog": B_paralog,
                "pol": pol,
                "mask_exons": mask_exons,
            })

        # Pass 2: Layer 4 on pruned species (confirmed REJECT_PARALOG decoys excluded)
        if tree_nwk_str and aligned_cds_by_species:
            pruned_cds = {sp: seq for sp, seq in aligned_cds_by_species.items() if sp not in rejected_species}
            sister_flags = compute_sister_ds_flags(tree_nwk_str, pruned_cds)
        else:
            sister_flags = {}

        # Pass 3: Final action assignment
        audit_rows: List[Dict[str, Any]] = []
        for item in pre_records:
            rec = item["rec"]
            sp = item["sp"]
            sis_info = sister_flags.get(sp, {})
            sis_flag = bool(sis_info.get("flag", False))

            action, reason = decide_gate_action(
                p_t=item["p_t"],
                has_diamond_hits=item["has_diamond_hits"],
                B_paralog=item["B_paralog"],
                delta_whole=item["delta_whole"],
                dup_vs_spec=item["dup_vs_spec"],
                is_tandem=item["is_tandem"],
                mask_exons=item["mask_exons"],
                sis_flag=sis_flag,
                sis_info=sis_info,
                active_mode=active_mode,
            )

            audit_rows.append(
                {
                    "gene_model_id": rec["gene_model_id"],
                    "transcript_id": rec["transcript_id"],
                    "species": sp,
                    "p_transcript": round(item["p_t"], 5),
                    "tier": item["pol"]["tier"],
                    "d_k2p": round(float(rec["d_k2p"]), 4),
                    "d_aa": round(float(rec["d_aa"]), 4),
                    "delta_paralog_whole": round(item["delta_whole"], 4),
                    "delta_paralog_min_exon": round(item["delta_min_ex"], 4),
                    "dup_vs_spec_ratio": round(item["dup_vs_spec"], 4),
                    "best_paralog_bitscore": round(item["B_paralog"], 1),
                    "is_tandem_family_caution": int(item["is_tandem"]),
                    "min_exon_p": round(float(np.min(item["p_ex"])), 4),
                    "mask_exons": ",".join(map(str, item["mask_exons"])),
                    "sister_ds_ratio": sis_info.get("ds_ratio", ""),
                    "mode": "strict" if active_mode == "strict_relax" else "balanced",
                    "action": action,
                    "reason": reason,
                }
            )

        return audit_rows


def write_orthology_audit_tsv(rows: List[Dict[str, Any]], out_tsv: Path) -> None:
    if not rows:
        return
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with out_tsv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
