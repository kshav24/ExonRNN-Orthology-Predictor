#!/usr/bin/env python3
# requires: torch>=2.0, numpy>=1.24, pandas>=2.0, biopython>=1.81
"""
test_orthology_gate.py — Standalone unit & integration tests for ExonRNN + OrthologyGate.
Runs with zero skipped tests against the bundled models/ and examples/.
"""

import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import exonrnn.features as feat_mod
import exonrnn.orthology_gate as og


class TestOrthologyGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models_dir = REPO_ROOT / "models"
        cls.ckpt_orth = cls.models_dir / "exonrnn_orthology.pth"
        cls.ckpt_seq = cls.models_dir / "exonrnn_sequence_only.pth"
        cls.dmnd_p = cls.models_dir / "human_mane_proteins.dmnd"
        cls.self_p = cls.models_dir / "human_self_paralogs.tsv"

    def _make_base_rec(self, sp: str, n_ex: int = 4):
        return {
            "gene_model_id": f"T1_{sp}",
            "transcript_id": "T1",
            "species": sp,
            "label": 1,
            "X_exon": np.zeros((n_ex, 26), dtype=np.float32),
            "d_k2p": 0.12,
            "d_aa": 0.08,
            "V_macro": np.zeros((n_ex, 4), dtype=np.float32),
            "V_struct_extra": np.array([0.0, 0.0], dtype=np.float32),
            "query_aa": "M" * 40,
            "exon_aa_spans": [(1, 10), (11, 20), (21, 30), (31, 40)][:n_ex],
        }

    def test_checkpoints_load_without_sklearn_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for p in (self.ckpt_orth, self.ckpt_seq):
                ck = torch.load(str(p), map_location="cpu", weights_only=False)
                self.assertIn("imputer_medians", ck["prep"])
                self.assertIn("scaler_mean", ck["prep"])
                self.assertIn("scaler_scale", ck["prep"])
        self.assertEqual(len(caught), 0, f"Unexpected warnings loading checkpoints: {[str(w.message) for w in caught]}")

    def test_layer4_sister_ds_detects_copy_switch(self):
        tree_str = "((spA:0.02,spB:0.02):0.05,(spC:0.03,spD:0.03):0.05);"
        base = "GCTGCCGTAGTCCTGCTC" * 10
        alt_b = "GCAGCGTTGGTGTTGCTG" * 10
        aligned = {"spA": base, "spB": alt_b, "spC": base, "spD": base}
        flags = og.compute_sister_ds_flags(tree_str, aligned, ratio_threshold=3.0, min_ds_obs=0.05)
        self.assertNotIn("spA", flags)
        self.assertIn("spB", flags)
        self.assertNotIn("spC", flags)
        self.assertNotIn("spD", flags)

    def test_gate_actions_all_4_layers(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        n_ex = 4
        recs = [
            self._make_base_rec("sp_pass", n_ex),
            self._make_base_rec("sp_chimera", n_ex),
            self._make_base_rec("sp_para", n_ex),
            self._make_base_rec("sp_tandem", n_ex),
        ]

        def fake_dmnd(rlist, *args, **kwargs):
            rlist[0]["has_diamond_hits"] = True
            rlist[0]["target_bitscore"] = 300.0
            rlist[0]["best_paralog_bitscore"] = 180.0
            rlist[0]["macro_diamond"] = np.array([1.0, 1.0, 0.40, 0.30, 0.10, 0.0], dtype=np.float32)
            rlist[0]["exon_delta_paralog"] = np.full((n_ex, 1), 0.35, dtype=np.float32)
            rlist[0]["exon_has_nontarget_hsp"] = np.zeros(n_ex, dtype=bool)
            rlist[0]["exon_nontarget_best_bs"] = np.zeros(n_ex, dtype=np.float32)

            rlist[1]["has_diamond_hits"] = True
            rlist[1]["target_bitscore"] = 250.0
            rlist[1]["best_paralog_bitscore"] = 85.0
            rlist[1]["macro_diamond"] = np.array([1.0, 1.0, 0.35, -0.20, 0.10, 0.0], dtype=np.float32)
            rlist[1]["exon_delta_paralog"] = np.array([[-0.20], [0.40], [0.40], [0.40]], dtype=np.float32)
            rlist[1]["exon_has_nontarget_hsp"] = np.array([True, False, False, False], dtype=bool)
            rlist[1]["exon_nontarget_best_bs"] = np.array([85.0, 0.0, 0.0, 0.0], dtype=np.float32)

            rlist[2]["has_diamond_hits"] = True
            rlist[2]["target_bitscore"] = 100.0
            rlist[2]["best_paralog_bitscore"] = 120.0
            rlist[2]["macro_diamond"] = np.array([0.5, 0.7, -0.25, -0.30, 0.80, 0.0], dtype=np.float32)
            rlist[2]["exon_delta_paralog"] = np.full((n_ex, 1), -0.25, dtype=np.float32)
            rlist[2]["exon_has_nontarget_hsp"] = np.ones(n_ex, dtype=bool)
            rlist[2]["exon_nontarget_best_bs"] = np.full(n_ex, 120.0, dtype=np.float32)

            rlist[3]["has_diamond_hits"] = True
            rlist[3]["target_bitscore"] = 200.0
            rlist[3]["best_paralog_bitscore"] = 196.0
            rlist[3]["macro_diamond"] = np.array([1.0, 1.0, 0.02, 0.01, 0.98, 1.0], dtype=np.float32)
            rlist[3]["exon_delta_paralog"] = np.full((n_ex, 1), 0.02, dtype=np.float32)
            rlist[3]["exon_has_nontarget_hsp"] = np.zeros(n_ex, dtype=bool)
            rlist[3]["exon_nontarget_best_bs"] = np.zeros(n_ex, dtype=np.float32)

        with patch.object(feat_mod, "compute_diamond_competitive_features", side_effect=fake_dmnd), \
             patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.return_value = (
                torch.tensor([5.0]),
                torch.tensor([[0.0, 4.0, 4.0, 4.0]]),
                torch.tensor([[0.25, 0.25, 0.25, 0.25]]),
                torch.tensor([0.1]),
                torch.tensor([0.9]),
            )
            rows = gate.score_and_gate_records(recs)

        actions = {r["species"]: r["action"] for r in rows}
        self.assertEqual(actions["sp_pass"], "PASS_ORTHOLOG")
        self.assertEqual(actions["sp_chimera"], "MASK_CHIMERIC_EXON")
        self.assertEqual(actions["sp_para"], "REJECT_PARALOG")
        self.assertEqual(actions["sp_tandem"], "HOLD_TANDEM_REVIEW")

    def test_zero_hsp_exon_does_not_trigger_chimera_mask(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        n_ex = 4
        rec = self._make_base_rec("sp_short_exon", n_ex)
        rec["has_diamond_hits"] = True
        rec["macro_diamond"] = np.array([1.0, 1.0, 0.40, -0.20, 0.10, 0.0], dtype=np.float32)
        rec["exon_delta_paralog"] = np.array([[-0.20], [0.40], [0.40], [0.40]], dtype=np.float32)
        rec["exon_has_nontarget_hsp"] = np.zeros(n_ex, dtype=bool)
        rec["exon_nontarget_best_bs"] = np.zeros(n_ex, dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.return_value = (
                torch.tensor([5.0]),
                torch.tensor([[3.0, 4.0, 4.0, 4.0]]),
                torch.tensor([[0.25, 0.25, 0.25, 0.25]]),
                torch.tensor([0.1]),
                torch.tensor([0.9]),
            )
            rows = gate.score_and_gate_records([rec], skip_diamond=True)
        self.assertEqual(rows[0]["action"], "PASS_ORTHOLOG")

    def test_coortholog_guard_holds_instead_of_reject(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        n_ex = 4
        rec = self._make_base_rec("sp_coortholog", n_ex)
        rec["has_diamond_hits"] = True
        rec["target_bitscore"] = 200.0
        rec["best_paralog_bitscore"] = 216.0
        rec["macro_diamond"] = np.array([0.5, 0.96, -0.08, -0.08, 0.98, 0.0], dtype=np.float32)
        rec["exon_delta_paralog"] = np.full((n_ex, 1), -0.05, dtype=np.float32)
        rec["exon_has_nontarget_hsp"] = np.zeros(n_ex, dtype=bool)
        rec["exon_nontarget_best_bs"] = np.zeros(n_ex, dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.return_value = (
                torch.tensor([5.0]),
                torch.tensor([[4.0, 4.0, 4.0, 4.0]]),
                torch.tensor([[0.25, 0.25, 0.25, 0.25]]),
                torch.tensor([0.1]),
                torch.tensor([0.9]),
            )
            rows = gate.score_and_gate_records([rec], skip_diamond=True)
        self.assertEqual(rows[0]["action"], "HOLD_TANDEM_REVIEW")

    def test_ensg_non_mane_isoform_matching(self):
        rec = self._make_base_rec("sp_isoform", n_ex=4)
        rec["transcript_id"] = "ENST_NONMANE.2"
        db_map = {"ENST_MANE": "ENSG_A", "ENST_PARA": "ENSG_B"}
        full_map = {"ENST_NONMANE": "ENSG_A", "ENST_MANE": "ENSG_A", "ENST_PARA": "ENSG_B"}
        self_table = {"ENSG_A": {"best_paralog_bitscore": 60.0, "is_tandem_family_caution": 0.0}}
        fake_hits = {
            rec["gene_model_id"]: {
                "ENST_MANE": [(320.0, 1, 40)],
                "ENST_PARA": [(110.0, 1, 40)],
            }
        }
        with patch.object(feat_mod, "load_enst_to_ensg_map", return_value=(db_map, full_map, {"ENSG_A", "ENSG_B"})), \
             patch.object(feat_mod, "resolve_diamond_bin", return_value="diamond"), \
             patch.object(feat_mod, "_run_diamond_pass", return_value=fake_hits):
            feat_mod.compute_diamond_competitive_features([rec], Path("dummy.dmnd"), self_table, "diamond", n_threads=1)
        self.assertTrue(rec["has_diamond_hits"])
        self.assertAlmostEqual(rec["target_bitscore"], 320.0)
        self.assertAlmostEqual(rec["best_paralog_bitscore"], 110.0)
        self.assertGreater(float(rec["macro_diamond"][2]), 0.60)

    def test_lpin1_high_p_exon_does_not_mask(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        n_ex = 4
        rec = self._make_base_rec("sp_lpin1", n_ex)
        rec["has_diamond_hits"] = True
        rec["target_bitscore"] = 400.0
        rec["best_paralog_bitscore"] = 150.0
        rec["macro_diamond"] = np.array([1.0, 1.0, 0.61, -0.40, 0.25, 0.0], dtype=np.float32)
        rec["exon_delta_paralog"] = np.array([[0.60], [0.60], [0.60], [-0.40]], dtype=np.float32)
        rec["exon_has_nontarget_hsp"] = np.array([False, False, False, True], dtype=bool)
        rec["exon_nontarget_best_bs"] = np.array([0.0, 0.0, 0.0, 85.0], dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.return_value = (
                torch.tensor([2.6]),
                torch.tensor([[2.4, 2.4, 2.4, 2.32]]),
                torch.tensor([[0.25, 0.25, 0.25, 0.25]]),
                torch.tensor([0.1]),
                torch.tensor([0.9]),
            )
            rows = gate.score_and_gate_records([rec], skip_diamond=True)
        self.assertEqual(rows[0]["action"], "PASS_ORTHOLOG")

    def test_short_gene_fragment_masks_low_exon(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        n_ex = 3
        rec = self._make_base_rec("sp_frag3", n_ex)
        rec["has_diamond_hits"] = False
        rec["macro_diamond"] = np.zeros(6, dtype=np.float32)
        rec["exon_delta_paralog"] = np.zeros((n_ex, 1), dtype=np.float32)
        rec["exon_has_nontarget_hsp"] = np.zeros(n_ex, dtype=bool)
        rec["exon_nontarget_best_bs"] = np.zeros(n_ex, dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.return_value = (
                torch.tensor([0.12]),
                torch.tensor([[1.75, 1.40, -1.65]]),
                torch.tensor([[0.33, 0.33, 0.34]]),
                torch.tensor([0.1]),
                torch.tensor([0.9]),
            )
            rows = gate.score_and_gate_records([rec], skip_diamond=True)
        self.assertEqual(rows[0]["action"], "MASK_CHIMERIC_EXON")
        self.assertEqual(rows[0]["mask_exons"], "3")

    def test_strict_vs_balanced_borderline_tier(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu", mode="strict")
        n_ex = 4
        rec_mod = self._make_base_rec("sp_mod", n_ex)
        rec_low = self._make_base_rec("sp_low", n_ex)
        for rec in (rec_mod, rec_low):
            rec["has_diamond_hits"] = False
            rec["macro_diamond"] = np.zeros(6, dtype=np.float32)
            rec["exon_delta_paralog"] = np.zeros((n_ex, 1), dtype=np.float32)
            rec["exon_has_nontarget_hsp"] = np.zeros(n_ex, dtype=bool)
            rec["exon_nontarget_best_bs"] = np.zeros(n_ex, dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.side_effect = [
                (torch.tensor([0.405]), torch.tensor([[1.4, 1.4, 1.4, 1.4]]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
                (torch.tensor([-0.62]), torch.tensor([[1.4, 1.4, 1.4, 1.4]]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
            ]
            rows_sr = gate.score_and_gate_records([rec_mod, rec_low], skip_diamond=True, mode="strict")
        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.side_effect = [
                (torch.tensor([0.405]), torch.tensor([[1.4, 1.4, 1.4, 1.4]]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
                (torch.tensor([-0.62]), torch.tensor([[1.4, 1.4, 1.4, 1.4]]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
            ]
            rows_bal = gate.score_and_gate_records([rec_mod, rec_low], skip_diamond=True, mode="balanced")

        self.assertEqual(rows_sr[0]["action"], "HOLD_BORDERLINE_REVIEW")
        self.assertEqual(rows_bal[0]["action"], "PASS_ORTHOLOG")
        self.assertEqual(rows_sr[1]["action"], "HOLD_BORDERLINE_REVIEW")
        self.assertEqual(rows_bal[1]["action"], "HOLD_BORDERLINE_REVIEW")

    def test_large_negative_delta_overrides_high_dup_vs_spec(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        n_ex = 4
        rec_alox = self._make_base_rec("sp_alox_like", n_ex)
        rec_alox["has_diamond_hits"] = True
        rec_alox["target_bitscore"] = 200.0
        rec_alox["best_paralog_bitscore"] = 600.0
        rec_alox["macro_diamond"] = np.array([0.5, 0.3, -0.68, -0.68, 1.9, 0.0], dtype=np.float32)
        rec_alox["exon_delta_paralog"] = np.full((n_ex, 1), -0.68, dtype=np.float32)
        rec_alox["exon_has_nontarget_hsp"] = np.ones(n_ex, dtype=bool)
        rec_alox["exon_nontarget_best_bs"] = np.full(n_ex, 600.0, dtype=np.float32)

        rec_tie = self._make_base_rec("sp_close_tie", n_ex)
        rec_tie["has_diamond_hits"] = True
        rec_tie["target_bitscore"] = 200.0
        rec_tie["best_paralog_bitscore"] = 200.0
        rec_tie["macro_diamond"] = np.array([0.5, 0.98, -0.02, -0.02, 1.2, 0.0], dtype=np.float32)
        rec_tie["exon_delta_paralog"] = np.full((n_ex, 1), -0.02, dtype=np.float32)
        rec_tie["exon_has_nontarget_hsp"] = np.zeros(n_ex, dtype=bool)
        rec_tie["exon_nontarget_best_bs"] = np.zeros(n_ex, dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.side_effect = [
                (torch.tensor([-0.20]), torch.tensor([[0.0, 0.0, 0.0, 0.0]]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
                (torch.tensor([3.0]), torch.tensor([[3.0, 3.0, 3.0, 3.0]]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
            ]
            rows = gate.score_and_gate_records([rec_alox, rec_tie], skip_diamond=True)

        self.assertEqual(rows[0]["action"], "REJECT_PARALOG")
        self.assertEqual(rows[0]["reason"], "PARALOG_MISPROJECTION")
        self.assertEqual(rows[1]["action"], "HOLD_TANDEM_REVIEW")

    def test_terminal_dash_exon_produces_zero_feature_and_pred_change(self):
        ex1_r = "ATGGCCTCGCTGAAGCGCATTGTGGGCATCTACGTGAAGGAGCTGCAGCAGCTGCTGGAG"
        ex1_q = "ATGGCCTCTCTCAAGCGCATCGTGGGCATCTACGTGAAGGAGCTCCAGCAGCTGCTGGAG"
        ex2_r = "AAGCTGGTGGAGGCCATCAACGACAAGTTCCTGGGCCAGATCCTGAACATGACCGTG"
        ex2_q = "AAGCTGGTGGAGACCATCAACGACAAGTTCCTGGGCCAGATCCTGAACATGACCGTG"
        ex3_r = "ACCTTCGCCGAGCTGGAGCGCATGCTGGAGGACAAGAACCAGCAGCACCTGCTGTGA"
        ex3_q = "ACCTTCGCCGAGCTGGAGCGCATGCTGGAGGACAAGAACCAGCAGCACCTGCTGTGA"

        df_base = pd.DataFrame([
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 1, "species": "bosTau8", "ref_seq": ex1_r, "query_seq": ex1_q, "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 2, "species": "bosTau8", "ref_seq": ex2_r, "query_seq": ex2_q, "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 3, "species": "bosTau8", "ref_seq": ex3_r, "query_seq": ex3_q, "label": 1},
        ])
        df_term = pd.DataFrame([
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 0, "species": "bosTau8", "ref_seq": ex1_r, "query_seq": "-" * len(ex1_r), "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 1, "species": "bosTau8", "ref_seq": ex1_r, "query_seq": ex1_q, "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 2, "species": "bosTau8", "ref_seq": ex2_r, "query_seq": ex2_q, "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 3, "species": "bosTau8", "ref_seq": ex3_r, "query_seq": ex3_q, "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 4, "species": "bosTau8", "ref_seq": ex3_r, "query_seq": "-" * len(ex3_r), "label": 1},
        ])
        df_int = pd.DataFrame([
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 1, "species": "bosTau8", "ref_seq": ex1_r, "query_seq": ex1_q, "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 2, "species": "bosTau8", "ref_seq": ex2_r, "query_seq": "-" * len(ex2_r), "label": 1},
            {"gene_model_id": "M1", "transcript_id": "T1", "exon_number": 3, "species": "bosTau8", "ref_seq": ex3_r, "query_seq": ex3_q, "label": 1},
        ])
        r_base = feat_mod.extract_base_features(df_base, n_workers=1)
        r_term = feat_mod.extract_base_features(df_term, n_workers=1)
        r_int = feat_mod.extract_base_features(df_int, n_workers=1)

        self.assertTrue(np.array_equal(r_base[0]["X_exon"], r_term[0]["X_exon"], equal_nan=True))
        self.assertEqual(r_base[0]["d_k2p"], r_term[0]["d_k2p"])
        self.assertEqual(r_base[0]["d_aa"], r_term[0]["d_aa"])
        self.assertEqual(float(r_int[0]["X_exon"][1, 25]), 1.0)

        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=1, device="cpu")
        for rec in (r_base[0], r_term[0]):
            rec["has_diamond_hits"] = False
            rec["macro_diamond"] = np.zeros(6, dtype=np.float32)
            rec["exon_delta_paralog"] = np.zeros((3, 1), dtype=np.float32)
        p0 = gate.score_and_gate_records(r_base, d_genome_override=0.12, d_aa_genome_override=0.08, skip_diamond=True)[0]["p_transcript"]
        p1 = gate.score_and_gate_records(r_term, d_genome_override=0.12, d_aa_genome_override=0.08, skip_diamond=True)[0]["p_transcript"]
        self.assertEqual(abs(p0 - p1), 0.0)

    def test_pruned_reject_paralog_does_not_flag_clean_sisters(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        tree_str = "(((bosTau8:0.005,HLbosInd1:0.005):0.005,bosMut1:0.01):0.02,bubBub1:0.03);"
        clean_seq = "GCTGCCGTAGTCCTGCTC" * 10
        decoy_seq = "GCAGCGTTGGTGTTGCTG" * 10
        aligned = {"bosTau8": clean_seq, "bosMut1": clean_seq, "bubBub1": clean_seq, "HLbosInd1": decoy_seq}

        recs = [self._make_base_rec(sp, n_ex=4) for sp in ("bosTau8", "bosMut1", "bubBub1", "HLbosInd1")]
        for i, rec in enumerate(recs):
            rec["has_diamond_hits"] = True
            rec["target_bitscore"] = 300.0 if i < 3 else 120.0
            rec["best_paralog_bitscore"] = 100.0 if i < 3 else 250.0
            rec["macro_diamond"] = np.array([1.0, 1.0, 0.50 if i < 3 else -0.45, 0.40 if i < 3 else -0.45, 0.30, 0.0], dtype=np.float32)
            rec["exon_delta_paralog"] = np.full((4, 1), 0.50 if i < 3 else -0.45, dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.side_effect = [
                (torch.tensor([4.0]), torch.tensor([[4.0]*4]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
                (torch.tensor([4.0]), torch.tensor([[4.0]*4]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
                (torch.tensor([4.0]), torch.tensor([[4.0]*4]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.9])),
                (torch.tensor([-2.0]), torch.tensor([[-2.0]*4]), torch.tensor([[0.25]*4]), torch.tensor([0.1]), torch.tensor([0.1])),
            ]
            rows = gate.score_and_gate_records(recs, tree_nwk_str=tree_str, aligned_cds_by_species=aligned, d_genome_override=0.12, d_aa_genome_override=0.08, skip_diamond=True)

        actions = {r["species"]: r["action"] for r in rows}
        self.assertEqual(actions["HLbosInd1"], "REJECT_PARALOG")
        self.assertEqual(actions["bosTau8"], "PASS_ORTHOLOG")
        self.assertEqual(actions["bosMut1"], "PASS_ORTHOLOG")
        self.assertEqual(actions["bubBub1"], "PASS_ORTHOLOG")

    def test_layer4_triangulation_holds_both_when_unresolved(self):
        tree_str = "((spA:0.02,spB:0.02):0.05,(spC:0.03,spD:0.03):0.05);"
        seq_a = "GCTGCCGTAGTCCTGCTC" * 10
        seq_b = "GCAGCGTTGGTGTTGCTG" * 10
        seq_c = "GCCGCAGTGGTACTGCTG" * 10
        aligned = {"spA": seq_a, "spB": seq_b, "spC": seq_c, "spD": seq_c}
        flags = og.compute_sister_ds_flags(tree_str, aligned, ratio_threshold=2.0, min_ds_obs=0.05)
        self.assertIn("spA", flags)
        self.assertIn("spB", flags)

    def test_high_identity_exon_ge_085_never_masked(self):
        gate = og.OrthologyGate(str(self.ckpt_orth), str(self.dmnd_p), str(self.self_p), n_threads=2, device="cpu")
        n_ex = 4
        rec = self._make_base_rec("sp_cldn1_seal", n_ex)
        rec["has_diamond_hits"] = True
        rec["target_bitscore"] = 250.0
        rec["best_paralog_bitscore"] = 116.0
        rec["macro_diamond"] = np.array([1.0, 1.0, 0.22, -1.0, 0.30, 0.0], dtype=np.float32)
        rec["exon_delta_paralog"] = np.array([[0.30], [-1.0], [0.30], [0.30]], dtype=np.float32)
        rec["exon_has_nontarget_hsp"] = np.array([False, True, False, False], dtype=bool)
        rec["exon_nontarget_best_bs"] = np.array([0.0, 116.0, 0.0, 0.0], dtype=np.float32)
        rec["exon_nt_identity"] = np.array([0.92, 0.90, 0.93, 0.96], dtype=np.float32)
        rec["exon_aa_identity"] = np.array([0.94, 0.92, 0.95, 0.97], dtype=np.float32)

        with patch.object(gate.model, "forward") as mock_fwd:
            mock_fwd.return_value = (
                torch.tensor([4.0]),
                torch.tensor([[3.0, 0.4, 3.0, 3.0]]),
                torch.tensor([[0.25]*4]),
                torch.tensor([0.1]),
                torch.tensor([0.9]),
            )
            rows = gate.score_and_gate_records([rec], d_genome_override=0.12, d_aa_genome_override=0.08, skip_diamond=True)
        self.assertEqual(rows[0]["action"], "PASS_ORTHOLOG")

    def test_sequence_only_model_runs_without_diamond(self):
        df = pd.read_csv(REPO_ROOT / "examples" / "sample_aligned_exons.csv")
        recs = feat_mod.extract_base_features(df, n_workers=1)
        gate = og.OrthologyGate(model_mode="sequence_only", device="cpu", mode="balanced")
        rows = gate.score_and_gate_records(recs)
        self.assertEqual(len(rows), 10)
        for r in rows:
            self.assertGreaterEqual(r["p_transcript"], 0.0)
            self.assertLessEqual(r["p_transcript"], 1.0)

    def test_cli_csv_and_fasta_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_csv = td_p / "out_csv.tsv"
            out_fa = td_p / "out_fa.tsv"
            subprocess.run(
                [
                    sys.executable, "-B", str(REPO_ROOT / "predict_orthology.py"),
                    "--input-csv", str(REPO_ROOT / "examples" / "sample_aligned_exons.csv"),
                    "--model", "sequence-only",
                    "--mode", "strict",
                    "--workers", "1",
                    "--output", str(out_csv),
                ],
                check=True, cwd=str(REPO_ROOT),
            )
            subprocess.run(
                [
                    sys.executable, "-B", str(REPO_ROOT / "predict_orthology.py"),
                    "--input-fasta", str(REPO_ROOT / "examples" / "sample_aligned_cds.fa"),
                    "--reference", "hg38",
                    "--transcript", "ENST00000000001",
                    "--use-default-tree",
                    "--model", "sequence-only",
                    "--mode", "balanced",
                    "--workers", "1",
                    "--output", str(out_fa),
                ],
                check=True, cwd=str(REPO_ROOT),
            )
            df_c = pd.read_csv(out_csv, sep="\t")
            df_f = pd.read_csv(out_fa, sep="\t")
            self.assertEqual(len(df_c), 10)
            self.assertEqual(len(df_f), 4)
            self.assertIn("action", df_c.columns)
            self.assertIn("action", df_f.columns)

            if shutil.which("diamond"):
                out_orth = td_p / "out_orth.tsv"
                subprocess.run(
                    [
                        sys.executable, "-B", str(REPO_ROOT / "predict_orthology.py"),
                        "--input-csv", str(REPO_ROOT / "examples" / "sample_aligned_exons.csv"),
                        "--model", "orthology",
                        "--mode", "strict",
                        "--workers", "1",
                        "--threads", "2",
                        "--output", str(out_orth),
                    ],
                    check=True, cwd=str(REPO_ROOT),
                )
                df_o = pd.read_csv(out_orth, sep="\t")
                self.assertEqual(len(df_o), 10)


if __name__ == "__main__":
    unittest.main()
