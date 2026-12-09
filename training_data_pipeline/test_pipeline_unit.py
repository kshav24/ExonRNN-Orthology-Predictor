#!/usr/bin/env python3
# requires: python>=3.10
"""
test_pipeline_unit.py — Comprehensive unit tests for all Phase 1 bug fixes.
"""

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import alignment_parser
import cesar_runner
import clean_raw_dataset
import family_split
import generate_training_data
import queryExon
import refExon
import utils


class TestRefExonFixes(unittest.TestCase):
    def test_1bp_micro_exon_formatting_conserves_bases(self):
        # 3-exon gene: exon 0 = 4 bp (cum=4, p5=0, p3=1),
        # exon 1 = 1 bp (cum=5, p5=2, p3=2 -> p5+p3=4 > 1!),
        # exon 2 = 4 bp (cum=9, p5=1, p3=0)
        re_obj = refExon.ReferenceExon(["10-14", "20-21", "30-34"], "chr1", "+", "dummy.2bit")
        re_obj._exon_pads = {"exon_0": (2, 2), "exon_1": (2, 2), "exon_2": (2, 2)}
        raw_seqs = {"exon_0": "agATGGat", "exon_1": "agCgt", "exon_2": "agATGAgt"}
        phases = re_obj._get_exon_phases()
        self.assertEqual(phases, ["0-1", "2-2", "1-0"])
        formatted = re_obj._format_multi_exon(raw_seqs, phases)
        self.assertEqual(formatted["exon_0"], "|ATG|g")
        # 1 bp micro-exon must NOT duplicate 'C'
        self.assertEqual(formatted["exon_1"], "c")
        self.assertEqual(formatted["exon_1"].replace("|", "").upper(), "C")
        self.assertEqual(formatted["exon_2"], "a|TGA|")

    def test_soft_masked_u12_splice_sites_uppercased(self):
        re_obj = refExon.ReferenceExon(["100-110", "200-210"], "chr1", "+", "dummy.2bit")
        re_obj._exon_pads = {"exon_0": (2, 2), "exon_1": (2, 2)}
        ss = re_obj._extract_splice_sites({"exon_0": "agATGCCCGGGat", "exon_1": "acAAAGGGTTTgt"})
        self.assertEqual(ss["donor"]["exon_0"], "AT")
        self.assertEqual(ss["acc"]["exon_1"], "AC")

    def test_coord0_boundary_clip_preserves_coding_bases(self):
        # Exon starting at 0: pad_left=0, pad_right=2 -> must NOT slice off first 2 coding bases
        re_obj = refExon.ReferenceExon(["0-9"], "chr1", "+", "dummy.2bit")
        re_obj._exon_pads = {"exon_0": (0, 2)}
        formatted = re_obj._format_multi_exon({"exon_0": "ATGGCCTAAgt"}, ["0-0"])
        self.assertEqual(formatted["exon_0"], "|ATGGCCTAA|")

    def test_minus_strand_biological_ordering_no_double_flip(self):
        re_obj = refExon.ReferenceExon(["100-110", "300-310", "200-210"], "chr1", "-", "dummy.2bit")
        self.assertEqual(re_obj.exons_list, ["300-310", "200-210", "100-110"])


class TestAlignmentParserFixes(unittest.TestCase):
    def test_strip_phase_with_leading_gap_before_lowercase(self):
        r, q = alignment_parser._strip_phase("--aATGGCCt-", "--cATGGC---")
        self.assertEqual(r, "ATGGCC")
        self.assertEqual(q, "ATGGC-")

    def test_strip_phase_preserves_pure_codon_deletion_without_lowercase(self):
        r, q = alignment_parser._strip_phase("---ATGGCC", "---ATGGCC")
        self.assertEqual(r, "---ATGGCC")
        self.assertEqual(q, "---ATGGCC")

    def test_split_preserves_true_exon_number_when_microexon_empties(self):
        # Exon 1 = ATG, Exon 2 = a (strips to empty), Exon 3 = TGA
        res = alignment_parser.split_and_clean_multiexon("ATG a TGA", "ATG c TGA")
        self.assertEqual(res, [(1, "ATG", "ATG"), (3, "TGA", "TGA")])


class TestQueryExonFixes(unittest.TestCase):
    def test_qc1_strict_majority(self):
        qe = queryExon.QueryExon("hg38", ["10-20", "30-40", "50-60", "70-80"], "chr1", "+", ".", ["mm10"], "x.bb")
        # Mock per-exon MAF extraction: 2/4 exons on chr1, 2 missing -> 2 <= 4//2 must fail
        with patch.object(qe, "_QueryExon__parse_maf_exon", side_effect=[
            {"mm10": (10, 20, "+", "chr1")},
            {"mm10": (30, 40, "+", "chr1")},
            {},
            {},
        ]), patch.object(qe, "_parse_elines", return_value={}), \
             patch("utils.run_subprocess", return_value=None):
            coords = qe._QueryExon__get_query_coords()
        self.assertEqual(coords, {})
        self.assertEqual(qe.last_qc_status["mm10"], "NO_DOMINANT_CHROM")

    def test_qc2_no_fake_terminal_deletions(self):
        qe = queryExon.QueryExon("hg38", ["10-20", "30-40", "50-60"], "chr1", "+", ".", ["mm10"], "x.bb")
        # Exon 0 missing (no s-line, no e-line), exons 1 & 2 present -> TERMINAL_UNANCHORED
        with patch.object(qe, "_QueryExon__parse_maf_exon", side_effect=[
            {},
            {"mm10": (30, 40, "+", "chr1")},
            {"mm10": (50, 60, "+", "chr1")},
        ]), patch.object(qe, "_parse_elines", return_value={}), \
             patch("utils.run_subprocess", return_value=None):
            coords = qe._QueryExon__get_query_coords()
        self.assertEqual(coords, {})
        self.assertEqual(qe.last_qc_status["mm10"], "TERMINAL_UNANCHORED")

    def test_qc4_strand_order_mismatch_rejected(self):
        qe = queryExon.QueryExon("hg38", ["10-20", "30-40", "50-60"], "chr1", "+", ".", ["mm10"], "x.bb")
        # query_strand == '-' but coords are ascending -> NON_COLINEAR_STRAND_MISMATCH
        with patch.object(qe, "_QueryExon__parse_maf_exon", side_effect=[
            {"mm10": (10, 20, "-", "chr1")},
            {"mm10": (30, 40, "-", "chr1")},
            {"mm10": (50, 60, "-", "chr1")},
        ]), patch.object(qe, "_parse_elines", return_value={}), \
             patch("utils.run_subprocess", return_value=None):
            coords = qe._QueryExon__get_query_coords()
        self.assertEqual(coords, {})
        self.assertEqual(qe.last_qc_status["mm10"], "NON_COLINEAR_STRAND_MISMATCH")

    def test_parse_maf_exon_filters_chrom_before_strand_check(self):
        qe = queryExon.QueryExon("hg38", ["10-20"], "chr1", "+", ".", ["mm10"], "x.bb")
        with tempfile.NamedTemporaryFile("w", delete=False) as tf:
            tf.write("a\ns mm10.chr2 100 50 + 1000 ACGT\ns mm10.chr2 200 50 + 1000 ACGT\ns mm10.chrUn 10 20 - 500 ACGT\n")
            tmp_path = tf.name
        try:
            res = qe._QueryExon__parse_maf_exon(tmp_path)
            self.assertIn("mm10", res)
            self.assertEqual(res["mm10"], (100, 250, "+", "chr2"))
        finally:
            os.remove(tmp_path)

    def test_extract_window_never_reverse_complements(self):
        qe = queryExon.QueryExon("hg38", ["10-20"], "chr1", "+", "/tmp", ["mm10"], "x.bb")
        with patch.object(qe, "_resolve_2bit_path", return_value=__file__), \
             patch("utils.get_sequence_from_2bit", return_value="ATGAAACCC") as mock_2bit:
            seq = qe._QueryExon__extract_window("mm10", "mm10#200#100#-#chr1")
        mock_2bit.assert_called_once_with(100, 200, "chr1", __file__)
        self.assertEqual(seq, "ATGAAACCC")


class TestCesarRunnerAndUtilsFixes(unittest.TestCase):
    def test_single_flip_contract_all_4_combinations(self):
        runner = cesar_runner.CesarRunner(
            "ENST1", {"chromosome": "chr1", "strand": "+", "exons": ["10-20"]},
            "hg38", ["mm10"], ".", ".", "human"
        )
        raw_seq = "ATGC"
        expected_rc = utils.reverse_comp(raw_seq)
        for target_strand, query_strand, should_flip in [
            ("+", "+", False),
            ("+", "-", True),
            ("-", "+", True),
            ("-", "-", False),
        ]:
            with tempfile.NamedTemporaryFile("w+", delete=False) as tf:
                out_fa = tf.name
            try:
                runner._write_cesar_input(
                    out_fa, {"exon_0": "|ATGC|"},
                    {f"mm10#10#20#{query_strand}#chr1": raw_seq},
                    {"acc": {}, "donor": {}}, 1, target_strand
                )
                content = Path(out_fa).read_text(encoding="utf-8")
                written_q = content.strip().splitlines()[-1]
                self.assertEqual(written_q, expected_rc if should_flip else raw_seq)
            finally:
                os.remove(out_fa)

    def test_no_tmp_write_when_debug_dir_none(self):
        runner = cesar_runner.CesarRunner(
            "ENST1", {"chromosome": "chr1", "strand": "+", "exons": ["10-20"]},
            "hg38", ["mm10"], ".", ".", "human"
        )
        self.assertIsNone(runner._save_debug(__file__, ".input.fa"))

    def test_debug_prefix_neg_fallback_full_coord(self):
        runner = cesar_runner.CesarRunner(
            "ENST_PARA", {"chromosome": "chr1", "strand": "+", "exons": ["10-20"]},
            "hg38", ["mm10"], ".", ".", "human"
        )
        runner.neg_locus_info = {"chromosome": "chr2", "strand": "-", "exons": ["12345-12500"]}
        self.assertEqual(runner._debug_prefix(), "NEG_ENST_PARA_vs_chr2_12345_mm10")

    def test_utils_preserves_trailing_spaces_and_multiline_cesar(self):
        out = utils.run_subprocess([sys.executable, "-c", "print('ATG   ')"], return_output=True)
        self.assertEqual(out, "ATG   ")
        parsed = utils.parse_cesar_alignment("WARNING: test\n>ref\nATG\n   CCC\n>qry\nATG\n---CCC\n")
        self.assertIsNotNone(parsed)
        self.assertEqual(len(parsed["ref_seq"]), len(parsed["query_seq"]))
        self.assertEqual(parsed["ref_seq"], "ATG   CCC")


class TestCleanerAndSplitFixes(unittest.TestCase):
    def test_cleaner_no_chimera_and_zero_row_guard(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_csv = td_p / "raw.csv"
            with raw_csv.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["transcript_id", "exon_number", "species", "ref_seq", "query_seq", "label"])
                w.writeheader()
                # Copy 0 has NNN in exon 1 (dropped), valid exon 2
                w.writerow({"transcript_id": "T1", "exon_number": 1, "species": "mm10", "ref_seq": "ATGGCC", "query_seq": "NNNNNN", "label": 0})
                w.writerow({"transcript_id": "T1", "exon_number": 2, "species": "mm10", "ref_seq": "TTTGGG", "query_seq": "TTTGGG", "label": 0})
                # Copy 1 has valid exon 1 and valid exon 2
                w.writerow({"transcript_id": "T1", "exon_number": 1, "species": "mm10", "ref_seq": "ATGGCC", "query_seq": "ATGCCC", "label": 0})
                w.writerow({"transcript_id": "T1", "exon_number": 2, "species": "mm10", "ref_seq": "TTTAAA", "query_seq": "TTTAAA", "label": 0})
                # Biological deletion preserved
                w.writerow({"transcript_id": "T2", "exon_number": 1, "species": "mm10", "ref_seq": "ATGCCC", "query_seq": "------", "label": 1})
                # 2 bp coding micro-exon dropped
                w.writerow({"transcript_id": "T2", "exon_number": 2, "species": "mm10", "ref_seq": "ATG", "query_seq": "AT-", "label": 1})

            clean_p = td_p / "clean.csv"
            del_p = td_p / "del.csv"
            sum_p = td_p / "sum.txt"
            res = clean_raw_dataset.clean_file(raw_csv, clean_p, del_p, sum_p)
            self.assertEqual(res["deletions_preserved"], 1)
            with clean_p.open() as fh:
                kept = list(csv.DictReader(fh))
            # T1_mm10_para_0 should only have exon 2 (TTTGGG); T1_mm10_para_1 has exons 1 & 2
            t1_0 = [r for r in kept if r["gene_model_id"] == "T1_mm10_para_0"]
            t1_1 = [r for r in kept if r["gene_model_id"] == "T1_mm10_para_1"]
            self.assertEqual([int(r["exon_number"]) for r in t1_0], [2])
            self.assertEqual([int(r["exon_number"]) for r in t1_1], [1, 2])
            self.assertIn("micro_exon_coding_len_2bp", sum_p.read_text())

            # Zero-row guard
            empty_csv = td_p / "empty.csv"
            empty_csv.write_text("transcript_id,exon_number,species,ref_seq,query_seq,label\n")
            res_empty = clean_raw_dataset.clean_file(empty_csv, td_p / "ec.csv", td_p / "ed.csv", td_p / "es.txt")
            self.assertEqual(res_empty["total_rows"], 0)

    def test_multicopy_negative_dedup_and_family_disjoint_split(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "raw.csv"
            with p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=generate_training_data.RAW_FIELDS)
                w.writeheader()
                for qloc in ("ORTH1", "ORTH2"):
                    w.writerow({
                        "gene_model_id": generate_training_data.make_gene_model_id("PARA1", "mm10", 0, qloc),
                        "transcript_id": "PARA1", "query_locus_id": qloc, "exon_number": 1,
                        "species": "mm10", "ref_seq": "ATG", "query_seq": "ATG", "label": 0,
                    })
            n = generate_training_data.deduplicate_raw_csv(str(p))
            self.assertEqual(n, 2)

        tr_p, te_p, tr_n, te_n = family_split.split_by_connected_family(
            ["P1", "P2", "P3"], [("P1", "O1"), ("O1", "O2")], test_split=0.33, seed=42
        )
        tr_all = set(tr_p) | {x for pair in tr_n for x in pair}
        te_all = set(te_p) | {x for pair in te_n for x in pair}
        self.assertTrue(tr_all.isdisjoint(te_all))


if __name__ == "__main__":
    unittest.main()
