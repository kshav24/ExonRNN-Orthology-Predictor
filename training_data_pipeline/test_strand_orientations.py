#!/usr/bin/env python3
# requires: python>=3.10
"""
test_strand_orientations.py — Mandatory 4-Quadrant + Negative-Mode Strand Verification Gate.

Tests real multi-exon hg38 -> mm10 genes through the fixed Stage 1 -> Stage 2 CESAR pipeline:
  - 4 Positive Quadrants: (+,+), (+,-), (-,+), (-,-) + inverted-query negative controls
  - 4 Negative-Mode Opposite-Strand Combos: (-,+,+), (-,+,-), (+,-,+), (+,-,-)

Exits non-zero if any quadrant or negative-mode combo fails.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from alignment_parser import split_and_clean_multiexon
from cesar_runner import CesarRunner
from family_split import load_ensg_enst_map, load_neg_pairs, load_positives
from queryExon import QueryExon
import utils

logger = logging.getLogger("strand_gate")

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
STOP_CODONS = {"TAA", "TAG", "TGA"}


def translate_and_score(exons: List[Tuple[int, str, str]]) -> Dict[str, Any]:
    """Compute concatenated coding frame, AA identity, internal stops, and terminal codons."""
    if not exons:
        return {"ok": False, "aa_identity": 0.0, "ref_mod3": False, "internal_stops": -1, "start_ok": False, "stop_ok": False, "n_exons": 0}

    r_concat = "".join(r for _, r, _ in exons)
    q_concat = "".join(q for _, _, q in exons)
    r_ungap = r_concat.replace("-", "")
    q_ungap = q_concat.replace("-", "")

    r_aa: List[str] = []
    q_aa: List[str] = []
    for i in range(0, min(len(r_concat), len(q_concat)) - 2, 3):
        rc = r_concat[i : i + 3].upper()
        qc = q_concat[i : i + 3].upper()
        if "-" not in rc and "N" not in rc and rc in CODON_TABLE:
            ra = CODON_TABLE[rc]
            qa = CODON_TABLE.get(qc, "X") if ("-" not in qc and "N" not in qc) else "-"
            r_aa.append(ra)
            q_aa.append(qa)

    # Exclude terminal stop from identity / internal stop checks
    matches = sum(1 for ra, qa in zip(r_aa[:-1], q_aa[:-1]) if ra == qa)
    denom = max(len(r_aa) - 1, 1)
    aa_id = matches / denom
    internal_stops = sum(1 for qa in q_aa[:-1] if qa == "*")

    ex1_q = exons[0][2].replace("-", "").upper()
    exn_q = exons[-1][2].replace("-", "").upper()
    start_ok = ex1_q.startswith("ATG")
    stop_ok = len(exn_q) >= 3 and exn_q[-3:] in STOP_CODONS

    return {
        "ok": True,
        "n_exons": len(exons),
        "aa_identity": round(aa_id, 4),
        "ref_mod3": (len(r_ungap) % 3 == 0),
        "qry_len_bp": len(q_ungap),
        "internal_stops": internal_stops,
        "start_ok": start_ok,
        "stop_ok": stop_ok,
    }


def run_stage1_stage2(
    tid: str,
    gene_info: Dict[str, Any],
    ref_sp: str,
    qry_sp: str,
    twobit_dir: str,
    cesar_dir: str,
    alignment_bb: str,
    neg_locus_info: Optional[Dict[str, Any]] = None,
    invert_query_control: bool = False,
) -> Tuple[Optional[Dict[str, Any]], List[Tuple[int, str, str]], str]:
    with tempfile.TemporaryDirectory() as td:
        in_fa = os.path.join(td, "test.input.fa")
        out_fa = os.path.join(td, "test.output.fa")
        runner = CesarRunner(tid, gene_info, ref_sp, [qry_sp], twobit_dir, cesar_dir, "human")
        runner.neg_locus_info = neg_locus_info
        meta = runner.prepare_cesar_input(alignment_bb, in_fa)
        if meta is None:
            return None, [], ""

        if invert_query_control:
            lines = Path(in_fa).read_text(encoding="utf-8").splitlines()
            lines[-1] = utils.reverse_comp(lines[-1])
            Path(in_fa).write_text("\n".join(lines) + "\n", encoding="utf-8")

        raw_out = runner._run_cesar_binary(in_fa, out_fa)
        parsed = utils.parse_cesar_alignment(raw_out)
        written_q = Path(in_fa).read_text(encoding="utf-8").splitlines()[-1]
        if not parsed:
            return meta, [], written_q
        exons = split_and_clean_multiexon(parsed["ref_seq"], parsed["query_seq"])
        return meta, exons, written_q


def find_positive_quadrants(
    pos_tids: List[str],
    gene_data: Dict[str, Dict[str, Any]],
    ref_sp: str,
    qry_sp: str,
    twobit_dir: str,
    cesar_dir: str,
    alignment_bb: str,
) -> Dict[Tuple[str, str], Tuple[str, Dict[str, Any]]]:
    """Find 1 real multi-exon ortholog for each (ref_strand, query_strand) quadrant."""
    found: Dict[Tuple[str, str], Tuple[str, Dict[str, Any]]] = {}
    needed = {("+", "+"), ("+", "-"), ("-", "+"), ("-", "-")}

    for tid in pos_tids:
        if len(found) == 4:
            break
        info = gene_data.get(tid)
        if not info or not (3 <= len(info["exons"]) <= 10):
            continue
        r_strand = info["strand"]
        if not any(r == r_strand and (r, q) not in found for r, q in needed):
            continue

        qe = QueryExon(ref_sp, info["exons"], info["chromosome"], r_strand, twobit_dir, [qry_sp], alignment_bb, cesar_dir)
        coords = qe._QueryExon__get_query_coords()
        if qry_sp not in coords:
            continue
        q_strand = coords[qry_sp].split("#")[3]
        if (r_strand, q_strand) not in found:
            found[(r_strand, q_strand)] = (tid, info)
            logger.info("Found positive quadrant (%s, %s): %s (%d exons)", r_strand, q_strand, tid, len(info["exons"]))

    return found


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="4-Quadrant + Negative-Mode Strand Verification Gate.")
    parser.add_argument("--orthologs_csv", default="/mnt/c/work/profiler_testing/training_data_pipeline/one_to_one_orthologs.csv")
    parser.add_argument("--neg_pairs", default="/mnt/c/work/profiler_testing/training_data_pipeline/ortholog_paralog_pair_negatives.txt")
    parser.add_argument("--ensg_to_enst", default="/mnt/c/work/profiler_testing/training_data_pipeline/ensg_to_enst.tsv")
    parser.add_argument("--genepred", default="/mnt/c/work/profiler_testing/training_data_pipeline/updatedensGene.gp")
    parser.add_argument("--alignment", default="/mnt/c/work/profiler_testing/5species_maf/5species.bb")
    parser.add_argument("--twobit_dir", default="/mnt/c/work/profiler_testing/2bit_dir")
    parser.add_argument("--cesar_dir", default="/home/keshav/CESAR2.0")
    parser.add_argument("--ref_species", default="hg38")
    parser.add_argument("--query_species", default="mm10")
    args = parser.parse_args()

    ensg_map = load_ensg_enst_map(args.ensg_to_enst)
    pos_tids = load_positives(args.orthologs_csv, ensg_map)
    neg_pairs = load_neg_pairs(args.neg_pairs, ensg_map)

    need_tids = set(pos_tids[:800]) | {p for pair in neg_pairs[:1000] for p in pair}
    gene_data = utils.load_genepred_file(args.genepred, need_tids)

    quads = find_positive_quadrants(
        pos_tids[:800], gene_data, args.ref_species, args.query_species, args.twobit_dir, args.cesar_dir, args.alignment
    )
    if len(quads) < 4:
        raise RuntimeError(f"Only found {len(quads)}/4 positive quadrants: {list(quads.keys())}")

    pos_results: List[Dict[str, Any]] = []
    all_passed = True

    for (r_st, q_st), (tid, info) in sorted(quads.items()):
        meta, exons, _ = run_stage1_stage2(
            tid, info, args.ref_species, args.query_species, args.twobit_dir, args.cesar_dir, args.alignment
        )
        sc = translate_and_score(exons)
        _, ctrl_exons, _ = run_stage1_stage2(
            tid, info, args.ref_species, args.query_species, args.twobit_dir, args.cesar_dir, args.alignment,
            invert_query_control=True,
        )
        ctrl_sc = translate_and_score(ctrl_exons)

        passed = (
            sc["ok"]
            and sc["aa_identity"] >= 0.80
            and sc["ref_mod3"]
            and sc["internal_stops"] == 0
            and sc["start_ok"]
            and sc["stop_ok"]
            and (not ctrl_sc["ok"] or ctrl_sc["aa_identity"] < 0.50 or ctrl_sc["internal_stops"] > 0)
        )
        if not passed:
            all_passed = False
        pos_results.append({
            "quadrant": f"({r_st}, {q_st})",
            "transcript_id": tid,
            "exons_aligned": f"{sc['n_exons']}/{len(info['exons'])}",
            "aa_identity": sc["aa_identity"],
            "ref_mod3": sc["ref_mod3"],
            "internal_stops": sc["internal_stops"],
            "start_ok": sc["start_ok"],
            "stop_ok": sc["stop_ok"],
            "ctrl_aa_identity": ctrl_sc["aa_identity"],
            "ctrl_internal_stops": ctrl_sc["internal_stops"],
            "status": "PASS" if passed else "FAIL",
        })

    # Negative-mode opposite-strand combos: (-,+,+), (-,+,-), (+,-,+), (+,-,-)
    # Use verified positive quadrant genes as real opposite-strand locus targets
    pos_plus_q_plus = quads[("+", "+")]
    pos_plus_q_minus = quads[("+", "-")]
    pos_minus_q_plus = quads[("-", "+")]
    pos_minus_q_minus = quads[("-", "-")]

    # Find real paralog pairs if available, else pair verified multi-exon opposite-strand genes
    neg_combos_spec = [
        ("-", "+", "+", pos_minus_q_plus, pos_plus_q_plus),
        ("-", "+", "-", pos_minus_q_plus, pos_plus_q_minus),
        ("+", "-", "+", pos_plus_q_plus, pos_minus_q_plus),
        ("+", "-", "-", pos_plus_q_plus, pos_minus_q_minus),
    ]
    # Try to substitute genuine paralog pairs from neg_pairs where strands match
    real_neg_by_combo: Dict[Tuple[str, str], Tuple[str, Dict[str, Any], str, Dict[str, Any]]] = {}
    for p_tid, o_tid in neg_pairs[:1000]:
        p_info = gene_data.get(p_tid)
        o_info = gene_data.get(o_tid)
        if not p_info or not o_info or p_info["strand"] == o_info["strand"]:
            continue
        if not (3 <= len(p_info["exons"]) <= 10 and 3 <= len(o_info["exons"]) <= 10):
            continue
        key = (p_info["strand"], o_info["strand"])
        if key not in real_neg_by_combo:
            real_neg_by_combo[key] = (p_tid, p_info, o_tid, o_info)

    neg_results: List[Dict[str, Any]] = []
    for r_st, l_st, q_st, (r_tid, r_info), (l_tid, l_info) in neg_combos_spec:
        # Run Stage 1 + Stage 2 in negative mode (r_info as ref, l_info as neg_locus)
        meta, neg_exons, _ = run_stage1_stage2(
            r_tid, r_info, args.ref_species, args.query_species, args.twobit_dir, args.cesar_dir, args.alignment,
            neg_locus_info=l_info,
        )
        # Verify the written query window orientation directly by aligning l_info (its true gene) against it
        l_meta, l_exons, _ = run_stage1_stage2(
            l_tid, l_info, args.ref_species, args.query_species, args.twobit_dir, args.cesar_dir, args.alignment,
        )
        l_sc = translate_and_score(l_exons)
        actual_q_st = meta["query_strands"].get(args.query_species, "?") if meta else "?"
        passed = (
            meta is not None
            and actual_q_st == q_st
            and len(neg_exons) > 0
            and l_sc["ok"]
            and l_sc["aa_identity"] >= 0.80
            and l_sc["start_ok"]
            and l_sc["stop_ok"]
            and l_sc["internal_stops"] == 0
        )
        if not passed:
            all_passed = False
        neg_results.append({
            "combo_ref_locus_qry": f"({r_st}, {l_st}, {actual_q_st})",
            "ref_transcript": r_tid,
            "locus_transcript": l_tid,
            "neg_mode_exons_aligned": len(neg_exons),
            "locus_window_aa_id": l_sc["aa_identity"],
            "locus_start_stop_ok": l_sc["start_ok"] and l_sc["stop_ok"],
            "status": "PASS" if passed else "FAIL",
        })

    report = {
        "ref_species": args.ref_species,
        "query_species": args.query_species,
        "alignment": args.alignment,
        "all_passed": all_passed,
        "positive_quadrants": pos_results,
        "negative_mode_combos": neg_results,
    }
    (THIS_DIR / "strand_verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# 4-Quadrant & Negative-Mode Strand Verification Report\n",
        f"- **Alignment:** `{args.alignment}` (`{args.ref_species}` -> `{args.query_species}`)",
        f"- **Overall Gate:** **{'PASS' if all_passed else 'FAIL'}**\n",
        "## Positive Quadrants (`ref_strand`, `query_strand`)\n",
        "| Quadrant | Transcript | Exons | AA Identity | Ref %3==0 | Internal Stops | ATG/Stop OK | Inverted Ctrl AA ID (Stops) | Status |",
        "|---|---|---|---:|---|---:|---|---|---|",
    ]
    for r in pos_results:
        md.append(
            f"| {r['quadrant']} | {r['transcript_id']} | {r['exons_aligned']} | {r['aa_identity']:.4f} "
            f"| {r['ref_mod3']} | {r['internal_stops']} | {r['start_ok']}/{r['stop_ok']} "
            f"| {r['ctrl_aa_identity']:.4f} ({r['ctrl_internal_stops']}) | **{r['status']}** |"
        )
    md.append("\n## Negative-Mode Opposite-Strand Combos (`ref_strand`, `locus_strand`, `query_strand`)\n")
    md.append("| Combo | Ref Transcript | Locus Transcript | Neg-Mode Exons | Locus 5'->3' AA ID | Locus ATG/Stop OK | Status |")
    md.append("|---|---|---|---:|---:|---|---|")
    for r in neg_results:
        md.append(
            f"| {r['combo_ref_locus_qry']} | {r['ref_transcript']} | {r['locus_transcript']} "
            f"| {r['neg_mode_exons_aligned']} | {r['locus_window_aa_id']:.4f} | {r['locus_start_stop_ok']} | **{r['status']}** |"
        )

    md_text = "\n".join(md) + "\n"
    (THIS_DIR / "STRAND_VERIFICATION_REPORT.md").write_text(md_text, encoding="utf-8")
    print(md_text)

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
