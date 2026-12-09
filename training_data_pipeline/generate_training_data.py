#!/usr/bin/env python3
# requires: python>=3.10
"""
generate_training_data.py — Fixed end-to-end CESAR raw alignment generator (Phase 1).

Fixes vs legacy generate_training_data.py:
  - Adds query_locus_id and gene_model_id directly to raw CSV schema:
      gene_model_id = f"{transcript}_{sp}_{'ortho' if label==1 else 'para'}_{query_locus_id}"
  - Deduplicates by (gene_model_id, exon_number) — NEVER drops secondary negative pairs.
  - Checkpoint resume tracks completed negatives by (enst_para, enst_orth) pair;
    --resume / --no-resume uses argparse.BooleanOptionalAction.
  - Splits train/test strictly at the connected-family level (zero leakage).
  - Preserves true 1-based reference exon numbers via alignment_parser.
  - Never emits blank rows for failed species (logs to failed_tasks.tsv).
  - Fixes negative metadata bug: num_exons = len(p_info['exons']).
"""

import argparse
import csv
import functools
import logging
import multiprocessing
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from alignment_parser import split_and_clean_multiexon
from assembly_config import resolve_assemblies
from cesar_runner import CesarRunner
from family_split import (
    load_ensg_enst_map,
    load_neg_pairs,
    load_positives,
    split_by_connected_family,
)
import utils

logger = logging.getLogger(__name__)

RAW_FIELDS = [
    "gene_model_id",
    "transcript_id",
    "query_locus_id",
    "exon_number",
    "species",
    "ref_seq",
    "query_seq",
    "label",
]


def make_gene_model_id(transcript_id: str, species: str, label: int, query_locus_id: str) -> str:
    tag = "ortho" if label == 1 else "para"
    return f"{transcript_id}_{species}_{tag}_{query_locus_id}"


def _run_one_species(
    transcript: str,
    gene_info: Dict[str, Any],
    reference: str,
    query_sp: str,
    twobit_dir: str,
    cesar_dir: str,
    alignment: str,
    clade: str,
    neg_locus_info: Optional[Dict[str, Any]] = None,
    debug_dir: Optional[str] = None,
) -> Tuple[Optional[List[Tuple[int, str, str]]], str]:
    runner = CesarRunner(
        transcript,
        gene_info,
        reference,
        [query_sp],
        twobit_dir,
        cesar_dir,
        clade,
        verbose=False,
    )
    runner.neg_locus_info = neg_locus_info
    runner.debug_dir = debug_dir

    result = runner.run_multi_exon(alignment)
    qc_status = runner.last_qc_status.get(query_sp, "CESAR_FAILED")
    if not result:
        return None, qc_status

    exons = split_and_clean_multiexon(result["ref_seq"], result["query_seq"])
    if not exons:
        return None, "EMPTY_AFTER_SPLIT"
    return exons, "OK"


def _worker_task(task: Tuple, args: argparse.Namespace) -> Tuple[str, str, int, Dict[str, Any]]:
    """
    Execute positive or negative task across all target species.
    task = (mode, transcript_id, query_locus_id, label, split_target)
    """
    mode, tid, qloc, label, split_target = task
    need = {tid} if mode == "pos" else {tid, qloc}
    try:
        gene_data = utils.load_genepred_file(args.genepred, need)
    except Exception as exc:
        return split_target, tid, label, {"error": f"GENEPRED_ERR:{exc}", "qloc": qloc, "rows": [], "failed": []}

    if tid not in gene_data or (mode == "neg" and qloc not in gene_data):
        return split_target, tid, label, {"error": "MISSING_IN_GENEPRED", "qloc": qloc, "rows": [], "failed": []}

    p_info = gene_data[tid]
    num_exons = len(p_info["exons"])
    neg_locus = None if mode == "pos" else gene_data[qloc]

    rows: List[Dict[str, Any]] = []
    failed: List[Dict[str, str]] = []

    for sp in args.resolved_species:
        exons, status = _run_one_species(
            tid,
            p_info,
            args.resolved_reference,
            sp,
            args.twobit_dir,
            args.cesar_dir,
            args.alignment,
            args.clade,
            neg_locus_info=neg_locus,
            debug_dir=args.debug_dir,
        )
        gmid = make_gene_model_id(tid, sp, label, qloc)
        if not exons:
            failed.append(
                {
                    "gene_model_id": gmid,
                    "transcript_id": tid,
                    "query_locus_id": qloc,
                    "species": sp,
                    "label": str(label),
                    "reason": status,
                }
            )
            continue

        for ex_num, ref_ex, qry_ex in exons:
            rows.append(
                {
                    "gene_model_id": gmid,
                    "transcript_id": tid,
                    "query_locus_id": qloc,
                    "exon_number": ex_num,
                    "species": sp,
                    "ref_seq": ref_ex,
                    "query_seq": qry_ex,
                    "label": label,
                }
            )

    return split_target, tid, label, {"error": "", "qloc": qloc, "num_exons": num_exons, "rows": rows, "failed": failed}


def load_completed_from_csv(csv_path: str) -> Tuple[Set[str], Set[Tuple[str, str]]]:
    """Load already-completed positive ENSTs and negative (enst_para, enst_orth) pairs."""
    done_pos: Set[str] = set()
    done_neg: Set[Tuple[str, str]] = set()
    if not os.path.isfile(csv_path):
        return done_pos, done_neg
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            tid = r.get("transcript_id", "")
            qloc = r.get("query_locus_id", tid)
            lbl = str(r.get("label", "")).strip()
            if lbl == "1":
                done_pos.add(tid)
            elif lbl == "0":
                done_neg.add((tid, qloc))
    return done_pos, done_neg


def deduplicate_raw_csv(csv_path: str) -> int:
    """Deduplicate raw CSV strictly by (gene_model_id, exon_number), preserving all secondary pairs."""
    if not os.path.isfile(csv_path):
        return 0
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    seen: Set[Tuple[str, int]] = set()
    dedup: List[Dict[str, Any]] = []
    for r in rows:
        key = (r["gene_model_id"], int(r["exon_number"]))
        if key not in seen:
            seen.add(key)
            dedup.append(r)

    dedup.sort(key=lambda r: (r["gene_model_id"], int(r["exon_number"])))
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(dedup)
    return len(dedup)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Generate fixed raw CESAR alignments (Phase 1).")
    parser.add_argument("orthologs_csv")
    parser.add_argument("neg_pairs_file")
    parser.add_argument("ensg_enst_file")
    parser.add_argument("genepred")
    parser.add_argument("alignment")
    parser.add_argument("reference")
    parser.add_argument("twobit_dir")
    parser.add_argument("cesar_dir")
    parser.add_argument("output_train")
    parser.add_argument("output_test")
    parser.add_argument("--species", nargs="+", default=["mouse", "cow", "horse", "dog"])
    parser.add_argument("--clade", default="human")
    parser.add_argument("--test_split", type=float, default=0.2)
    parser.add_argument("--positives", type=int, default=2000)
    parser.add_argument("--negatives", type=int, default=2000)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug_dir", default=None)
    parser.add_argument("--failed_log", default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cores", type=int, default=min(15, multiprocessing.cpu_count()))
    args = parser.parse_args()

    random.seed(args.seed)
    res_map = resolve_assemblies([args.reference] + args.species, args.twobit_dir)
    args.resolved_reference = res_map[args.reference]
    args.resolved_species = [res_map[s] for s in args.species]

    ensg_enst_map = load_ensg_enst_map(args.ensg_enst_file)
    pos_transcripts = load_positives(args.orthologs_csv, ensg_enst_map)
    neg_pairs = load_neg_pairs(args.neg_pairs_file, ensg_enst_map)

    if not args.all:
        pos_transcripts = random.sample(pos_transcripts, min(args.positives, len(pos_transcripts)))
        neg_pairs = random.sample(neg_pairs, min(args.negatives, len(neg_pairs)))

    train_pos, test_pos, train_neg, test_neg = split_by_connected_family(
        pos_transcripts, neg_pairs, test_split=args.test_split, seed=args.seed
    )

    done_pos: Set[str] = set()
    done_neg: Set[Tuple[str, str]] = set()
    if args.resume:
        for p in (args.output_train, args.output_test):
            dp, dn = load_completed_from_csv(p)
            done_pos |= dp
            done_neg |= dn
    else:
        for p in (args.output_train, args.output_test):
            if os.path.exists(p):
                os.remove(p)

    tasks: List[Tuple[str, str, str, int, str]] = []
    for t in train_pos:
        if t not in done_pos:
            tasks.append(("pos", t, t, 1, args.output_train))
    for t in test_pos:
        if t not in done_pos:
            tasks.append(("pos", t, t, 1, args.output_test))
    for par, ort in train_neg:
        if (par, ort) not in done_neg:
            tasks.append(("neg", par, ort, 0, args.output_train))
    for par, ort in test_neg:
        if (par, ort) not in done_neg:
            tasks.append(("neg", par, ort, 0, args.output_test))

    logger.info("Dispatching %d tasks across %d cores", len(tasks), args.cores)
    failed_path = args.failed_log or str(Path(args.output_train).parent / "failed_tasks.tsv")
    failed_rows: List[Dict[str, str]] = []

    fn = functools.partial(_worker_task, args=args)
    with multiprocessing.Pool(processes=args.cores) as pool:
        for split_target, tid, _, res in pool.imap_unordered(fn, tasks):
            if res["rows"]:
                file_exists = os.path.isfile(split_target)
                with open(split_target, "a", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS, lineterminator="\n")
                    if not file_exists:
                        writer.writeheader()
                    writer.writerows(res["rows"])
            if res["failed"]:
                failed_rows.extend(res["failed"])
            elif res["error"]:
                failed_rows.append(
                    {
                        "gene_model_id": f"{tid}_ALL",
                        "transcript_id": tid,
                        "query_locus_id": res.get("qloc", tid),
                        "species": "ALL",
                        "label": "unk",
                        "reason": res["error"],
                    }
                )

    if failed_rows:
        with open(failed_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["gene_model_id", "transcript_id", "query_locus_id", "species", "label", "reason"],
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(failed_rows)

    for p in (args.output_train, args.output_test):
        n_rows = deduplicate_raw_csv(p)
        logger.info("Finalized %s: %d deduplicated exon rows", p, n_rows)


if __name__ == "__main__":
    main()
