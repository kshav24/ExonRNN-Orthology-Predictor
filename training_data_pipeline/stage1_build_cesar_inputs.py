#!/usr/bin/env python3
# requires: python>=3.10
"""
stage1_build_cesar_inputs.py — Decoupled Stage 1: Build CESAR .input.fa files & manifest.

Runs wherever the MAF .bb and .2bit files live. Writes per-(gene_model_id) .input.fa
files, tasks_manifest.tsv, and failed_tasks.tsv, and optionally packs a .tar.gz or
.tar.zst archive ready to rsync to ssh tower for Stage 2 parallel CESAR execution.
"""

import argparse
import csv
import functools
import logging
import multiprocessing
import os
import random
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

MANIFEST_FIELDS = [
    "gene_model_id",
    "transcript_id",
    "query_locus_id",
    "species",
    "label",
    "ref_strand",
    "locus_strand",
    "query_strand",
    "split_target",
    "input_fa_relpath",
]


def _stage1_worker(task: Tuple, args: argparse.Namespace) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    mode, tid, qloc, label, split_target = task
    need = {tid} if mode == "pos" else {tid, qloc}
    manifest_rows: List[Dict[str, str]] = []
    failed_rows: List[Dict[str, str]] = []

    try:
        gene_data = utils.load_genepred_file(args.genepred, need)
    except Exception as exc:
        failed_rows.append(
            {
                "gene_model_id": f"{tid}_ALL",
                "transcript_id": tid,
                "query_locus_id": qloc,
                "species": "ALL",
                "label": str(label),
                "reason": f"GENEPRED_ERR:{exc}",
            }
        )
        return manifest_rows, failed_rows

    if tid not in gene_data or (mode == "neg" and qloc not in gene_data):
        failed_rows.append(
            {
                "gene_model_id": f"{tid}_ALL",
                "transcript_id": tid,
                "query_locus_id": qloc,
                "species": "ALL",
                "label": str(label),
                "reason": "MISSING_IN_GENEPRED",
            }
        )
        return manifest_rows, failed_rows

    p_info = gene_data[tid]
    neg_locus = None if mode == "pos" else gene_data[qloc]
    tag = "ortho" if label == 1 else "para"

    for sp in args.resolved_species:
        gmid = f"{tid}_{sp}_{tag}_{qloc}"
        rel_fa = f"inputs/{split_target}/{gmid}.input.fa"
        abs_fa = Path(args.work_dir) / rel_fa
        runner = CesarRunner(
            tid,
            p_info,
            args.resolved_reference,
            [sp],
            args.twobit_dir,
            args.cesar_dir,
            clade=args.clade,
        )
        runner.neg_locus_info = neg_locus
        meta = runner.prepare_cesar_input(args.alignment, str(abs_fa))
        if meta is None:
            failed_rows.append(
                {
                    "gene_model_id": gmid,
                    "transcript_id": tid,
                    "query_locus_id": qloc,
                    "species": sp,
                    "label": str(label),
                    "reason": runner.last_qc_status.get(sp, "NO_QUERY_SEQ"),
                }
            )
            continue

        manifest_rows.append(
            {
                "gene_model_id": gmid,
                "transcript_id": tid,
                "query_locus_id": qloc,
                "species": sp,
                "label": str(label),
                "ref_strand": meta["ref_strand"],
                "locus_strand": meta["locus_strand"],
                "query_strand": meta["query_strands"].get(sp, "?"),
                "split_target": split_target,
                "input_fa_relpath": rel_fa,
            }
        )

    return manifest_rows, failed_rows


def pack_archive(work_dir: Path, archive_path: Path) -> None:
    if str(archive_path).endswith(".tar.zst"):
        subprocess.run(
            ["tar", "--zstd", "-cf", str(archive_path), "-C", str(work_dir), "inputs", "tasks_manifest.tsv"],
            check=True,
        )
    else:
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(work_dir / "tasks_manifest.tsv", arcname="tasks_manifest.tsv")
            inputs_dir = work_dir / "inputs"
            if inputs_dir.exists():
                tf.add(inputs_dir, arcname="inputs")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Stage 1: Build CESAR .input.fa files & manifest.")
    parser.add_argument("orthologs_csv")
    parser.add_argument("neg_pairs_file")
    parser.add_argument("ensg_enst_file")
    parser.add_argument("genepred")
    parser.add_argument("alignment")
    parser.add_argument("reference")
    parser.add_argument("twobit_dir")
    parser.add_argument("cesar_dir")
    parser.add_argument("work_dir")
    parser.add_argument("--species", nargs="+", default=["mouse", "cow", "horse", "dog"])
    parser.add_argument("--clade", default="human")
    parser.add_argument("--test_split", type=float, default=0.2)
    parser.add_argument("--positives", type=int, default=2000)
    parser.add_argument("--negatives", type=int, default=2000)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cores", type=int, default=min(15, multiprocessing.cpu_count()))
    parser.add_argument("--pack_archive", default=None, help="Optional .tar.gz or .tar.zst output path")
    args = parser.parse_args()

    random.seed(args.seed)
    work_path = Path(args.work_dir)
    work_path.mkdir(parents=True, exist_ok=True)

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

    tasks: List[Tuple[str, str, str, int, str]] = (
        [("pos", t, t, 1, "train") for t in train_pos]
        + [("pos", t, t, 1, "test") for t in test_pos]
        + [("neg", par, ort, 0, "train") for par, ort in train_neg]
        + [("neg", par, ort, 0, "test") for par, ort in test_neg]
    )

    all_manifest: List[Dict[str, str]] = []
    all_failed: List[Dict[str, str]] = []

    fn = functools.partial(_stage1_worker, args=args)
    with multiprocessing.Pool(processes=args.cores) as pool:
        for m_rows, f_rows in pool.imap_unordered(fn, tasks):
            all_manifest.extend(m_rows)
            all_failed.extend(f_rows)

    all_manifest.sort(key=lambda r: r["gene_model_id"])
    manifest_path = work_path / "tasks_manifest.tsv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_manifest)

    failed_path = work_path / "failed_tasks.tsv"
    with failed_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["gene_model_id", "transcript_id", "query_locus_id", "species", "label", "reason"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(all_failed)

    logger.info("Stage 1 complete: %d tasks ready, %d failed/skipped", len(all_manifest), len(all_failed))
    if args.pack_archive:
        pack_archive(work_path, Path(args.pack_archive))
        logger.info("Packed Stage 1 archive -> %s", args.pack_archive)


if __name__ == "__main__":
    main()
