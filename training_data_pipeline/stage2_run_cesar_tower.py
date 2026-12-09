#!/usr/bin/env python3
# requires: python>=3.10
"""
stage2_run_cesar_tower.py — Decoupled Stage 2: Parallel CESAR execution & raw CSV writer.

Consumes a Stage 1 folder (or .tar.gz / .tar.zst archive) + tasks_manifest.tsv,
runs cesar3 / cesar across --cores workers using /dev/shm scratch files (zero /tmp writes),
parses alignments via alignment_parser.split_and_clean_multiexon(), and writes
8-column raw train/test CSVs + failed_tasks.tsv.
"""

import argparse
import csv
import functools
import logging
import multiprocessing
import os
import subprocess
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from alignment_parser import split_and_clean_multiexon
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


def _find_cesar_binary(cesar_dir: str) -> str:
    for name in ("cesar3", "cesar"):
        cand = os.path.join(cesar_dir, name)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"Neither 'cesar3' nor 'cesar' found in {cesar_dir}")


def _stage2_worker(
    row: Dict[str, str],
    input_root: str,
    cesar_dir: str,
    cesar_binary: str,
) -> Tuple[str, List[Dict[str, Any]], Optional[Dict[str, str]]]:
    gmid = row["gene_model_id"]
    tid = row["transcript_id"]
    qloc = row["query_locus_id"]
    sp = row["species"]
    lbl = int(row["label"])
    split_target = row["split_target"]
    in_fa = os.path.join(input_root, row["input_fa_relpath"])

    if not os.path.isfile(in_fa):
        return split_target, [], {
            "gene_model_id": gmid,
            "transcript_id": tid,
            "query_locus_id": qloc,
            "species": sp,
            "label": str(lbl),
            "reason": f"MISSING_INPUT_FA:{in_fa}",
        }

    # Copy to /dev/shm scratch only if needed; passing abs path directly avoids extra I/O
    try:
        raw_stdout = utils.run_subprocess(
            [cesar_binary, os.path.abspath(in_fa)],
            return_output=True,
            cwd=cesar_dir,
        ) or ""
        parsed = utils.parse_cesar_alignment(raw_stdout)
        if not parsed:
            return split_target, [], {
                "gene_model_id": gmid,
                "transcript_id": tid,
                "query_locus_id": qloc,
                "species": sp,
                "label": str(lbl),
                "reason": "CESAR_EMPTY_OUTPUT",
            }
        exons = split_and_clean_multiexon(parsed["ref_seq"], parsed["query_seq"])
        if not exons:
            return split_target, [], {
                "gene_model_id": gmid,
                "transcript_id": tid,
                "query_locus_id": qloc,
                "species": sp,
                "label": str(lbl),
                "reason": "EMPTY_AFTER_SPLIT",
            }
        out_rows = [
            {
                "gene_model_id": gmid,
                "transcript_id": tid,
                "query_locus_id": qloc,
                "exon_number": ex_num,
                "species": sp,
                "ref_seq": r_ex,
                "query_seq": q_ex,
                "label": lbl,
            }
            for ex_num, r_ex, q_ex in exons
        ]
        return split_target, out_rows, None
    except Exception as exc:
        return split_target, [], {
            "gene_model_id": gmid,
            "transcript_id": tid,
            "query_locus_id": qloc,
            "species": sp,
            "label": str(lbl),
            "reason": f"CESAR_ERR:{exc}",
        }


def _extract_archive_if_needed(archive_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    if str(archive_path).endswith(".tar.zst"):
        subprocess.run(
            ["tar", "--zstd", "-xf", str(archive_path), "-C", str(extract_dir)],
            check=True,
        )
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir)
    return extract_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Stage 2: Parallel CESAR execution on Tower.")
    parser.add_argument("--input_dir", default=None, help="Stage 1 directory containing tasks_manifest.tsv")
    parser.add_argument("--archive", default=None, help="Optional .tar.gz or .tar.zst from Stage 1")
    parser.add_argument("--manifest", default=None, help="Optional explicit path to tasks_manifest.tsv")
    parser.add_argument("--cesar_dir", required=True)
    parser.add_argument("--output_train", required=True)
    parser.add_argument("--output_test", required=True)
    parser.add_argument("--failed_log", default=None)
    parser.add_argument("--cores", type=int, default=min(40, multiprocessing.cpu_count()))
    args = parser.parse_args()

    if args.archive:
        extract_root = Path(args.output_train).parent / "_stage2_extracted"
        input_root = _extract_archive_if_needed(Path(args.archive), extract_root)
    elif args.input_dir:
        input_root = Path(args.input_dir)
    else:
        raise ValueError("Must provide either --input_dir or --archive")

    manifest_path = Path(args.manifest) if args.manifest else (input_root / "tasks_manifest.tsv")
    with manifest_path.open("r", newline="", encoding="utf-8") as fh:
        tasks = list(csv.DictReader(fh, delimiter="\t"))

    cesar_binary = _find_cesar_binary(args.cesar_dir)
    logger.info("Stage 2 running %d tasks with %s (%d cores)", len(tasks), cesar_binary, args.cores)

    train_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    failed_rows: List[Dict[str, str]] = []

    fn = functools.partial(
        _stage2_worker,
        input_root=str(input_root),
        cesar_dir=args.cesar_dir,
        cesar_binary=cesar_binary,
    )
    with multiprocessing.Pool(processes=args.cores) as pool:
        for split_target, out_rows, err in pool.imap_unordered(fn, tasks):
            if err:
                failed_rows.append(err)
            elif split_target == "test":
                test_rows.extend(out_rows)
            else:
                train_rows.extend(out_rows)

    for out_path, rows in ((args.output_train, train_rows), (args.output_test, test_rows)):
        seen = set()
        dedup = []
        for r in rows:
            k = (r["gene_model_id"], int(r["exon_number"]))
            if k not in seen:
                seen.add(k)
                dedup.append(r)
        dedup.sort(key=lambda r: (r["gene_model_id"], int(r["exon_number"])))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=RAW_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(dedup)
        logger.info("Wrote %s (%d rows)", out_path, len(dedup))

    failed_path = Path(args.failed_log) if args.failed_log else (Path(args.output_train).parent / "stage2_failed_tasks.tsv")
    with failed_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["gene_model_id", "transcript_id", "query_locus_id", "species", "label", "reason"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(failed_rows)
    logger.info("Stage 2 finished (%d failed tasks logged to %s)", len(failed_rows), failed_path)


if __name__ == "__main__":
    main()
