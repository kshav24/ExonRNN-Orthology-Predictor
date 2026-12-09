#!/usr/bin/env python3
# requires: python>=3.10
"""
clean_raw_dataset.py — Fixed raw dataset cleaner (Phase 1).

Fixes vs legacy clean_raw_dataset.py:
  - Preserves existing gene_model_id OR assigns gene_model_id BEFORE filtering and
    BEFORE deduplicating (eliminates chimeric Frankengene interleaving).
  - Enforces consistent < 3 bp real coding nucleotide drop rule while preserving
    100% of pure biological exon deletions ('---').
  - Zero-row guard (no ZeroDivisionError on empty inputs or empty kept sets).
  - Logs full descriptive deletion reason strings (never reason.split('_')[0]).
  - Emits exact 7-column curated schema starting with gene_model_id.
"""

import argparse
import csv
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

CURATED_FIELDS = [
    "gene_model_id",
    "transcript_id",
    "exon_number",
    "species",
    "ref_seq",
    "query_seq",
    "label",
]


def evaluate_exon(ref_seq: str, query_seq: str) -> Tuple[bool, str]:
    """Evaluate an individual exon alignment row -> (keep, descriptive_reason)."""
    if ref_seq is None or not str(ref_seq).strip():
        return False, "missing_ref_seq"
    if query_seq is None or not str(query_seq).strip():
        return False, "missing_query_seq"

    r_str = str(ref_seq).strip().upper()
    q_str = str(query_seq).strip().upper()

    if sum(1 for c in r_str if c in "ACGT") == 0:
        return False, "no_real_bases_in_ref"

    # Preserve 100% of biological exon deletions (all dashes)
    if all(c == "-" for c in q_str):
        return True, "pure_biological_deletion"

    # Drop 100% assembly gaps
    if all(c in "N?" for c in q_str):
        return False, "pure_assembly_gap_100pct_N"

    n_count = sum(1 for c in q_str if c in "N?")
    n_frac = n_count / max(len(q_str), 1)
    if n_frac > 0.50:
        return False, f"high_n_content_{n_frac * 100:.1f}pct"

    # Drop micro-exons / fragments with < 3 real coding nucleotides (excluding gaps and Ns)
    real_coding_bp = sum(1 for c in q_str if c not in "-N?")
    if real_coding_bp < 3:
        return False, f"micro_exon_coding_len_{real_coding_bp}bp"

    return True, "valid_informative_alignment"


def _assign_gene_model_ids_pre_filter(rows: List[Dict[str, str]]) -> None:
    """Assign gene_model_id in-place BEFORE any filtering or deduplication."""
    if not rows:
        return
    if all(r.get("gene_model_id", "").strip() for r in rows):
        return

    counters: Dict[Tuple[str, str, str, int], int] = defaultdict(int)
    for r in rows:
        existing = r.get("gene_model_id", "").strip()
        if existing:
            continue
        tid = str(r.get("transcript_id", ""))
        sp = str(r.get("species", ""))
        lbl_raw = str(r.get("label", "")).strip()
        exn = int(r.get("exon_number", 0))
        key = (tid, sp, lbl_raw, exn)
        inst_idx = counters[key]
        counters[key] += 1
        lbl_tag = "ortho" if lbl_raw == "1" else ("para" if lbl_raw == "0" else "unk")
        r["gene_model_id"] = f"{tid}_{sp}_{lbl_tag}_{inst_idx}"


def clean_file(
    in_path: Path,
    out_clean_path: Path,
    out_del_path: Path,
    summary_path: Path,
) -> Dict[str, int]:
    """Clean raw CSV and write 7-column curated CSV, deleted log, and summary."""
    logger.info("Reading %s", in_path)
    with in_path.open("r", newline="", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"{in_path}: missing CSV header")
        rows = list(reader)

    # Step 1: Assign/preserve gene_model_id BEFORE any filtering or deduplication
    _assign_gene_model_ids_pre_filter(rows)

    kept: List[Dict[str, str]] = []
    deleted: List[Dict[str, str]] = []
    reason_counts: Dict[str, int] = defaultdict(int)

    for r in rows:
        is_valid, reason = evaluate_exon(r.get("ref_seq", ""), r.get("query_seq", ""))
        if is_valid:
            kept.append(r)
        else:
            del_row = {col: r.get(col, "") for col in CURATED_FIELDS}
            del_row["deletion_reason"] = reason
            deleted.append(del_row)
            reason_counts[reason] += 1

    # Step 2: Deduplicate exact rows by (gene_model_id, exon_number, ref_seq, query_seq, label)
    seen_kept = set()
    uniq_kept: List[Dict[str, str]] = []
    for r in kept:
        key = (
            r["gene_model_id"],
            int(r.get("exon_number", 0)),
            r.get("ref_seq", ""),
            r.get("query_seq", ""),
            str(r.get("label", "")),
        )
        if key not in seen_kept:
            seen_kept.add(key)
            uniq_kept.append({col: r.get(col, "") for col in CURATED_FIELDS})
        else:
            del_row = {col: r.get(col, "") for col in CURATED_FIELDS}
            del_row["deletion_reason"] = "exact_duplicate_row"
            deleted.append(del_row)
            reason_counts["exact_duplicate_row"] += 1

    uniq_kept.sort(key=lambda r: (r["gene_model_id"], int(r.get("exon_number", 0))))
    deleted.sort(key=lambda r: (r["gene_model_id"], int(r.get("exon_number", 0))))

    out_clean_path.parent.mkdir(parents=True, exist_ok=True)
    with out_clean_path.open("w", newline="", encoding="utf-8") as fclean:
        writer = csv.DictWriter(fclean, fieldnames=CURATED_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(uniq_kept)

    with out_del_path.open("w", newline="", encoding="utf-8") as fdel:
        writer = csv.DictWriter(
            fdel, fieldnames=["deletion_reason"] + CURATED_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(deleted)

    total_rows = len(rows)
    n_kept = len(uniq_kept)
    n_del = len(deleted)
    pct_kept = (100.0 * n_kept / total_rows) if total_rows > 0 else 0.0
    pct_del = (100.0 * n_del / total_rows) if total_rows > 0 else 0.0
    del_kept = sum(1 for r in uniq_kept if all(c == "-" for c in r["query_seq"].strip()))
    pos_kept = sum(1 for r in uniq_kept if str(r["label"]).strip() == "1")
    neg_kept = sum(1 for r in uniq_kept if str(r["label"]).strip() == "0")
    models_kept = len({r["gene_model_id"] for r in uniq_kept})

    with summary_path.open("w", encoding="utf-8") as fsum:
        fsum.write("=== DATASET CLEANING SUMMARY ===\n")
        fsum.write(f"Input File:         {in_path}\n")
        fsum.write(f"Clean Output:       {out_clean_path}\n")
        fsum.write(f"Deleted Noise:      {out_del_path}\n")
        fsum.write(f"Total Input Rows:   {total_rows:,}\n")
        fsum.write(f"Total Kept Rows:    {n_kept:,} ({pct_kept:.2f}%)\n")
        fsum.write(f"Total Dropped Rows: {n_del:,} ({pct_del:.2f}%)\n")
        fsum.write(f"  - Unique Gene Models: {models_kept:,}\n")
        fsum.write(f"  - Positives Kept:     {pos_kept:,} rows\n")
        fsum.write(f"  - Negatives Kept:     {neg_kept:,} rows\n")
        fsum.write(f"  - Bio Deletions (---) Preserved: {del_kept:,}\n")
        fsum.write("\nDropped Reasons:\n")
        for k, v in sorted(reason_counts.items(), key=lambda x: (-x[1], x[0])):
            fsum.write(f"  - {k}: {v:,} rows\n")

    logger.info(
        "Cleaned %s: kept %d/%d rows (%d models, %d deletions preserved), dropped %d",
        in_path.name,
        n_kept,
        total_rows,
        models_kept,
        del_kept,
        n_del,
    )
    return {
        "total_rows": total_rows,
        "kept_rows": n_kept,
        "dropped_rows": n_del,
        "models_kept": models_kept,
        "deletions_preserved": del_kept,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Clean raw comparative genomics alignment CSVs.")
    parser.add_argument("input_csv", type=Path, help="Path to input raw CSV file")
    parser.add_argument("--output", type=Path, default=None, help="Path to output cleaned CSV")
    args = parser.parse_args()

    if not args.input_csv.exists():
        logger.error("Input CSV does not exist: %s", args.input_csv)
        sys.exit(1)

    stem = args.input_csv.stem
    parent = args.input_csv.parent
    out_clean = args.output or (parent / f"{stem}.cleaned.csv")
    out_del = parent / f"{stem}.deleted_noise.csv"
    summary = parent / f"{stem}.cleaning_summary.txt"
    clean_file(args.input_csv, out_clean, out_del, summary)


if __name__ == "__main__":
    main()
