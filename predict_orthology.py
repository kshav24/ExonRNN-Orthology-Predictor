#!/usr/bin/env python3
# requires: torch>=2.0, pandas>=2.0, numpy>=1.24, biopython>=1.81
"""
predict_orthology.py — Command-line runner for ExonRNN + 4-Layer OrthologyGate.
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from Bio import SeqIO

from exonrnn.features import DEFAULT_MODELS_DIR, extract_base_features
from exonrnn.orthology_gate import OrthologyGate, write_orthology_audit_tsv

logger = logging.getLogger("predict_orthology")


def load_fasta_inputs(
    fasta_path: Path,
    reference: str,
    transcript_id: str,
    exon_lengths: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Convert an aligned multi-species CDS FASTA into an exon DataFrame + aligned CDS dict."""
    seqs = {rec.id.strip(): str(rec.seq).upper() for rec in SeqIO.parse(str(fasta_path), "fasta")}
    if reference not in seqs:
        raise KeyError(f"Reference species {reference!r} not found in FASTA {fasta_path} (found: {list(seqs)[:10]})")

    ref_full = seqs[reference]
    keep_cols = [idx for idx, base in enumerate(ref_full) if base != "-"]
    ref_cds = "".join(ref_full[idx] for idx in keep_cols)

    if exon_lengths:
        if sum(exon_lengths) != len(ref_cds):
            raise ValueError(
                f"Sum of --exon-lengths ({sum(exon_lengths)}) does not match ungapped reference CDS length ({len(ref_cds)})"
            )
        spans: List[Tuple[int, int]] = []
        cursor = 0
        for elen in exon_lengths:
            spans.append((cursor, cursor + elen))
            cursor += elen
    else:
        spans = [(0, len(ref_cds))]

    rows = []
    aligned_cds: Dict[str, str] = {}
    for sp, q_full in seqs.items():
        if sp == reference:
            continue
        if len(q_full) != len(ref_full):
            raise ValueError(
                f"Aligned sequence length mismatch in {fasta_path}: {sp} has {len(q_full)} vs {reference} {len(ref_full)}"
            )
        q_cds = "".join(q_full[idx] for idx in keep_cols)
        aligned_cds[sp] = q_cds
        gmid = f"{transcript_id}|{sp}"
        for ex_num, (st, en) in enumerate(spans, 1):
            r_c = ref_cds[st:en]
            q_c = q_cds[st:en]
            if r_c and q_c and (set(q_c) - {"N", "?"}):
                rows.append({
                    "gene_model_id": gmid,
                    "transcript_id": transcript_id,
                    "exon_number": ex_num,
                    "species": sp,
                    "ref_seq": r_c,
                    "query_seq": q_c,
                    "label": 1,
                })

    if not rows:
        raise ValueError(f"No valid non-reference coding alignments found in {fasta_path}")
    return pd.DataFrame(rows), aligned_cds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ExonRNN + 4-Layer OrthologyGate on aligned exon CSV or multi-species CDS FASTA."
    )
    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--input-csv", type=Path, help="Aligned exon CSV (transcript_id, species, exon_number, ref_seq, query_seq).")
    src_grp.add_argument("--input-fasta", type=Path, help="Aligned multi-species CDS FASTA file.")

    parser.add_argument("--output", "-o", type=Path, required=True, help="Output TSV path.")
    parser.add_argument("--model", choices=["orthology", "sequence-only"], default="orthology",
                        help="orthology (uses DIAMOND MANE proteome, default) or sequence-only (no DIAMOND required).")
    parser.add_argument("--mode", choices=["strict", "balanced"], default="strict",
                        help="strict (p>=0.80, recommended pre-RELAX) or balanced (p>=0.50).")
    parser.add_argument("--reference", default="hg38", help="Reference sequence ID when using --input-fasta (default: hg38).")
    parser.add_argument("--transcript", default=None, help="Human transcript ID (e.g. ENST...) when using --input-fasta.")
    parser.add_argument("--exon-lengths", default=None, help="Comma-separated reference exon nucleotide lengths for --input-fasta.")
    parser.add_argument("--species", default=None, help="Optional species assembly override for --input-csv.")
    parser.add_argument("--tree", type=Path, default=None, help="Optional Newick species tree for Layer 4 sister-dS checks.")
    parser.add_argument("--use-default-tree", action="store_true",
                        help="Use bundled models/mammalian_species_tree.nh for Layer 4 sister-dS checks (with --input-fasta).")
    parser.add_argument("--d-genome", type=float, default=None, help="Optional manual K2P genome background distance override.")
    parser.add_argument("--d-aa-genome", type=float, default=None, help="Optional manual AA genome background distance override.")
    parser.add_argument("--diamond-bin", default=None, help="Path to diamond executable (default: auto-detect on PATH).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Compute device (default: auto).")
    parser.add_argument("--workers", type=int, default=4, help="CPU worker processes for feature extraction (default: 4).")
    parser.add_argument("--threads", type=int, default=4, help="DIAMOND CPU threads (default: 4).")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    aligned_cds: Optional[Dict[str, str]] = None
    if args.input_csv is not None:
        df = pd.read_csv(args.input_csv)
    else:
        tid = args.transcript or args.input_fasta.stem.split(".")[0]
        ex_lens = [int(x.strip()) for x in args.exon_lengths.split(",") if x.strip()] if args.exon_lengths else None
        df, aligned_cds = load_fasta_inputs(args.input_fasta, args.reference, tid, ex_lens)

    tree_nwk_str: Optional[str] = None
    if args.tree is not None:
        tree_nwk_str = args.tree.read_text(encoding="utf-8")
    elif args.use_default_tree:
        tree_nwk_str = (DEFAULT_MODELS_DIR / "mammalian_species_tree.nh").read_text(encoding="utf-8")

    records = extract_base_features(df, n_workers=args.workers, species_override=args.species)
    if not records:
        logger.warning("No valid scorable coding gene models extracted; writing empty output.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("", encoding="utf-8")
        return

    model_mode = "sequence_only" if args.model == "sequence-only" else "orthology"
    gate = OrthologyGate(
        model_mode=model_mode,
        diamond_bin=args.diamond_bin,
        n_threads=args.threads,
        device=args.device,
        mode=args.mode,
    )
    rows = gate.score_and_gate_records(
        records,
        tree_nwk_str=tree_nwk_str,
        aligned_cds_by_species=aligned_cds,
        d_genome_override=args.d_genome,
        d_aa_genome_override=args.d_aa_genome,
    )
    write_orthology_audit_tsv(rows, args.output)
    counts = Counter(r["action"] for r in rows)
    logger.info("Scored %d models -> %s | actions=%s", len(rows), args.output, dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
