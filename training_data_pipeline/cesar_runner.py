#!/usr/bin/env python3
# requires: python>=3.10
"""
cesar_runner.py — Fixed CESAR Runner with Single-Flip Contract & Decoupled Input Prep (Phase 1).

Fixes vs legacy cesar_runner.py:
  - Stops /tmp disk flood: _save_debug() is a no-op when debug_dir is None.
  - Fixes _debug_prefix() fallback: splits 'start-stop' string cleanly.
  - Enforces Single-Flip Contract: passes raw exons to ReferenceExon (no pre-flip),
    and flips query window iff query_strand != locus_strand.
  - Exposes prepare_cesar_input() for decoupled Stage 1 / Stage 2 execution.
  - Uses utils.parse_cesar_alignment() (multi-line FASTA + CESAR3 warnings safe).
  - Runs CESAR binary with explicit cwd=self.cesar_dir (no global os.chdir()).
"""

import logging
import os
import shutil
from typing import Any, Dict, List, Optional

from queryExon import QueryExon
from refExon import ReferenceExon
import utils

logger = logging.getLogger(__name__)


class CesarRunner:
    """Prepares CESAR multi-exon inputs and executes CESAR2 / CESAR3."""

    def __init__(
        self,
        transcript_id: str,
        gene_info: Dict[str, Any],
        ref_species: str,
        query_species_list: List[str],
        two_bit_dir: str,
        cesar_dir: str,
        clade: str = "human",
        verbose: bool = False,
        max_window_bp: int = 5_000_000,
    ) -> None:
        self.transcript_id = transcript_id
        self.gene_info = gene_info
        self.ref_species = ref_species
        self.query_species_list = query_species_list
        self.two_bit_dir = two_bit_dir
        self.cesar_dir = cesar_dir
        self.clade = clade
        self.verbose = verbose
        self.max_window_bp = max_window_bp

        self.neg_locus_info: Optional[Dict[str, Any]] = None
        self.debug_dir: Optional[str] = None
        self.last_qc_status: Dict[str, str] = {}

    def run_multi_exon(self, alignment_file: str) -> Optional[Dict[str, str]]:
        """Run end-to-end Stage 1 (input build) + Stage 2 (CESAR binary) for query_species_list."""
        cesar_input = utils.create_temp_file(prefix="cesar_in_")
        cesar_output = utils.create_temp_file(prefix="cesar_out_")
        result: Optional[Dict[str, str]] = None

        try:
            prep_meta = self.prepare_cesar_input(alignment_file, cesar_input)
            if prep_meta is None:
                return None

            self._save_debug(cesar_input, ".input.fa")
            raw_stdout = self._run_cesar_binary(cesar_input, cesar_output)
            self._save_debug(cesar_output, ".output_raw.alignment")
            result = utils.parse_cesar_alignment(raw_stdout)
        except Exception as exc:
            logger.warning("CESAR run failed for %s: %s", self.transcript_id, exc)
            result = None
        finally:
            for path in (cesar_input, cesar_output):
                if os.path.exists(path):
                    os.remove(path)

        return result

    def prepare_cesar_input(
        self, alignment_file: str, output_fa_path: str
    ) -> Optional[Dict[str, Any]]:
        """
        Stage 1 helper: extract ref & query sequences, enforce Single-Flip Contract,
        and write CESAR input FASTA to output_fa_path.
        Returns metadata dict or None if QueryExon produced no valid species.
        """
        chromosome = self.gene_info["chromosome"]
        ref_strand = self.gene_info["strand"]
        exons_list = list(self.gene_info["exons"])
        num_exons = len(exons_list)

        locus = self.neg_locus_info if self.neg_locus_info is not None else self.gene_info
        locus_chrom = locus["chromosome"]
        locus_strand = locus["strand"]
        locus_exons = list(locus["exons"])

        ref_two_bit = self._resolve_2bit_path(self.ref_species)
        ref_exon_obj = ReferenceExon(
            exons_list,
            chromosome,
            ref_strand,
            ref_two_bit,
            already_biological_order=False,
        )
        ref_seqs, splice_sites = ref_exon_obj.extract_for_cesar()

        query_exon_obj = QueryExon(
            self.ref_species,
            locus_exons,
            locus_chrom,
            locus_strand,
            self.two_bit_dir,
            self.query_species_list,
            alignment_file,
            self.cesar_dir,
            max_window_bp=self.max_window_bp,
        )
        try:
            query_seqs = query_exon_obj.extract_query_sequences(False)
        except Exception as exc:
            self.last_qc_status = dict(query_exon_obj.last_qc_status)
            logger.warning("QueryExon failed for %s: %s", self.transcript_id, exc)
            return None

        self.last_qc_status = dict(query_exon_obj.last_qc_status)
        if not query_seqs:
            return None

        os.makedirs(os.path.dirname(os.path.abspath(output_fa_path)), exist_ok=True)
        query_strands = self._write_cesar_input(
            output_fa_path, ref_seqs, query_seqs, splice_sites, num_exons, locus_strand
        )

        return {
            "transcript_id": self.transcript_id,
            "ref_strand": ref_strand,
            "locus_strand": locus_strand,
            "query_strands": query_strands,
            "num_ref_exons": num_exons,
            "coord_headers": list(query_seqs.keys()),
            "qc_status": self.last_qc_status,
        }

    def _resolve_2bit_path(self, species: str) -> str:
        nested = os.path.join(self.two_bit_dir, species, f"{species}.2bit")
        if os.path.exists(nested):
            return nested
        flat = os.path.join(self.two_bit_dir, f"{species}.2bit")
        return flat if os.path.exists(flat) else nested

    def _debug_prefix(self) -> str:
        sp_tag = "_".join(self.query_species_list)
        if self.neg_locus_info is not None:
            orth_id = self.neg_locus_info.get("transcript_id")
            if orth_id is None:
                q_chrom = self.neg_locus_info.get("chromosome", "unk")
                q_start = str(self.neg_locus_info["exons"][0]).split("-")[0]
                orth_id = f"{q_chrom}_{q_start}"
            return f"NEG_{self.transcript_id}_vs_{orth_id}_{sp_tag}"
        return f"POS_{self.transcript_id}_{sp_tag}"

    def _save_debug(self, src: str, suffix: str) -> Optional[str]:
        if self.debug_dir is None:
            return None
        os.makedirs(self.debug_dir, exist_ok=True)
        dest = os.path.join(self.debug_dir, f"{self._debug_prefix()}{suffix}")
        shutil.copyfile(src, dest)
        return dest

    def _write_cesar_input(
        self,
        output_file: str,
        ref_seqs: Dict[str, str],
        query_seqs: Dict[str, str],
        splice_sites: Dict[str, Dict[str, str]],
        num_exons: int,
        target_strand: str,
    ) -> Dict[str, str]:
        query_strands: Dict[str, str] = {}
        with open(output_file, "w", encoding="utf-8") as f:
            for exon_id, sequence in ref_seqs.items():
                exon_num = int(exon_id.split("_")[-1])
                acc_profile = os.path.join("extra", "tables", self.clade, "acc_profile.txt")
                do_profile = os.path.join("extra", "tables", self.clade, "do_profile.txt")

                if exon_num == 0:
                    acc_profile = os.path.join("extra", "tables", self.clade, "firstCodon_profile.txt")
                if exon_num == num_exons - 1:
                    do_profile = os.path.join("extra", "tables", self.clade, "lastCodon_profile.txt")

                if splice_sites:
                    if splice_sites["acc"].get(exon_id) == "AC" and exon_num != 0:
                        acc_profile = os.path.join("extra", "tables", self.clade, "u12_acc_profile.txt")
                    if splice_sites["donor"].get(exon_id) == "AT" and exon_num != num_exons - 1:
                        do_profile = os.path.join("extra", "tables", self.clade, "u12_donor_profile.txt")

                f.write(f">{self.transcript_id}_{exon_num}\t{acc_profile}\t{do_profile}\n")
                f.write(f"{sequence}\n")

            f.write("####\n")

            for header, sequence in query_seqs.items():
                sp, _, _, query_strand, _ = header.split("#")
                query_strands[sp] = query_strand
                # Single-Flip Contract: flip iff query_strand != target_strand
                if query_strand != target_strand:
                    sequence = utils.reverse_comp(sequence)
                f.write(f">{header}\n")
                f.write(f"{sequence}\n")
        return query_strands

    def _run_cesar_binary(self, cesar_input_file: str, output_fasta: str) -> str:
        cesar_binary = os.path.join(self.cesar_dir, "cesar3")
        if not os.path.exists(cesar_binary):
            cesar_binary = os.path.join(self.cesar_dir, "cesar")
        if not os.path.exists(cesar_binary):
            raise FileNotFoundError(
                f"Neither 'cesar3' nor 'cesar' binary found in {self.cesar_dir}"
            )
        result = utils.run_subprocess(
            [cesar_binary, cesar_input_file],
            return_output=True,
            cwd=self.cesar_dir,
        ) or ""
        with open(output_fasta, "w", encoding="utf-8") as f:
            f.write(result)
        return result
