#!/usr/bin/env python3
# requires: python>=3.10
"""
refExon.py — Fixed ReferenceExon extractor and CESAR formatter (Phase 1).

Fixes vs legacy refExon.py:
  - Enforces Single-Flip Contract: owns 5'->3' biological ordering when
    already_biological_order=False (sorts exons ascending, reverses iff strand == '-').
  - Tracks exact genomic left/right padding (fixes coordinate-0 boundary clip).
  - Uppercases dinucleotide splice sites so soft-masked U12 'at'/'ac' are detected.
  - Fixes 1 bp / micro-exon formatting when p5 + p3 >= len(coding) without duplicating bases.
  - Cleans up /dev/shm temp files inside try...finally.
"""

import logging
import os
from typing import Dict, List, Tuple

import utils

logger = logging.getLogger(__name__)


class ReferenceExon:
    """Extracts and formats reference multi-exon sequences for CESAR."""

    def __init__(
        self,
        exons_list: List[str],
        chromosome: str,
        strand: str,
        two_bit_file: str,
        already_biological_order: bool = False,
    ) -> None:
        self.chromosome = chromosome
        self.strand = strand
        self.two_bit_file = two_bit_file

        if already_biological_order:
            self.exons_list = list(exons_list)
        else:
            sorted_exons = sorted(exons_list, key=lambda e: int(e.split("-")[0]))
            self.exons_list = sorted_exons[::-1] if strand == "-" else sorted_exons

        # Populated during extraction: exon_id -> (pad_5p, pad_3p)
        self._exon_pads: Dict[str, Tuple[int, int]] = {}

    def extract_for_cesar(self) -> Tuple[Dict[str, str], Dict[str, Dict[str, str]]]:
        """Return (formatted_seqs_dict, splice_sites_dict)."""
        raw_seqs_dict = self._get_exon_sequences_via_bed()
        splice_sites = self._extract_splice_sites(raw_seqs_dict)
        exon_phases = self._get_exon_phases()
        formatted_seqs = self._format_multi_exon(raw_seqs_dict, exon_phases)
        return formatted_seqs, splice_sites

    def _get_exon_sequences_via_bed(self) -> Dict[str, str]:
        """Extract all exon sequences + flanking splice dinucleotides via one BED call."""
        temp_bed = utils.create_temp_file(prefix="ref_bed_")
        temp_fasta = utils.create_temp_file(prefix="ref_fa_")
        genomic_pads: Dict[str, Tuple[int, int]] = {}

        try:
            with open(temp_bed, "w", encoding="utf-8") as fo:
                for exon_ct, exon in enumerate(self.exons_list):
                    s_str, e_str = exon.split("-")
                    g_start = int(s_str)
                    g_stop = int(e_str)
                    bed_start = max(0, g_start - 2)
                    bed_stop = g_stop + 2
                    pad_left = g_start - bed_start
                    pad_right = bed_stop - g_stop
                    exon_id = f"exon_{exon_ct}"
                    genomic_pads[exon_id] = (pad_left, pad_right)
                    fo.write(f"{self.chromosome}\t{bed_start}\t{bed_stop}\t{exon_id}\n")

            utils.run_subprocess(
                ["twoBitToFa", self.two_bit_file, temp_fasta, f"-bed={temp_bed}"]
            )
            seqs_dict = utils.fasta_to_dict(temp_fasta)
        finally:
            for path in (temp_bed, temp_fasta):
                if os.path.exists(path):
                    os.remove(path)

        if self.strand == "-":
            seqs_dict = {k: utils.reverse_comp(v) for k, v in seqs_dict.items()}
            self._exon_pads = {
                k: (genomic_pads[k][1], genomic_pads[k][0]) for k in seqs_dict
            }
        else:
            self._exon_pads = dict(genomic_pads)

        return seqs_dict

    def _extract_splice_sites(self, seqs_dict: Dict[str, str]) -> Dict[str, Dict[str, str]]:
        """Extract uppercase acceptor (5' 2bp) and donor (3' 2bp) splice dinucleotides."""
        ss: Dict[str, Dict[str, str]] = {"acc": {}, "donor": {}}
        for exon_id, seq in seqs_dict.items():
            pad_5p, pad_3p = self._exon_pads.get(exon_id, (2, 2))
            ss["acc"][exon_id] = seq[0:pad_5p].upper() if pad_5p == 2 else ""
            ss["donor"][exon_id] = seq[-pad_3p:].upper() if pad_3p == 2 else ""
        return ss

    def _get_exon_phases(self) -> List[str]:
        """Calculate 5' and 3' split-codon phases in biological 5'->3' exon order."""
        length_cum = 0
        exons_length: List[int] = []
        for exon in self.exons_list:
            s_str, t_str = exon.split("-")
            length_cum += abs(int(t_str) - int(s_str))
            exons_length.append(length_cum)

        phases: List[str] = []
        for i, cum in enumerate(exons_length):
            p5 = 0 if i == 0 else (3 - exons_length[i - 1] % 3) % 3
            p3 = cum % 3
            phases.append(f"{p5}-{p3}")
        return phases

    def _format_multi_exon(
        self, seqs_dict: Dict[str, str], phases: List[str]
    ) -> Dict[str, str]:
        """Strip exact splice padding and format phase boundaries ('|') cleanly."""
        formatted: Dict[str, str] = {}
        ordered_ids = sorted(seqs_dict, key=lambda x: int(x.split("_")[1]))

        for i, exon_id in enumerate(ordered_ids):
            raw_seq = seqs_dict[exon_id]
            pad_5p, pad_3p = self._exon_pads.get(exon_id, (2, 2))
            end_idx = len(raw_seq) - pad_3p if pad_3p > 0 else len(raw_seq)
            coding = raw_seq[pad_5p:end_idx].upper()

            p5, p3 = map(int, phases[i].split("-"))
            n_cod = len(coding)

            if n_cod == 0:
                formatted[exon_id] = "|"
            elif p5 + p3 > n_cod:
                # 1 bp micro-exon embedded inside a 3-exon split codon:
                # no complete internal codon exists, so lowercase without duplicating bases.
                formatted[exon_id] = coding.lower()
            else:
                head = coding[:p5].lower() if p5 > 0 else ""
                mid_end = n_cod - p3 if p3 > 0 else n_cod
                mid = coding[p5:mid_end]
                tail = coding[mid_end:].lower() if p3 > 0 else ""
                formatted[exon_id] = f"{head}|{mid}|{tail}"

        return formatted
