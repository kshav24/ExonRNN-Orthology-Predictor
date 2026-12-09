#!/usr/bin/env python3
# requires: python>=3.10
"""
queryExon.py — Fixed QueryExon MAF coordinate & window extractor (Phase 1).

Fixes vs legacy queryExon.py:
  - Single-Flip Contract: __extract_window() NEVER reverse-complements; always
    returns raw genomic '+' strand [min(start, stop), max(start, stop)).
  - Stops manufacturing fake terminal exon deletions (removes inner-exon copy shortcut;
    records explicit TERMINAL_UNANCHORED status if terminal exons lack s-line or e-line I/C).
  - Enforces strict strand-order colinearity in QC 4:
      '+' requires ascending coords; '-' requires descending coords.
  - Fixes QC 1 strict majority: primary_hits <= n // 2 -> skip.
  - Fixes __parse_maf_exon(): filters to dominant chromosome BEFORE strand-consistency check.
  - Adds configurable max_window_bp safety cap (default 5,000,000 bp).
  - Wraps /dev/shm temp files in try...finally and uses logging instead of print().
"""

import logging
import os
from collections import Counter
from typing import Dict, List, Optional, Tuple

import utils

logger = logging.getLogger(__name__)


class QueryExon:
    """Extracts colinear query genomic windows from MAF + 2bit files."""

    def __init__(
        self,
        ref_species: str,
        exons_list: List[str],
        chromosome: str,
        ref_strand: str,
        two_bit_dir: str,
        query_species_list: List[str],
        maf_index_file: str,
        cesar_dir: Optional[str] = None,
        max_window_bp: int = 5_000_000,
    ) -> None:
        self.ref_species = ref_species
        self.exons_list = exons_list
        self.chromosome = chromosome
        self.ref_strand = ref_strand
        self.two_bit_dir = two_bit_dir
        self.query_species_list = query_species_list
        self.maf_index = maf_index_file
        self.cesar_dir = cesar_dir
        self.max_window_bp = max_window_bp
        self.last_qc_status: Dict[str, str] = {}

    def extract_query_sequences(self, single_exon_mode: bool = False) -> Dict[str, str]:
        """Extract raw '+' strand genomic windows for all QC-passing query species."""
        query_species_cds = self.__get_query_coords()
        if not query_species_cds:
            logger.debug("QueryExon: no valid query coordinates for %s", self.query_species_list)
            return {}
        query_seqs: Dict[str, str] = {}
        for species, coord_str in query_species_cds.items():
            seq = self.__extract_window(species, coord_str)
            if seq:
                query_seqs[coord_str] = seq
            else:
                self.last_qc_status[species] = self.last_qc_status.get(species, "EXTRACT_FAILED")
                logger.warning("QueryExon: sequence extraction failed for %s", coord_str)
        return query_seqs

    def _resolve_2bit_path(self, species: str) -> str:
        """Resolve <two_bit_dir>/<sp>/<sp>.2bit or <two_bit_dir>/<sp>.2bit."""
        nested = os.path.join(self.two_bit_dir, species, f"{species}.2bit")
        if os.path.exists(nested):
            return nested
        flat = os.path.join(self.two_bit_dir, f"{species}.2bit")
        return flat if os.path.exists(flat) else nested

    def __extract_window(self, species: str, coord_str: str) -> Optional[str]:
        """NEVER reverse-complement here; return raw genomic '+' strand [low, high)."""
        _, start_s, stop_s, _, chrom = coord_str.split("#")
        two_bit = self._resolve_2bit_path(species)
        if not os.path.exists(two_bit):
            self.last_qc_status[species] = "MISSING_2BIT"
            logger.warning("QueryExon: 2bit not found: %s", two_bit)
            return None
        try:
            low = min(int(start_s), int(stop_s))
            high = max(int(start_s), int(stop_s))
            return utils.get_sequence_from_2bit(low, high, chrom, two_bit)
        except Exception as exc:
            self.last_qc_status[species] = "EXTRACT_FAILED"
            logger.warning("QueryExon: 2bit extraction failed for %s: %s", coord_str, exc)
            return None

    def _parse_elines(self, maf_file: str) -> Dict[str, Tuple[int, int, str, str]]:
        """Parse MAF e-lines (status I or C only) -> {species: (fwd_start, fwd_end, strand, chrom)}."""
        result: Dict[str, Tuple[int, int, str, str]] = {}
        with open(maf_file, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith("e"):
                    continue
                fields = line.split()
                if len(fields) < 7:
                    continue
                src_info = fields[1]
                e_start = int(fields[2])
                e_len = int(fields[3])
                strand = fields[4]
                src_size = int(fields[5])
                e_status = fields[6].strip()

                if "." not in src_info:
                    continue
                species, chrom = src_info.split(".", 1)
                if species not in self.query_species_list:
                    continue
                if e_status not in ("I", "C"):
                    continue

                if strand == "-":
                    fwd_start = src_size - e_start - e_len
                    fwd_end = src_size - e_start
                else:
                    fwd_start = e_start
                    fwd_end = e_start + e_len

                if species not in result:
                    result[species] = (fwd_start, fwd_end, strand, chrom)
        return result

    def __parse_maf_exon(self, maf_file: str) -> Dict[str, Tuple[int, int, str, str]]:
        """
        Parse s-lines from one per-exon MAF file.
        Filters to dominant chromosome BEFORE checking strand consistency.
        """
        with open(maf_file, "r", encoding="utf-8") as fh:
            lines = [l.rstrip("\n") for l in fh]

        blocks: Dict[str, List[Tuple[int, int, str, str]]] = {
            sp: [] for sp in self.query_species_list
        }

        for line in lines:
            if not line.startswith("s"):
                continue
            fields = line.split()
            if len(fields) < 7:
                continue
            src_info = fields[1]
            start = int(fields[2])
            align_size = int(fields[3])
            strand = fields[4]
            src_size = int(fields[5])

            if "." not in src_info:
                continue
            species, chrom = src_info.split(".", 1)
            if species == self.ref_species or species not in self.query_species_list:
                continue

            if strand == "-":
                fwd_start = src_size - start - align_size
                fwd_stop = src_size - start
            else:
                fwd_start = start
                fwd_stop = start + align_size

            blocks[species].append((fwd_start, fwd_stop, chrom, strand))

        result: Dict[str, Tuple[int, int, str, str]] = {}
        for sp in self.query_species_list:
            bl = blocks[sp]
            if not bl:
                continue
            primary = Counter(c for _, _, c, _ in bl).most_common(1)[0][0]
            clean = [(s, e, st) for s, e, c, st in bl if c == primary]
            clean_strands = {st for _, _, st in clean}
            if len(clean_strands) != 1:
                continue
            exon_start = min(s for s, _, _ in clean)
            exon_stop = max(e for _, e, _ in clean)
            result[sp] = (exon_start, exon_stop, next(iter(clean_strands)), primary)

        return result

    def __get_query_coords(self) -> Dict[str, str]:
        """Run per-exon MAF extraction + strict QC pipeline for each query species."""
        exons_sorted = sorted(self.exons_list, key=lambda e: int(e.split("-")[0]))
        n = len(exons_sorted)

        start_dict: Dict[str, List[Optional[int]]] = {sp: [None] * n for sp in self.query_species_list}
        stop_dict: Dict[str, List[Optional[int]]] = {sp: [None] * n for sp in self.query_species_list}
        chr_dict: Dict[str, List[Optional[str]]] = {sp: [None] * n for sp in self.query_species_list}
        strand_dict: Dict[str, List[Optional[str]]] = {sp: [None] * n for sp in self.query_species_list}
        eline_fallback: Dict[str, Dict[int, Tuple[int, int, str, str]]] = {
            sp: {} for sp in self.query_species_list
        }

        for exon_idx, exon in enumerate(exons_sorted):
            tmp = utils.create_temp_file(prefix="maf_ex_")
            e_start, e_end = exon.split("-")
            try:
                utils.run_subprocess(
                    ["mafExtract", self.maf_index, f"-region={self.chromosome}:{e_start}-{e_end}", tmp]
                )
                hits = self.__parse_maf_exon(tmp)
                if exon_idx == 0 or exon_idx == n - 1:
                    eline_hits = self._parse_elines(tmp)
                    for sp_e, coords in eline_hits.items():
                        if exon_idx not in eline_fallback[sp_e]:
                            eline_fallback[sp_e][exon_idx] = coords
            except Exception as exc:
                logger.debug("exon %d (%s): mafExtract failed: %s", exon_idx + 1, exon, exc)
                continue
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)

            for sp in self.query_species_list:
                if sp in hits:
                    q_start, q_stop, strand, chrom = hits[sp]
                    start_dict[sp][exon_idx] = q_start
                    stop_dict[sp][exon_idx] = q_stop
                    chr_dict[sp][exon_idx] = chrom
                    strand_dict[sp][exon_idx] = strand

        query_species_cds: Dict[str, str] = {}

        for sp in self.query_species_list:
            starts = start_dict[sp]
            stops = stop_dict[sp]
            chroms = chr_dict[sp]
            strands = strand_dict[sp]

            # QC 1: Primary chromosome (strict majority: > n / 2)
            chrom_counter = Counter(c for c in chroms if c is not None)
            if not chrom_counter:
                self.last_qc_status[sp] = "NO_HITS"
                continue

            primary_chrom, primary_hits = chrom_counter.most_common(1)[0]
            if primary_hits <= n // 2:
                self.last_qc_status[sp] = "NO_DOMINANT_CHROM"
                continue

            for i in range(n):
                if chroms[i] != primary_chrom:
                    starts[i] = stops[i] = chroms[i] = strands[i] = None

            # Terminal exon e-line fallback (I/C only on primary_chrom)
            sp_elines = eline_fallback.get(sp, {})
            for term_idx in (0, n - 1):
                if starts[term_idx] is None and term_idx in sp_elines:
                    e_fs, e_fe, e_strand, e_chrom = sp_elines[term_idx]
                    if e_chrom == primary_chrom:
                        starts[term_idx] = e_fs
                        stops[term_idx] = e_fe
                        chroms[term_idx] = e_chrom
                        strands[term_idx] = e_strand

            # QC 2: Terminal anchor check (NEVER fake missing terminal exons)
            if starts[0] is None or stops[0] is None or starts[-1] is None or stops[-1] is None:
                self.last_qc_status[sp] = "TERMINAL_UNANCHORED"
                continue

            # QC 3: Single strand
            strand_counter = Counter(s for s in strands if s is not None)
            if len(strand_counter) != 1:
                self.last_qc_status[sp] = "INCONSISTENT_STRAND"
                continue
            query_strand = strand_counter.most_common(1)[0][0]

            # QC 4: Colinearity + strict strand-order agreement
            valid_starts = [int(s) for s in starts if s is not None]
            valid_stops = [int(s) for s in stops if s is not None]

            if query_strand == "+":
                colinear = (
                    valid_starts == sorted(valid_starts)
                    and valid_stops == sorted(valid_stops)
                )
                locus_start = int(starts[0])
                locus_stop = int(stops[-1])
            else:
                colinear = (
                    valid_starts == sorted(valid_starts, reverse=True)
                    and valid_stops == sorted(valid_stops, reverse=True)
                )
                locus_start = int(starts[-1])
                locus_stop = int(stops[0])

            if not colinear:
                self.last_qc_status[sp] = "NON_COLINEAR_STRAND_MISMATCH"
                continue

            window_size = locus_stop - locus_start
            if window_size <= 0 or window_size > self.max_window_bp:
                self.last_qc_status[sp] = "WINDOW_EXCEEDS_MAX_BP"
                continue

            if query_strand == "-":
                coord_str = f"{sp}#{locus_stop}#{locus_start}#{query_strand}#{primary_chrom}"
            else:
                coord_str = f"{sp}#{locus_start}#{locus_stop}#{query_strand}#{primary_chrom}"

            query_species_cds[sp] = coord_str
            self.last_qc_status[sp] = "OK"

        return query_species_cds
