#!/usr/bin/env python3
# requires: python>=3.10
"""
build_human_proteome.py — Build Human hg38 MANE + skin-gene protein FASTA locally
using /mnt/c/work/profiler_testing/2bit_dir/hg38/hg38.2bit so Tower needs neither
full hg38.2bit nor HD5 mounted.
"""

import csv
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Set

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_human_proteome")

HG38_2BIT = "/mnt/c/work/profiler_testing/2bit_dir/hg38/hg38.2bit"
UPDATED_GP = "/mnt/c/work/profiler_testing/training_data_pipeline/updatedensGene.gp"
ENSG_TO_ENST = "/mnt/c/work/profiler_testing/training_data_pipeline/ensg_to_enst.tsv"
MANE_V116_ANN = "/home/keshav/skin_analysis_review_2026-11-16/loss_first_integrated_analysis/phase2_geneloss/source_snapshot/inputs/homo_sapiens_v116_mane_transcripts.txt"
SKIN_SCORES = "/home/keshav/skin_analysis_review_2026-11-18/relax_orthology_screen_v1/results/sequence_scores.tsv"
SEBUM_PER_SP = "/home/keshav/skin_analysis_review_2026-11-20/sebum_triglyceride_gene_loss/relax_followup/orthology_review_20261122/per_species.tsv"

OUT_DIR = Path("/mnt/c/work/profiler_testing/v13_orthology_pipeline/02_v12_quickwins_and_baselines")
TWOBIT_TO_FA = "/home/keshav/ucsc_tools/twoBitToFa"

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
COMP_TABLE = str.maketrans("ATGCatgcNn", "TACGtacgNn")


def revcomp(s: str) -> str:
    return s.translate(COMP_TABLE)[::-1]


def translate_cds(cds: str) -> str:
    aa: List[str] = []
    n = len(cds) - (len(cds) % 3)
    for i in range(0, n, 3):
        codon = cds[i : i + 3].upper()
        res = CODON_TABLE.get(codon, "X")
        if res == "*" and i >= n - 3:
            break
        aa.append("X" if res == "*" else res)
    return "".join(aa)


def load_gp(path: str) -> Dict[str, Dict]:
    records: Dict[str, Dict] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            tid = parts[0].strip()
            exons = []
            for p in parts[7].split(","):
                p = p.strip()
                if p and "-" in p:
                    s, e = p.split("-", 1)
                    exons.append((int(s), int(e)))
            if exons:
                records[tid] = {
                    "tid": tid,
                    "chrom": parts[1].strip(),
                    "strand": parts[2].strip(),
                    "exons": exons,
                    "gene_symbol": parts[8].strip() if len(parts) > 8 else "",
                }
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enst_to_ensg: Dict[str, str] = {}
    with open(ENSG_TO_ENST, "r", encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                enst_to_ensg[parts[1]] = parts[0]

    gp_main = load_gp(UPDATED_GP)
    gp_v116 = load_gp(MANE_V116_ANN)
    logger.info("Loaded updatedensGene=%d, v116_mane=%d, ensg_map=%d", len(gp_main), len(gp_v116), len(enst_to_ensg))

    target_tids: Set[str] = set(enst_to_ensg.keys()) | set(gp_v116.keys())
    with open(SKIN_SCORES, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            target_tids.add(r["transcript"].strip())
    with open(SEBUM_PER_SP, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            target_tids.add(r["transcript"].strip())

    # Merge transcript coordinates (prefer v116 for gene symbol metadata, fallback to updatedensGene)
    merged: Dict[str, Dict] = {}
    for tid in sorted(target_tids):
        if tid in gp_main:
            rec = dict(gp_main[tid])
            if tid in gp_v116 and gp_v116[tid].get("gene_symbol"):
                rec["gene_symbol"] = gp_v116[tid]["gene_symbol"]
            merged[tid] = rec
        elif tid in gp_v116:
            merged[tid] = dict(gp_v116[tid])

    logger.info("Extracting CDS for %d Human MANE/skin transcripts from %s", len(merged), HG38_2BIT)

    with tempfile.TemporaryDirectory() as td:
        bed_path = Path(td) / "exons.bed"
        fa_path = Path(td) / "exons.fa"
        with bed_path.open("w", encoding="utf-8") as fb:
            for tid, rec in merged.items():
                exons = sorted(rec["exons"], key=lambda x: x[0])
                if rec["strand"] == "-":
                    exons = exons[::-1]
                for idx, (s, e) in enumerate(exons):
                    fb.write(f"{rec['chrom']}\t{s}\t{e}\t{tid}__{idx}\n")

        subprocess.run([TWOBIT_TO_FA, HG38_2BIT, str(fa_path), f"-bed={bed_path}"], check=True)

        exon_seqs: Dict[str, str] = {}
        cur_id = None
        buf: List[str] = []
        with fa_path.open("r", encoding="utf-8") as ff:
            for line in ff:
                line = line.strip()
                if line.startswith(">"):
                    if cur_id is not None:
                        exon_seqs[cur_id] = "".join(buf)
                    cur_id = line[1:].split()[0]
                    buf = []
                else:
                    buf.append(line)
            if cur_id is not None:
                exon_seqs[cur_id] = "".join(buf)

    out_fa = OUT_DIR / "human_mane_proteins.fa"
    out_meta = OUT_DIR / "enst_to_meta.tsv"
    written = 0
    found_symbols: Set[str] = set()

    with out_fa.open("w", encoding="utf-8") as ffa, out_meta.open("w", encoding="utf-8") as fmeta:
        fmeta.write("enst_id\tensg_id\tgene_symbol\taa_len\n")
        for tid, rec in sorted(merged.items()):
            n_ex = len(rec["exons"])
            cds_parts: List[str] = []
            for idx in range(n_ex):
                seq = exon_seqs.get(f"{tid}__{idx}", "")
                if rec["strand"] == "-":
                    seq = revcomp(seq)
                cds_parts.append(seq)
            cds = "".join(cds_parts)
            aa = translate_cds(cds)
            if len(aa) < 10:
                continue
            ensg = enst_to_ensg.get(tid, "NA")
            sym = rec.get("gene_symbol", "") or "NA"
            if sym != "NA":
                found_symbols.add(sym)
            ffa.write(f">{tid} {ensg} {sym}\n{aa}\n")
            fmeta.write(f"{tid}\t{ensg}\t{sym}\t{len(aa)}\n")
            written += 1

    logger.info("Wrote %d proteins to %s (%.2f MB)", written, out_fa, out_fa.stat().st_size / 1e6)
    for req_sym in ["AWAT2", "AWAT1", "ALOX12B", "ALOX15B", "PLA2G2F", "LGALS7", "SERPINB7", "POF1B"]:
        logger.info("  Symbol check %-10s: %s", req_sym, "PRESENT" if req_sym in found_symbols else "not_in_v116_col9")


if __name__ == "__main__":
    main()
