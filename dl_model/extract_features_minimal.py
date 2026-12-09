#!/usr/bin/env python3
"""
Minimal curated feature extractor — v6
Changes from v3:
  - align_longest_ungapped  : kept but NORMALIZED by alignment length (CESAR artefact noted)
  - pct_cds_retained        : kept for completeness but flagged as low-variance under CESAR
  - enc_diff                : was hardcoded 0.0, now computed properly (Wright 1990)
  - cai_ratio               : was hardcoded 1.0, now computed properly
  - orf_dominance_diff      : was hardcoded 0.0, now computed properly
  - nonsyn_spatial_entropy  : was hardcoded 0.0, now computed properly
  - period3_power           : was hardcoded 0.0, now computed properly
  - spectral_entropy        : was hardcoded 0.0, now computed properly
  - aa_freq_cosine          : NEW — cosine similarity of amino acid frequency vectors
  - d4v                     : NEW — transversion-only distance at 4-fold sites
"""
import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DNA   = set('ACGTN-')
BASES = 'ACGT'
STOPS = {'TAA', 'TAG', 'TGA'}

CODON_TABLE = {
    'ATA':'I','ATC':'I','ATT':'I','ATG':'M','ACA':'T','ACC':'T','ACG':'T','ACT':'T',
    'AAC':'N','AAT':'N','AAA':'K','AAG':'K','AGC':'S','AGT':'S','AGA':'R','AGG':'R',
    'CTA':'L','CTC':'L','CTG':'L','CTT':'L','CCA':'P','CCC':'P','CCG':'P','CCT':'P',
    'CAC':'H','CAT':'H','CAA':'Q','CAG':'Q','CGA':'R','CGC':'R','CGG':'R','CGT':'R',
    'GTA':'V','GTC':'V','GTG':'V','GTT':'V','GCA':'A','GCC':'A','GCG':'A','GCT':'A',
    'GAC':'D','GAT':'D','GAA':'E','GAG':'E','GGA':'G','GGC':'G','GGG':'G','GGT':'G',
    'TCA':'S','TCC':'S','TCG':'S','TCT':'S','TTC':'F','TTT':'F','TTA':'L','TTG':'L',
    'TAC':'Y','TAT':'Y','TAA':'*','TAG':'*','TGC':'C','TGT':'C','TGA':'*','TGG':'W',
}
AATOCODONS = {}
for _c, _a in CODON_TABLE.items():
    if _a != '*':
        AATOCODONS.setdefault(_a, []).append(_c)

FOURFOLD = {
    'CTT','CTC','CTA','CTG','GTT','GTC','GTA','GTG','TCT','TCC','TCA','TCG',
    'CCT','CCC','CCA','CCG','ACT','ACC','ACA','ACG','GCT','GCC','GCA','GCG',
    'CGT','CGC','CGA','CGG','GGT','GGC','GGA','GGG',
}

POLARITY = {
    'G':'nonpolar','A':'nonpolar','V':'nonpolar','L':'nonpolar','I':'nonpolar',
    'P':'nonpolar','F':'nonpolar','W':'nonpolar','M':'nonpolar',
    'S':'polar','T':'polar','Y':'polar','N':'polar','Q':'polar','C':'polar',
    'K':'positive','R':'positive','H':'positive',
    'D':'negative','E':'negative',
    '*':'stop','X':'unknown',
}

GRANTHAM = {
    ('A','R'):112,('A','N'):111,('A','D'):126,('A','C'):195,('A','Q'):91,('A','E'):107,
    ('A','G'):60,('A','H'):86,('A','I'):94,('A','K'):106,('A','L'):96,('A','M'):84,
    ('A','F'):113,('A','P'):27,('A','S'):99,('A','T'):58,('A','W'):148,('A','Y'):112,('A','V'):64,
    ('R','N'):86,('R','D'):96,('R','C'):180,('R','Q'):43,('R','E'):54,('R','G'):125,
    ('R','H'):29,('R','I'):97,('R','K'):26,('R','L'):102,('R','M'):91,('R','F'):97,
    ('R','P'):103,('R','S'):110,('R','T'):71,('R','W'):101,('R','Y'):77,('R','V'):96,
    ('N','D'):23,('N','C'):139,('N','Q'):46,('N','E'):42,('N','G'):80,('N','H'):68,
    ('N','I'):149,('N','K'):94,('N','L'):153,('N','M'):142,('N','F'):158,('N','P'):91,
    ('N','S'):46,('N','T'):65,('N','W'):174,('N','Y'):143,('N','V'):133,
    ('D','C'):154,('D','Q'):61,('D','E'):45,('D','G'):94,('D','H'):81,('D','I'):168,
    ('D','K'):101,('D','L'):172,('D','M'):160,('D','F'):177,('D','P'):108,('D','S'):65,
    ('D','T'):85,('D','W'):181,('D','Y'):160,('D','V'):152,
    ('C','Q'):154,('C','E'):170,('C','G'):159,('C','H'):174,('C','I'):198,('C','K'):202,
    ('C','L'):198,('C','M'):196,('C','F'):205,('C','P'):169,('C','S'):112,('C','T'):149,
    ('C','W'):215,('C','Y'):194,('C','V'):192,
    ('Q','E'):29,('Q','G'):87,('Q','H'):24,('Q','I'):109,('Q','K'):53,('Q','L'):113,
    ('Q','M'):101,('Q','F'):116,('Q','P'):76,('Q','S'):68,('Q','T'):42,('Q','W'):130,
    ('Q','Y'):99,('Q','V'):96,
    ('E','G'):98,('E','H'):40,('E','I'):134,('E','K'):56,('E','L'):138,('E','M'):126,
    ('E','F'):140,('E','P'):93,('E','S'):80,('E','T'):65,('E','W'):152,('E','Y'):122,('E','V'):121,
    ('G','H'):98,('G','I'):135,('G','K'):127,('G','L'):138,('G','M'):127,('G','F'):153,
    ('G','P'):42,('G','S'):56,('G','T'):59,('G','W'):184,('G','Y'):147,('G','V'):109,
    ('H','I'):94,('H','K'):32,('H','L'):99,('H','M'):87,('H','F'):100,('H','P'):77,
    ('H','S'):89,('H','T'):47,('H','W'):115,('H','Y'):83,('H','V'):84,
    ('I','K'):102,('I','L'):5,('I','M'):10,('I','F'):21,('I','P'):95,('I','S'):142,
    ('I','T'):89,('I','W'):61,('I','Y'):33,('I','V'):29,
    ('K','L'):107,('K','M'):95,('K','F'):102,('K','P'):103,('K','S'):121,('K','T'):78,
    ('K','W'):110,('K','Y'):85,('K','V'):97,
    ('L','M'):15,('L','F'):22,('L','P'):98,('L','S'):145,('L','T'):92,('L','W'):61,
    ('L','Y'):36,('L','V'):32,
    ('M','F'):28,('M','P'):87,('M','S'):135,('M','T'):81,('M','W'):67,('M','Y'):36,('M','V'):21,
    ('F','P'):114,('F','S'):155,('F','T'):103,('F','W'):40,('F','Y'):22,('F','V'):50,
    ('P','S'):74,('P','T'):38,('P','W'):147,('P','Y'):110,('P','V'):68,
    ('S','T'):58,('S','W'):177,('S','Y'):144,('S','V'):124,
    ('T','W'):128,('T','Y'):92,('T','V'):69,
    ('W','Y'):37,('W','V'):88,
    ('Y','V'):55,
}

# V6 retains every V5 feature and adds d4v, an unsaturated molecular-clock
# signal based on transversions at four-fold-degenerate third codon positions.
# V10 adds 5 protein-architecture feature groups (13 new continuous features).
FEATURE_ORDER = [
    'kmer4_cosine',
    'transition_ratio',
    'cai_ratio',
    'gc_diff_overall',
    'enc_diff',
    'rscu_distance',
    'gc3_diff',
    'four_fold_id',
    'grantham_mean',
    'grantham_max',
    'orf_dominance_diff',
    'ka',
    'ks',
    'kaks_ratio',
    'kaks_window_variance',
    'pct_intact_orf',
    'nonsyn_spatial_entropy',
    'polarity_preserving_frac',
    'cpg_tpg_rate',
    'period3_power',
    'spectral_entropy',
    'exon_position_relative',
    # Kept but flagged as CESAR low-variance:
    'align_longest_ungapped_norm',
    'pct_cds_retained',
    # Additional pure functional / alignment features:
    'aa_freq_cosine',
    'n_valid_codons',
    'exon_length_ratio',
    'max_kaks_window',
    # V6: appended so every V5 feature keeps its original column index.
    'd4v',
    # V6.1 / V10: Translated protein features (BLOSUM)
    'aa_blosum62_mean',
    'aa_blosum62_negative_frac',
    'aa_longest_conserved_run_norm',
    # V10.1: Minimal non-redundant protein-architecture features
    'aa_pairwise_coverage',
    'query_internal_stop_fraction',
]

# Explicit V5 contract for loading/training the existing V5 checkpoint.  New
# V6 training should use FEATURE_ORDER, which includes d4v.
FEATURE_ORDER_V5 = FEATURE_ORDER[:-1]

_AAS = sorted(set(v for v in CODON_TABLE.values() if v != '*'))

# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def clean_seq(seq):
    if pd.isna(seq):
        return ''
    return ''.join(ch for ch in str(seq).upper() if ch in DNA)

def ungap(seq):
    return seq.replace('-', '')

def codons(seq):
    return [seq[i:i+3] for i in range(0, len(seq), 3)]

def is_transition(a, b):
    return (a, b) in {('A','G'),('G','A'),('C','T'),('T','C')}

def is_fourfold_degenerate(codon):
    """Whether all third-position bases encode the same non-stop amino acid."""
    if len(codon) != 3 or '-' in codon or codon not in CODON_TABLE:
        return False
    amino_acids = {
        CODON_TABLE.get(codon[:2] + base)
        for base in BASES
    }
    return len(amino_acids) == 1 and None not in amino_acids and '*' not in amino_acids

def fourfold_transversion_distance(c1_list, c2_list):
    """K80 transversion distance at aligned four-fold-degenerate third sites.

    Only codon pairs for which *both* codons are four-fold-degenerate are used,
    which excludes gaps, ambiguous codons, and changes in the first two codon
    positions.  With Q as the fraction of these sites that differ by a
    transversion, the transversion-only K80 correction is -0.5 ln(1 - 2Q).
    The same finite saturation cap used for Ka/Ks keeps downstream scaling
    stable for the mathematically uncorrectable Q >= 0.5 case.
    """
    sites = transversions = 0
    for cod1, cod2 in zip(c1_list, c2_list):
        if not (is_fourfold_degenerate(cod1) and is_fourfold_degenerate(cod2)):
            continue
        sites += 1
        if cod1[2] != cod2[2] and not is_transition(cod1[2], cod2[2]):
            transversions += 1

    if sites == 0:
        return np.nan
    q = transversions / sites
    return -0.5 * math.log(1 - 2 * q) if q < 0.5 else 10.0

def grantham_dist(a1, a2):
    if a1 == a2 or a1 in ('*','X') or a2 in ('*','X'):
        return 0
    return GRANTHAM.get((a1, a2), GRANTHAM.get((a2, a1), 0))

def gc_content(seq):
    s = ungap(seq)
    if not s:
        return np.nan
    return (s.count('G') + s.count('C')) / len(s)

# ---------------------------------------------------------------------------
# k-mer cosine
# ---------------------------------------------------------------------------
def kmer_cosine(s1, s2, k=4):
    s1, s2 = ungap(s1), ungap(s2)
    c1 = Counter(s1[i:i+k] for i in range(max(0, len(s1)-k+1)))
    c2 = Counter(s2[i:i+k] for i in range(max(0, len(s2)-k+1)))
    keys = set(c1) | set(c2)
    if not keys:
        return np.nan
    v1 = np.array([c1.get(km, 0) for km in keys], dtype=float)
    v2 = np.array([c2.get(km, 0) for km in keys], dtype=float)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom else np.nan

# ---------------------------------------------------------------------------
# Amino acid frequency cosine  (NEW — pure functional identity signal)
# ---------------------------------------------------------------------------
def aa_freq_cosine(c1_list, c2_list):
    """
    Cosine similarity of 20-dim amino acid frequency vectors.
    Captures functional class identity — orthologs share ancestral AA composition
    shaped by the same structural/catalytic constraints.  Paralogs from different
    gene families have systematically different AA compositions.
    Completely insensitive to whether the gene is intact or degraded.
    """
    def aa_vec(clist):
        counts = Counter(
            CODON_TABLE[c] for c in clist
            if c in CODON_TABLE and CODON_TABLE[c] != '*' and '-' not in c
        )
        total = sum(counts.values())
        if total == 0:
            return None
        return np.array([counts.get(aa, 0) / total for aa in _AAS], dtype=float)

    v1 = aa_vec(c1_list)
    v2 = aa_vec(c2_list)
    if v1 is None or v2 is None:
        return np.nan
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.dot(v1, v2) / denom) if denom else np.nan

# ---------------------------------------------------------------------------
# Ka/Ks (Nei-Gojobori)
# ---------------------------------------------------------------------------
def codon_degeneracy(codon):
    if len(codon) != 3 or '-' in codon or codon not in CODON_TABLE:
        return 0.0, 0.0
    aa = CODON_TABLE[codon]
    ssites = 0.0
    for pos in range(3):
        syn = tot = 0
        for b in BASES:
            if b == codon[pos]:
                continue
            m = codon[:pos] + b + codon[pos+1:]
            if m in CODON_TABLE:
                tot += 1
                if CODON_TABLE[m] == aa:
                    syn += 1
        if tot:
            ssites += syn / tot
    return ssites, 3.0 - ssites

def nei_gojobori_kaks(c1_list, c2_list):
    total_s = total_n = sd = nd = 0.0
    for c1, c2 in zip(c1_list, c2_list):
        if len(c1) != 3 or len(c2) != 3 or '-' in c1 or '-' in c2:
            continue
        if c1 not in CODON_TABLE or c2 not in CODON_TABLE:
            continue
        s1, n1 = codon_degeneracy(c1)
        s2, n2 = codon_degeneracy(c2)
        total_s += (s1 + s2) / 2.0
        total_n += (n1 + n2) / 2.0
        if c1 != c2:
            if CODON_TABLE[c1] == CODON_TABLE[c2]:
                sd += 1
            else:
                nd += 1
    if total_s == 0 or total_n == 0:
        return np.nan, np.nan, np.nan
    p_s, p_n = sd / total_s, nd / total_n
    ks = -0.75 * math.log(1 - 4*p_s/3) if p_s < 0.75 else 10.0
    ka = -0.75 * math.log(1 - 4*p_n/3) if p_n < 0.75 else 10.0
    return ka, ks, ka/ks if ks > 0 else np.nan

def sliding_kaks_stats(c1_list, c2_list, window=30, step=10):
    if len(c1_list) < window:
        return np.nan, np.nan
    vals = []
    for i in range(0, len(c1_list) - window + 1, step):
        _, _, r = nei_gojobori_kaks(c1_list[i:i+window], c2_list[i:i+window])
        if not (r is None or np.isnan(r)):
            vals.append(r)
    if not vals:
        return np.nan, np.nan
    var = float(np.var(vals)) if len(vals) >= 2 else 0.0
    mmax = float(np.max(vals))
    return var, mmax

# ---------------------------------------------------------------------------
# RSCU distance
# ---------------------------------------------------------------------------
def rscu_vec(clist):
    counts = Counter(c for c in clist if c in CODON_TABLE and CODON_TABLE[c] != '*')
    out = {}
    for aa, syn in AATOCODONS.items():
        total = sum(counts.get(c, 0) for c in syn)
        exp = total / len(syn) if syn else 0
        for c in syn:
            out[c] = counts.get(c, 0) / max(exp, 1)
    return out

def rscu_distance(c1_list, c2_list):
    r1, r2 = rscu_vec(c1_list), rscu_vec(c2_list)
    keys = sorted(set(r1) | set(r2))
    return float(math.sqrt(sum((r1.get(k, 0) - r2.get(k, 0))**2 for k in keys)))

# ---------------------------------------------------------------------------
# CAI  (human reference weights)
# ---------------------------------------------------------------------------
_CAI_W = {
    'GCA':0.58,'GCC':1.00,'GCG':0.26,'GCT':0.68,'TGC':1.00,'TGT':0.47,
    'GAC':1.00,'GAT':0.43,'GAA':0.44,'GAG':1.00,'TTC':1.00,'TTT':0.43,
    'GGA':0.44,'GGC':1.00,'GGG':0.43,'GGT':0.35,'CAC':1.00,'CAT':0.41,
    'ATA':0.16,'ATC':1.00,'ATT':0.36,'AAA':0.43,'AAG':1.00,
    'CTA':0.18,'CTC':1.00,'CTG':1.00,'CTT':0.33,'TTA':0.19,'TTG':0.33,
    'ATG':1.00,'AAC':1.00,'AAT':0.44,'CCA':0.56,'CCC':1.00,'CCG':0.22,'CCT':0.53,
    'CAA':0.26,'CAG':1.00,'AGA':0.21,'AGG':0.23,'CGA':0.11,'CGC':1.00,'CGG':0.21,'CGT':0.09,
    'AGC':1.00,'AGT':0.32,'TCA':0.29,'TCC':0.74,'TCG':0.14,'TCT':0.44,
    'ACA':0.55,'ACC':1.00,'ACG':0.17,'ACT':0.52,'GTA':0.26,'GTC':1.00,'GTG':1.00,'GTT':0.28,
    'TGG':1.00,'TAC':1.00,'TAT':0.40,
}

def cai(clist):
    ws = [_CAI_W[c] for c in clist if c in _CAI_W]
    if not ws:
        return np.nan
    return float(math.exp(sum(math.log(w) for w in ws if w > 0) / len(ws)))

# ---------------------------------------------------------------------------
# ENC  (Wright 1990) — properly computed
# ---------------------------------------------------------------------------
def enc(clist):
    counts = Counter(c for c in clist if c in CODON_TABLE and CODON_TABLE[c] != '*')
    family_f = {}
    for aa, syn in AATOCODONS.items():
        nsyn = len(syn)
        if nsyn <= 1:
            continue
        total = sum(counts.get(c, 0) for c in syn)
        if total <= 1:
            continue
        pi_sq = sum((counts.get(c, 0)/total)**2 for c in syn)
        f = (total * pi_sq - 1) / (total - 1)
        family_f.setdefault(nsyn, []).append(f)
    if not family_f:
        return np.nan
    enc_val = 0.0
    for nsyn, vals in family_f.items():
        mean_f = float(np.mean(vals))
        if mean_f > 0:
            enc_val += nsyn / mean_f
    return float(min(enc_val, 61.0))

# ---------------------------------------------------------------------------
# ORF dominance
# ---------------------------------------------------------------------------
def orf_dominance(seq):
    s = ungap(seq)
    if len(s) < 3:
        return 0.0
    best = 0
    for frame in range(3):
        run = best_f = 0
        for i in range(frame, len(s)-2, 3):
            cod = s[i:i+3]
            if cod in STOPS:
                run = 0
            else:
                run += 1
                best_f = max(best_f, run)
        best = max(best, best_f)
    return best / max(1, len(s) // 3)

# ---------------------------------------------------------------------------
# Periodicity / spectral
# ---------------------------------------------------------------------------
def substitution_periodicity(seq1, seq2):
    signal = np.array(
        [1 if a != b else 0 for a, b in zip(seq1, seq2) if a != '-' and b != '-'],
        dtype=float
    )
    if len(signal) < 12:
        return np.nan, np.nan
    fft = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal))
    idx = int(np.argmin(np.abs(freqs - 1/3)))
    total = fft.sum() + 1e-10
    p3 = float(fft[idx] / total)
    psd = fft / total
    ent = float(-np.sum(psd * np.log(psd + 1e-10)))
    return p3, ent

# ---------------------------------------------------------------------------
# Spatial entropy of nonsynonymous substitutions
# ---------------------------------------------------------------------------
def nonsyn_entropy(positions, total_len):
    if not positions or total_len <= 0:
        return 0.0
    counts, _ = np.histogram(positions, bins=10, range=(0, total_len))
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))

# ---------------------------------------------------------------------------
# Translated Protein Features (BLOSUM & Conservation)
# ---------------------------------------------------------------------------
BLOSUM62 = {
    ('W', 'F'): 1, ('L', 'R'): -2, ('S', 'P'): -1, ('V', 'T'): 0, ('Q', 'Q'): 5, 
    ('N', 'A'): -2, ('Z', 'Y'): -2, ('W', 'R'): -3, ('Q', 'A'): -1, ('S', 'D'): 0, 
    ('H', 'A'): -2, ('S', 'H'): -1, ('H', 'H'): 8, ('I', 'D'): -3, ('B', 'N'): 3, 
    ('W', 'A'): -3, ('Y', 'M'): -1, ('G', 'F'): -3, ('B', 'G'): -1, ('B', 'C'): -3, 
    ('Y', 'I'): -1, ('Z', 'V'): -2, ('A', 'A'): 4, ('N', 'M'): -2, ('Z', 'R'): 0, 
    ('T', 'T'): 5, ('W', 'D'): -4, ('C', 'C'): 9, ('Y', 'E'): -2, ('S', 'Z'): 0, 
    ('B', 'A'): -2, ('B', 'Y'): -3, ('I', 'L'): 2, ('W', 'C'): -2, ('H', 'D'): -1, 
    ('N', 'N'): 6, ('I', 'T'): -1, ('C', 'A'): 0, ('B', 'W'): -4, ('W', 'H'): -2, 
    ('S', 'Q'): 0, ('Y', 'A'): -2, ('Z', 'M'): -1, ('N', 'F'): -3, ('H', 'G'): -2, 
    ('M', 'M'): 5, ('I', 'C'): -1, ('Y', 'D'): -3, ('Z', 'F'): -3, ('V', 'Q'): -2, 
    ('B', 'M'): -3, ('B', 'I'): -3, ('Y', 'H'): 2, ('Z', 'D'): 1, ('Z', 'B'): 1, 
    ('W', 'M'): -1, ('C', 'F'): -2, ('B', 'H'): 1, ('W', 'I'): -3, ('C', 'D'): -3, 
    ('S', 'A'): 1, ('H', 'F'): -1, ('I', 'F'): 0, ('B', 'D'): 4, ('V', 'M'): 1, 
    ('B', 'F'): -3, ('Y', 'C'): -2, ('W', 'L'): -2, ('H', 'C'): -3, ('I', 'A'): -1, 
    ('M', 'A'): -1, ('W', 'P'): -4, ('Y', 'N'): -2, ('Z', 'N'): 0, ('V', 'I'): 3, 
    ('N', 'D'): 1, ('Z', 'H'): 0, ('V', 'C'): -1, ('N', 'C'): -3, ('Z', 'C'): -3, 
    ('S', 'R'): -1, ('S', 'E'): 0, ('Y', 'G'): -3, ('I', 'G'): -4, ('V', 'A'): 0, 
    ('Y', 'F'): 3, ('Z', 'A'): -1, ('Y', 'P'): -3, ('N', 'R'): 0, ('Y', 'R'): -2, 
    ('B', 'S'): 0, ('W', 'T'): -2, ('N', 'Q'): 0, ('B', 'R'): -1, ('Y', 'S'): -2, 
    ('Z', 'G'): -2, ('Y', 'T'): -2, ('V', 'G'): -3, ('Y', 'W'): 2, ('B', 'Q'): 0, 
    ('W', 'V'): -3, ('B', 'V'): -3, ('B', 'T'): -1, ('Y', 'Y'): 7, ('I', 'H'): -3, 
    ('B', 'P'): -2, ('V', 'F'): -1, ('N', 'G'): 0, ('M', 'R'): -1, ('C', 'R'): -3, 
    ('T', 'F'): -2, ('N', 'H'): 1, ('B', 'E'): 1, ('S', 'C'): -1, ('V', 'D'): -3, 
    ('W', 'Y'): 2, ('S', 'G'): 0, ('M', 'F'): 0, ('I', 'M'): 1, ('V', 'E'): -2, 
    ('S', 'F'): -2, ('I', 'E'): -3, ('T', 'A'): 0, ('I', 'N'): -3, ('T', 'D'): -1, 
    ('N', 'L'): -3, ('T', 'C'): -1, ('N', 'P'): -2, ('T', 'E'): -1, ('C', 'Q'): -3, 
    ('T', 'G'): -2, ('N', 'T'): 0, ('W', 'G'): -2, ('W', 'S'): -3, ('S', 'S'): 4, 
    ('N', 'W'): -4, ('I', 'P'): -3, ('M', 'G'): -3, ('N', 'Y'): -2, ('T', 'H'): -2, 
    ('N', 'V'): -3, ('I', 'R'): -3, ('T', 'L'): -1, ('N', 'E'): 0, ('M', 'C'): -1, 
    ('C', 'E'): -4, ('T', 'M'): -1, ('C', 'M'): -1, ('W', 'W'): 11, ('I', 'Q'): -3, 
    ('T', 'N'): 0, ('M', 'D'): -3, ('I', 'S'): -2, ('C', 'P'): -3, ('T', 'P'): -1, 
    ('M', 'H'): -2, ('C', 'T'): -1, ('T', 'Q'): -1, ('W', 'N'): -4, ('T', 'R'): -1, 
    ('M', 'E'): -2, ('S', 'M'): -1, ('T', 'S'): 1, ('C', 'G'): -3, ('M', 'L'): 2, 
    ('V', 'H'): -3, ('S', 'N'): 1, ('C', 'L'): -1, ('V', 'N'): -3, ('M', 'N'): -2, 
    ('C', 'H'): -3, ('V', 'L'): 1, ('S', 'L'): -2, ('M', 'P'): -2, ('T', 'W'): -2, 
    ('M', 'Q'): 0, ('T', 'Y'): -2, ('V', 'R'): -3, ('T', 'V'): 0, ('M', 'S'): -1, 
    ('S', 'T'): 1, ('V', 'P'): -2, ('S', 'W'): -3, ('M', 'T'): -1, ('V', 'S'): -2, 
    ('S', 'Y'): -2, ('C', 'S'): -1, ('M', 'W'): -1, ('S', 'V'): -2, ('M', 'Y'): -1, 
    ('V', 'W'): -3, ('V', 'Y'): -1, ('C', 'V'): -1, ('W', 'Q'): -2, ('Z', 'E'): 4, 
    ('Z', 'Q'): 3, ('Z', 'L'): -3, ('W', 'E'): -3, ('Z', 'K'): 1, ('Z', 'S'): 0, 
    ('Z', 'W'): -3, ('Z', 'T'): -1, ('Z', 'P'): -1, ('B', 'K'): 0, ('B', 'L'): -4, 
    ('A', 'C'): 0, ('A', 'E'): -1, ('A', 'D'): -2, ('A', 'G'): 0, ('A', 'F'): -2, 
    ('A', 'I'): -1, ('A', 'H'): -2, ('A', 'K'): -1, ('A', 'M'): -1, ('A', 'L'): -1, 
    ('A', 'N'): -2, ('A', 'Q'): -1, ('A', 'P'): -1, ('A', 'S'): 1, ('A', 'R'): -1, 
    ('A', 'T'): 0, ('A', 'W'): -3, ('A', 'V'): 0, ('A', 'Y'): -2, ('A', 'Z'): -1, 
    ('A', 'B'): -2, ('C', 'B'): -3, ('E', 'A'): -1, ('E', 'C'): -4, ('E', 'B'): 1, 
    ('E', 'E'): 5, ('E', 'D'): 2, ('E', 'G'): -2, ('E', 'F'): -3, ('E', 'I'): -3, 
    ('E', 'H'): 0, ('E', 'K'): 1, ('E', 'M'): -2, ('E', 'L'): -3, ('E', 'N'): 0, 
    ('E', 'Q'): 2, ('E', 'P'): -1, ('E', 'S'): 0, ('E', 'R'): 0, ('E', 'T'): -1, 
    ('E', 'W'): -3, ('E', 'V'): -2, ('E', 'Y'): -2, ('E', 'Z'): 4, ('D', 'A'): -2, 
    ('D', 'C'): -3, ('D', 'B'): 4, ('D', 'E'): 2, ('D', 'D'): 6, ('D', 'G'): -1, 
    ('D', 'F'): -3, ('D', 'I'): -3, ('D', 'H'): -1, ('D', 'K'): -1, ('D', 'M'): -3, 
    ('D', 'L'): -4, ('D', 'N'): 1, ('D', 'Q'): 0, ('D', 'P'): -1, ('D', 'S'): 0, 
    ('D', 'R'): -2, ('D', 'T'): -1, ('D', 'W'): -4, ('D', 'V'): -3, ('D', 'Y'): -3, 
    ('D', 'Z'): 1, ('G', 'A'): 0, ('G', 'C'): -3, ('G', 'B'): -1, ('G', 'E'): -2, 
    ('G', 'D'): -1, ('G', 'G'): 6, ('G', 'F'): -3, ('G', 'I'): -4, ('G', 'H'): -2, 
    ('G', 'K'): -2, ('G', 'M'): -3, ('G', 'L'): -4, ('G', 'N'): 0, ('G', 'Q'): -2, 
    ('G', 'P'): -2, ('G', 'S'): 0, ('G', 'R'): -2, ('G', 'T'): -2, ('G', 'W'): -2, 
    ('G', 'V'): -3, ('G', 'Y'): -3, ('G', 'Z'): -2, ('F', 'A'): -2, ('F', 'C'): -2, 
    ('F', 'B'): -3, ('F', 'E'): -3, ('F', 'D'): -3, ('F', 'G'): -3, ('F', 'F'): 6, 
    ('F', 'I'): 0, ('F', 'H'): -1, ('F', 'K'): -3, ('F', 'M'): 0, ('F', 'L'): 0, 
    ('F', 'N'): -3, ('F', 'Q'): -3, ('F', 'P'): -4, ('F', 'S'): -2, ('F', 'R'): -3, 
    ('F', 'T'): -2, ('F', 'W'): 1, ('F', 'V'): -1, ('F', 'Y'): 3, ('F', 'Z'): -3, 
    ('I', 'B'): -3, ('I', 'Z'): -3, ('I', 'I'): 4, ('H', 'B'): 1, ('H', 'E'): 0, 
    ('H', 'Z'): 0, ('K', 'A'): -1, ('K', 'C'): -3, ('K', 'B'): 0, ('K', 'E'): 1, 
    ('K', 'D'): -1, ('K', 'G'): -2, ('K', 'F'): -3, ('K', 'I'): -3, ('K', 'H'): -1, 
    ('K', 'K'): 5, ('K', 'M'): -1, ('K', 'L'): -2, ('K', 'N'): 0, ('K', 'Q'): 1, 
    ('K', 'P'): -1, ('K', 'S'): 0, ('K', 'R'): 2, ('K', 'T'): -1, ('K', 'W'): -3, 
    ('K', 'V'): -2, ('K', 'Y'): -2, ('K', 'Z'): 1, ('M', 'B'): -3, ('M', 'Z'): -1, 
    ('L', 'A'): -1, ('L', 'C'): -1, ('L', 'B'): -4, ('L', 'E'): -3, ('L', 'D'): -4, 
    ('L', 'G'): -4, ('L', 'F'): 0, ('L', 'I'): 2, ('L', 'H'): -3, ('L', 'K'): -2, 
    ('L', 'M'): 2, ('L', 'L'): 4, ('L', 'N'): -3, ('L', 'Q'): -2, ('L', 'P'): -3, 
    ('L', 'S'): -2, ('L', 'R'): -2, ('L', 'T'): -1, ('L', 'W'): -2, ('L', 'V'): 1, 
    ('L', 'Y'): -1, ('L', 'Z'): -3, ('N', 'B'): 3, ('N', 'Z'): 0, ('Q', 'B'): 0, 
    ('Q', 'C'): -3, ('Q', 'E'): 2, ('Q', 'D'): 0, ('Q', 'G'): -2, ('Q', 'F'): -3, 
    ('Q', 'H'): 0, ('Q', 'K'): 1, ('Q', 'N'): 0, ('Q', 'P'): -1, ('Q', 'R'): 1, 
    ('Q', 'W'): -2, ('Q', 'V'): -2, ('Q', 'Y'): -1, ('Q', 'Z'): 3, ('P', 'A'): -1, 
    ('P', 'C'): -3, ('P', 'B'): -2, ('P', 'E'): -1, ('P', 'D'): -1, ('P', 'G'): -2, 
    ('P', 'F'): -4, ('P', 'I'): -3, ('P', 'H'): -2, ('P', 'K'): -1, ('P', 'M'): -2, 
    ('P', 'L'): -3, ('P', 'N'): -2, ('P', 'Q'): -1, ('P', 'P'): 7, ('P', 'S'): -1, 
    ('P', 'R'): -2, ('P', 'T'): -1, ('P', 'W'): -4, ('P', 'V'): -2, ('P', 'Y'): -3, 
    ('P', 'Z'): -1, ('S', 'B'): 0, ('R', 'A'): -1, ('R', 'B'): -1, ('R', 'E'): 0, 
    ('R', 'D'): -2, ('R', 'G'): -2, ('R', 'F'): -3, ('R', 'H'): 0, ('R', 'K'): 2, 
    ('R', 'N'): 0, ('R', 'Q'): 1, ('R', 'P'): -2, ('R', 'R'): 5, ('R', 'W'): -3, 
    ('R', 'V'): -3, ('R', 'Y'): -2, ('R', 'Z'): 0, ('T', 'B'): -1, ('T', 'Z'): -1, 
    ('W', 'B'): -4, ('W', 'Z'): -3, ('V', 'B'): -3, ('V', 'Z'): -2, ('Y', 'B'): -3, 
    ('Y', 'Z'): -2, ('Z', 'Z'): 4
}

def get_blosum(a, b):
    if (a, b) in BLOSUM62: return BLOSUM62[(a, b)]
    if (b, a) in BLOSUM62: return BLOSUM62[(b, a)]
    return 0

def codon_to_aa_or_gap(codon):
    if len(codon) != 3 or "-" in codon or codon not in CODON_TABLE:
        return None
    aa = CODON_TABLE[codon]
    return None if aa == "*" else aa

def protein_features(c1_list, c2_list):
    """Calculates BLOSUM mean, negative fraction, and longest conserved run."""
    blosum_scores = []
    longest_run = 0
    current_run = 0
    valid_sites = 0
    
    for codon1, codon2 in zip(c1_list, c2_list):
        aa1 = codon_to_aa_or_gap(codon1)
        aa2 = codon_to_aa_or_gap(codon2)

        if aa1 is None or aa2 is None:
            current_run = 0
            continue

        valid_sites += 1
        score = get_blosum(aa1, aa2)
        blosum_scores.append(score)

        if score >= 0:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0

    if valid_sites == 0:
        return np.nan, np.nan, np.nan

    return (
        float(np.mean(blosum_scores)),
        float(np.mean(np.asarray(blosum_scores) < 0)),
        float(longest_run / valid_sites),
    )


def full_protein_features(c1_list, c2_list):
    """All V10 protein-architecture features computed in a single pass."""
    total_columns = len(list(zip(c1_list, c2_list)))  # paired codon columns
    if total_columns == 0:
        return {k: np.nan for k in [
            'aa_blosum62_mean', 'aa_blosum62_negative_frac',
            'aa_longest_conserved_run_norm', 'aa_pairwise_coverage',
            'aa_gap_fraction', 'aa_longest_gap_run_norm',
            'query_internal_stop_count', 'query_internal_stop_fraction',
            'stop_position_relative', 'n_terminal_aa_coverage',
            'c_terminal_aa_coverage', 'terminal_coverage_difference',
            'aa_conserved_block_fraction_6', 'aa_physicochemical_jsd',
            'aa_alignment_missing',
        ]}

    # --- Single-pass over paired codons ---
    blosum_scores = []
    longest_conserved = 0
    current_conserved = 0
    valid_sites = 0
    gap_invalid_columns = 0
    longest_gap = 0
    current_gap = 0

    # For conserved-block-fraction-6
    run_lengths = []

    # For stop-codon detection (query only)
    STOP_CODONS = {'TAA', 'TAG', 'TGA'}
    query_stops = []  # positions of internal stops
    last_valid_query_pos = -1

    # For terminal coverage: track which positions are valid
    position_valid = []

    # AA composition vectors for JSD
    PHYSCHEM = {'A': 0, 'V': 0, 'I': 0, 'L': 0, 'M': 0, 'F': 0, 'W': 0, 'P': 0,  # hydrophobic
                'S': 1, 'T': 1, 'N': 1, 'Q': 1, 'Y': 1, 'H': 1,  # polar
                'K': 2, 'R': 2,  # positive
                'D': 3, 'E': 3,  # negative
                'G': 4, 'C': 4}  # special
    comp1 = np.zeros(5, dtype=np.float64)
    comp2 = np.zeros(5, dtype=np.float64)
    comp1_total = 0
    comp2_total = 0

    # Find last complete query codon position (to exclude terminal stop)
    # A "complete" codon: 3 nt, no gaps, valid ACGT
    VALID_BASES = {'A', 'C', 'G', 'T'}
    query_complete_positions = [
        i for i, (co1, co2) in enumerate(zip(c1_list, c2_list))
        if len(co2) == 3 and '-' not in co2 and set(co2.upper()) <= VALID_BASES
    ]
    last_complete_query_pos = query_complete_positions[-1] if query_complete_positions else -1

    for i, (codon1, codon2) in enumerate(zip(c1_list, c2_list)):
        aa1 = codon_to_aa_or_gap(codon1)
        aa2 = codon_to_aa_or_gap(codon2)

        # Stop-codon check on query (internal only)
        # Terminal stop = the last complete query codon; everything else is internal
        if codon2.upper() in STOP_CODONS and i != last_complete_query_pos:
            query_stops.append(i)

        # AA composition (independent of pairing)
        if aa1 is not None and aa1 in PHYSCHEM:
            comp1[PHYSCHEM[aa1]] += 1
            comp1_total += 1
        if aa2 is not None and aa2 in PHYSCHEM:
            comp2[PHYSCHEM[aa2]] += 1
            comp2_total += 1

        if aa1 is None or aa2 is None:
            # Gap/invalid column — flush any active conserved run BEFORE resetting
            if current_conserved > 0:
                run_lengths.append(current_conserved)
            current_conserved = 0
            gap_invalid_columns += 1
            current_gap += 1
            longest_gap = max(longest_gap, current_gap)
            position_valid.append(False)
            continue

        # Valid paired AA site
        current_gap = 0
        valid_sites += 1
        position_valid.append(True)
        score = get_blosum(aa1, aa2)
        blosum_scores.append(score)

        if score >= 0:
            current_conserved += 1
            longest_conserved = max(longest_conserved, current_conserved)
        else:
            if current_conserved > 0:
                run_lengths.append(current_conserved)
            current_conserved = 0

    # Flush last run
    if current_conserved > 0:
        run_lengths.append(current_conserved)

    # --- Compute all features ---

    # BLOSUM features (Group 0 — V6.1 originals)
    if valid_sites == 0:
        blosum_mean = np.nan
        blosum_neg_frac = np.nan
        conserved_run_norm = np.nan
    else:
        blosum_mean = float(np.mean(blosum_scores))
        blosum_neg_frac = float(np.mean(np.asarray(blosum_scores) < 0))
        conserved_run_norm = float(longest_conserved / valid_sites)

    # Count ref valid AAs for coverage denominator
    ref_valid = sum(1 for c in c1_list if codon_to_aa_or_gap(c) is not None)

    # Group 1: Protein Indel Burden
    aa_pairwise_coverage = float(valid_sites / max(ref_valid, 1))
    aa_gap_fraction = float(gap_invalid_columns / total_columns) if total_columns > 0 else np.nan
    aa_longest_gap_run_norm = float(longest_gap / total_columns) if total_columns > 0 else np.nan

    # Group 2: Stop-Codon Disruption
    query_valid_codons = sum(1 for c in c2_list if len(c) == 3 and '-' not in c)
    q_stop_count = len(query_stops)
    q_stop_frac = float(q_stop_count / max(query_valid_codons, 1))
    # Earliest internal stop position relative to total length
    if query_stops:
        stop_pos_rel = float(query_stops[0] / total_columns)
    else:
        stop_pos_rel = 1.0  # no internal stop = full length

    # Group 3: Terminal Asymmetry
    n_positions = len(position_valid)
    boundary = max(1, int(n_positions * 0.2))
    n_term_valid = sum(position_valid[:boundary])
    c_term_valid = sum(position_valid[max(0, n_positions - boundary):])
    n_term_cov = float(n_term_valid / boundary) if boundary > 0 else np.nan
    c_term_cov = float(c_term_valid / boundary) if boundary > 0 else np.nan
    term_diff = abs(n_term_cov - c_term_cov) if (not np.isnan(n_term_cov) and not np.isnan(c_term_cov)) else np.nan

    # Group 4: Conserved Block Fraction (runs >= 6)
    if valid_sites > 0:
        block_sites = sum(r for r in run_lengths if r >= 6)
        block_frac_6 = float(block_sites / valid_sites)
    else:
        block_frac_6 = np.nan

    # Group 5: Physicochemical JSD
    if comp1_total > 0 and comp2_total > 0:
        p = comp1 / comp1_total
        q = comp2 / comp2_total
        m = 0.5 * (p + q)
        eps = 1e-12
        kl_pm = np.sum(p * np.log2((p + eps) / (m + eps)))
        kl_qm = np.sum(q * np.log2((q + eps) / (m + eps)))
        jsd = float(0.5 * kl_pm + 0.5 * kl_qm)
    else:
        jsd = np.nan

    aa_alignment_missing = float(not np.isfinite(blosum_mean))

    return {
        'aa_blosum62_mean': blosum_mean,
        'aa_blosum62_negative_frac': blosum_neg_frac,
        'aa_longest_conserved_run_norm': conserved_run_norm,
        'aa_pairwise_coverage': aa_pairwise_coverage,
        'aa_gap_fraction': aa_gap_fraction,
        'aa_longest_gap_run_norm': aa_longest_gap_run_norm,
        'query_internal_stop_count': float(q_stop_count),
        'query_internal_stop_fraction': q_stop_frac,
        'stop_position_relative': stop_pos_rel,
        'n_terminal_aa_coverage': n_term_cov,
        'c_terminal_aa_coverage': c_term_cov,
        'terminal_coverage_difference': term_diff,
        'aa_conserved_block_fraction_6': block_frac_6,
        'aa_physicochemical_jsd': jsd,
        'aa_alignment_missing': aa_alignment_missing,
    }

# ---------------------------------------------------------------------------
# Main feature extractor
# ---------------------------------------------------------------------------
def extract_features(seq1, seq2, exon_number=None, total_exons=None):
    seq1 = clean_seq(seq1)
    seq2 = clean_seq(seq2)
    c1 = codons(seq1)
    c2 = codons(seq2)
    L = min(len(c1), len(c2))
    c1, c2 = c1[:L], c2[:L]

    if L == 0:
        return {k: np.nan for k in FEATURE_ORDER}

    transitions = transversions = 0
    nonsyn_pos = []
    g_scores = []
    pol_pres = pol_tot = 0
    ff_tot = ff_match = 0
    valid_gc3_1 = valid_gc3_2 = gc3_1 = gc3_2 = 0
    cpg_tot = cpg_tpg = 0
    intact_stretches = []
    cur_stretch = 0

    for i in range(min(len(seq1), len(seq2)) - 1):
        if seq1[i:i+2] == 'CG':
            cpg_tot += 1
            if seq2[i:i+2] in ('TG', 'CA'):
                cpg_tpg += 1

    for i, (cod1, cod2) in enumerate(zip(c1, c2)):
        if len(cod1) != 3 or len(cod2) != 3:
            continue
        if cod1 in FOURFOLD and '-' not in cod1 and '-' not in cod2:
            ff_tot += 1
            if cod1[2] == cod2[2]:
                ff_match += 1
        if '-' not in cod1:
            valid_gc3_1 += 1
            gc3_1 += int(cod1[2] in 'GC')
        if '-' not in cod2:
            valid_gc3_2 += 1
            gc3_2 += int(cod2[2] in 'GC')
        if cod2 in STOPS or ('-' in cod2 and cod2.count('-') % 3 != 0):
            intact_stretches.append(cur_stretch)
            cur_stretch = 0
        else:
            cur_stretch += 1
        if '-' not in cod1 and '-' not in cod2 and cod1 in CODON_TABLE and cod2 in CODON_TABLE:
            aa1, aa2 = CODON_TABLE[cod1], CODON_TABLE[cod2]
            for b1, b2 in zip(cod1, cod2):
                if b1 != b2:
                    if is_transition(b1, b2):
                        transitions += 1
                    else:
                        transversions += 1
            if aa1 != aa2:
                nonsyn_pos.append(i)
                g_scores.append(grantham_dist(aa1, aa2))
                p1, p2 = POLARITY.get(aa1), POLARITY.get(aa2)
                if p1 == p2 and p1 not in (None, 'unknown', 'stop'):
                    pol_pres += 1
                pol_tot += 1
    intact_stretches.append(cur_stretch)

    ka, ks, kaks = nei_gojobori_kaks(c1, c2)
    kaks_var, kaks_max = sliding_kaks_stats(c1, c2)
    d4v = fourfold_transversion_distance(c1, c2)
    cai1, cai2 = cai(c1), cai(c2)
    enc1, enc2 = enc(c1), enc(c2)
    od1, od2   = orf_dominance(seq1), orf_dominance(seq2)
    p3, sent   = substitution_periodicity(seq1, seq2)

    # align_longest_ungapped normalized by alignment length (CESAR artefact aware)
    paired = ''.join('x' if a != '-' and b != '-' else ' ' for a, b in zip(seq1, seq2))
    longest_run = max((len(s) for s in paired.split()), default=0)
    align_len   = min(len(seq1), len(seq2))

    ungap1 = len(ungap(seq1))
    ungap2 = len(ungap(seq2))

    # Number of aligned codon pairs usable by the v4 RNN.  This is part of
    # the feature contract used when dl_orthology_model_v4.pth was trained.
    n_valid = sum(1 for c1, c2 in zip(c1, c2) if '-' not in c1 and '-' not in c2)
    
    aa_blosum_mean, aa_blosum_neg_frac, aa_run_norm = protein_features(c1, c2)
    pf = full_protein_features(c1, c2)
    aa_alignment_missing = pf['aa_alignment_missing']

    return {
        'kmer4_cosine':              kmer_cosine(seq1, seq2, 4),
        'transition_ratio':          transitions / max(1, transitions + transversions),
        'cai_ratio':                 cai2 / max(0.001, cai1) if not (np.isnan(cai1) or np.isnan(cai2)) else np.nan,
        'gc_diff_overall':           abs(gc_content(seq1) - gc_content(seq2)) if not np.isnan(gc_content(seq1)) else np.nan,
        'enc_diff':                  abs(enc1 - enc2) if not (np.isnan(enc1) or np.isnan(enc2)) else np.nan,
        'rscu_distance':             rscu_distance(c1, c2),
        'gc3_diff':                  abs(gc3_1/max(1, valid_gc3_1) - gc3_2/max(1, valid_gc3_2)),
        'four_fold_id':              ff_match / max(1, ff_tot),
        'd4v':                       d4v,
        'grantham_mean':             float(np.mean(g_scores)) if g_scores else 0.0,
        'grantham_max':              float(np.max(g_scores))  if g_scores else 0.0,
        'orf_dominance_diff':        abs(od1 - od2),
        'ka':                        ka,
        'ks':                        ks,
        'kaks_ratio':                kaks,
        'kaks_window_variance':      kaks_var,
        'pct_intact_orf':            max(intact_stretches) / max(1, L),
        'nonsyn_spatial_entropy':    nonsyn_entropy(nonsyn_pos, L),
        'polarity_preserving_frac':  pol_pres / pol_tot if pol_tot > 0 else 1.0,
        'cpg_tpg_rate':              cpg_tpg / max(1, cpg_tot),
        'period3_power':             p3   if p3   is not None else np.nan,
        'spectral_entropy':          sent if sent is not None else np.nan,
        'exon_position_relative':    exon_number / total_exons if (exon_number is not None and total_exons not in (None, 0)) else np.nan,
        'align_longest_ungapped_norm': longest_run / align_len if align_len > 0 else np.nan,
        'pct_cds_retained':          ungap2 / max(1, ungap1),
        'aa_freq_cosine':            aa_freq_cosine(c1, c2),
        'n_valid_codons':            n_valid,
        'exon_length_ratio':         ungap1 / max(1, ungap2),
        'max_kaks_window':           kaks_max,
        # V10: All protein-architecture features
        'aa_blosum62_mean':              pf['aa_blosum62_mean'],
        'aa_blosum62_negative_frac':     pf['aa_blosum62_negative_frac'],
        'aa_longest_conserved_run_norm': pf['aa_longest_conserved_run_norm'],
        'aa_pairwise_coverage':          pf['aa_pairwise_coverage'],
        'aa_gap_fraction':               pf['aa_gap_fraction'],
        'aa_longest_gap_run_norm':       pf['aa_longest_gap_run_norm'],
        'query_internal_stop_count':     pf['query_internal_stop_count'],
        'query_internal_stop_fraction':  pf['query_internal_stop_fraction'],
        'stop_position_relative':        pf['stop_position_relative'],
        'n_terminal_aa_coverage':        pf['n_terminal_aa_coverage'],
        'c_terminal_aa_coverage':        pf['c_terminal_aa_coverage'],
        'terminal_coverage_difference':  pf['terminal_coverage_difference'],
        'aa_conserved_block_fraction_6': pf['aa_conserved_block_fraction_6'],
        'aa_physicochemical_jsd':        pf['aa_physicochemical_jsd'],
        'aa_alignment_missing':          aa_alignment_missing,
    }

# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------
def infer_total_exons(df):
    if 'exon_number' in df.columns and 'transcript_id' in df.columns:
        return df.groupby('transcript_id')['exon_number'].transform('max')
    return pd.Series([np.nan] * len(df))

def process_file_to_npz(infile, outfile):
    print(f'Reading {infile} ...')
    df = pd.read_csv(infile)
    for col in ('ref_seq', 'query_seq', 'label'):
        if col not in df.columns:
            raise ValueError(f'Missing required column: {col}')
    if 'total_exons' not in df.columns:
        df['total_exons'] = infer_total_exons(df)

    X_rows, y_list, groups = [], [], []
    total = len(df)
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        feats = extract_features(
            row.ref_seq, row.query_seq,
            getattr(row, 'exon_number', None),
            getattr(row, 'total_exons', None),
        )
        X_rows.append([feats[k] for k in FEATURE_ORDER])
        y_list.append(row.label)
        groups.append(getattr(row, 'transcript_id', idx))
        if idx % 10000 == 0:
            print(f'  {idx}/{total}')

    X = np.array(X_rows, dtype=np.float32)
    y = np.array(y_list, dtype=np.int8)
    np.savez_compressed(
        outfile,
        X=X, y=y,
        features=np.array(FEATURE_ORDER, dtype=object),
        groups=np.array(groups, dtype=object),
    )
    print(f'Saved {outfile}  shape={X.shape}')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='train_cleaned.csv')
    p.add_argument('--test',  default='test_cleaned.csv')
    p.add_argument('--outdir', default='.')
    args = p.parse_args()
    od = Path(args.outdir)
    od.mkdir(parents=True, exist_ok=True)
    process_file_to_npz(args.train, od / 'train.npz')
    if Path(args.test).exists():
        process_file_to_npz(args.test, od / 'test.npz')

if __name__ == '__main__':
    main()
