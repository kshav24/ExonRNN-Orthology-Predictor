# 4-Quadrant & Negative-Mode Strand Verification Report

- **Alignment:** `/mnt/c/work/profiler_testing/5species_maf/5species.bb` (`hg38` -> `mm10`)
- **Overall Gate:** **PASS**

## Positive Quadrants (`ref_strand`, `query_strand`)

| Quadrant | Transcript | Exons | AA Identity | Ref %3==0 | Internal Stops | ATG/Stop OK | Inverted Ctrl AA ID (Stops) | Status |
|---|---|---|---:|---|---:|---|---|---|
| (+, +) | ENST00000373031 | 7/7 | 0.9620 | True | 0 | True/True | 0.2247 (0) | **PASS** |
| (+, -) | ENST00000341376 | 9/9 | 0.9971 | True | 0 | True/True | 0.1475 (7) | **PASS** |
| (-, +) | ENST00000373020 | 7/7 | 0.9306 | True | 0 | True/True | 0.1755 (0) | **PASS** |
| (-, -) | ENST00000002165 | 7/7 | 0.8121 | True | 0 | True/True | 0.1866 (0) | **PASS** |

## Negative-Mode Opposite-Strand Combos (`ref_strand`, `locus_strand`, `query_strand`)

| Combo | Ref Transcript | Locus Transcript | Neg-Mode Exons | Locus 5'->3' AA ID | Locus ATG/Stop OK | Status |
|---|---|---|---:|---:|---|---|
| (-, +, +) | ENST00000373020 | ENST00000373031 | 7 | 0.9620 | True | **PASS** |
| (-, +, -) | ENST00000373020 | ENST00000341376 | 7 | 0.9971 | True | **PASS** |
| (+, -, +) | ENST00000373031 | ENST00000373020 | 7 | 0.9306 | True | **PASS** |
| (+, -, -) | ENST00000373031 | ENST00000002165 | 7 | 0.8121 | True | **PASS** |
