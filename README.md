# ExonRNN Orthology Predictor

ExonRNN is an exon-resolution recurrent neural orthology predictor and 4-layer
**Orthology Gate** for any aligned coding-sequence or exon-level alignment
input (whether produced by whole-genome projection tools such as CESAR or TOGA,
exon-based orthology callers, or custom pairwise and multi-species CDS
alignments). It can be integrated directly into comparative genomics workflows
such as [`geneloss_pipeline`](https://github.com/kshav24/geneloss_pipeline) or
run upstream of gene-loss calling and evolutionary selection analyses (e.g.,
HyPhy `RELAX`, `aBSREL`, `BUSTED`, or `PAML`) to distinguish true 1:1 orthologs
from paralog misprojections, localized chimeric exons, tandem-family
ambiguities, and sister-taxon copy switches.

Two pretrained models are bundled:

- `models/exonrnn_orthology.pth` (`--model orthology`, default): combines
  exon-level sequence, reading-frame, and 4D evolutionary-clock FiLM features
  with competitive Human MANE `diamond blastp` paralog margins.
- `models/exonrnn_sequence_only.pth` (`--model sequence-only`): scores purely
  from aligned coding sequences and evolutionary clocks with no external binary
  dependencies.

## Exon-Resolution Orthology Scoring

Unlike gene-level classifiers that collapse an entire alignment into a single
summary vector, `ExonRNN` processes the ordered sequence of exons with a
bidirectional GRU and a dedicated per-exon classification head (`exon_head`)
alongside length-masked attention pooling:

- **Joint transcript and per-exon probabilities:** Every gene model receives
  both a transcript-level orthology probability (`p_transcript`) and per-exon
  probabilities (`p_exons`, summarized in the audit output via `min_exon_p` and
  `delta_paralog_min_exon`).
- **Localized chimeric-exon detection and masking:** Exon-level scoring enables
  `OrthologyGate` to pinpoint single- or few-exon paralog jumps inside an
  otherwise orthologous gene (`MASK_CHIMERIC_EXON`, reporting exact 1-based
  `mask_exons` indices) without discarding the entire locus, while protecting
  conserved exons (`>= 0.85` aligned nucleotide or amino-acid identity) from
  false masking.
- **Internal deletions vs. terminal truncation:** Internal pure-gap (`---`)
  exons flanked on both sides by aligned coding exons are preserved as genuine
  exon-deletion evidence, whereas 5' and 3' terminal pure-`---` truncation
  artifacts are stripped prior to feature extraction so boundary assembly gaps
  never bias orthology scores.

## What The Tool Does

For each aligned transcript-species gene model, ExonRNN and `OrthologyGate`:

1. Sorts exons by `exon_number`, strips leading and trailing pure-`---`
   terminal truncation rows, and retains internal exon deletions.
2. Computes exon-level sequence, compositional, reading-frame, indel, internal
   PTC, and nucleotide/amino-acid identity metrics plus macroscopic structural
   invariants.
3. (In `orthology` mode) Queries translated query CDS against
   `models/human_mane_proteins.dmnd` using two-pass `diamond blastp`
   (`--sensitive`, with `--masking 0` fallback on zero-hit queries) aggregated to
   canonical `ENSG` gene IDs.
4. Calibrates 4D evolutionary clocks `[d_K2P, d_relative, d_aa, d_aa_relative]`
   against `models/species_clock_table.json` (`121` mammalian assemblies,
   prevalence-safe).
5. **Layer 1 (`ExonRNN`):** Scores transcript-level orthology probability
   `p_transcript` and per-exon probabilities `p_exons`.
6. **Layer 2 (Chimera Masking):** Flags localized chimeric exons
   (`MASK_CHIMERIC_EXON`) while protecting conserved exons with aligned
   nucleotide or amino-acid identity `>= 0.85`.
7. **Layer 3 (Paralog & Tandem Guard):** Rejects paralog misprojections
   (`REJECT_PARALOG`) and holds ambiguous tandem/co-ortholog families
   (`HOLD_TANDEM_REVIEW`).
8. **Layer 4 (Pruned Sister-Taxon `dS` Consistency):** When a species tree and
   aligned CDS are supplied, prunes Layer 1–3 `REJECT_PARALOG` decoy tips,
   flags sister pairs exceeding `3.0x` background 4-fold `dS` rate, and uses
   3-taxon cousin triangulation (`>= 1.5x` asymmetry) to isolate only the
   outlier tip as `HOLD_SISTER_COPY_SWITCH`.

## Installation And External Tools

Python `>= 3.10` is required. Install Python dependencies from the repository
root:

```bash
pip install -r requirements.txt
```

External CLI tool:

- `diamond` (`>= 2.1`): required on `PATH` (or passed via `--diamond-bin`) when
  running `--model orthology`. If the bundled `.dmnd` index was built by a
  different DIAMOND version, ExonRNN automatically rebuilds a temporary index
  from `models/human_mane_proteins.fa` at runtime.
- `--model sequence-only` requires **no** external binaries.

Verify model and reference asset checksums:

```bash
cd models && sha256sum -c SHA256SUMS.txt
```

## Quick Start

Score the bundled aligned exon sample CSV using the sequence-only model (no
`diamond` needed):

```bash
python3 predict_orthology.py \
  --input-csv examples/sample_aligned_exons.csv \
  --model sequence-only \
  --mode strict \
  --output sample_exons_audit.tsv
```

Score with the full competitive Human MANE proteome gate (`diamond` on `PATH`):

```bash
python3 predict_orthology.py \
  --input-csv examples/sample_aligned_exons.csv \
  --model orthology \
  --mode strict \
  --output sample_exons_orthology_audit.tsv
```

Score an aligned multi-species CDS FASTA directly (with Layer 4 sister-taxon
`dS` checking enabled via the bundled mammalian species tree):

```bash
python3 predict_orthology.py \
  --input-fasta examples/sample_aligned_cds.fa \
  --reference hg38 \
  --transcript ENST00000000001 \
  --use-default-tree \
  --model sequence-only \
  --mode balanced \
  --output sample_cds_audit.tsv
```

## Input Formats

### Exon Alignment CSV (`--input-csv`)

Tab- or comma-separated CSV with one row per `(gene_model_id, exon_number)`:

```text
transcript_id,species,exon_number,ref_seq,query_seq[,gene_model_id,label]
```

- `transcript_id`: Human reference transcript ID (`ENST...`; `.version` and
  composite suffixes are normalized automatically).
- `species`: assembly identifier (e.g. `rn6`, `mm10`, `ornAna2`). Matched
  against `models/species_clock_table.json` (`121` assemblies); unmapped
  assemblies fall back to batch `p25(d_K2P)` with a warning when `N < 500`, or
  use `--d-genome` / `--d-aa-genome` overrides.
- `exon_number`: 1-based coding exon index in transcript orientation.
- `ref_seq`, `query_seq`: aligned CDS strings (gaps `-` preserved).
- `gene_model_id` (optional): synthesized automatically per
  `(transcript_id, species)` instance if omitted.
- `label` (optional): ignored during inference; defaults to `1`.

### Aligned Multi-Species CDS FASTA (`--input-fasta`)

Standard aligned CDS FASTA containing a reference sequence (`--reference hg38`)
and one record per query assembly (`>mm10`, `>rn6`, etc.). Optionally pass
`--exon-lengths len1,len2,...` to split the CDS into exons, and `--tree` or
`--use-default-tree` (`models/mammalian_species_tree.nh`) to enable Layer 4
sister-taxon `dS` checks.

## CLI Options And Gate Actions

### Operating Modes

| Mode | `PASS_ORTHOLOG` Cutoff | Intended Downstream Use |
| :--- | :--- | :--- |
| `strict` (default) | `p_transcript >= 0.80` | Pre-HyPhy `RELAX` / positive-selection filtering where false paralog inclusion must be minimized |
| `balanced` | `p_transcript >= 0.50` | General 1:1 ortholog retention and proteome catalog screening |

### Decision Priority (`exonrnn/orthology_gate.py`)

| Priority | Action | Trigger Condition |
| :--- | :--- | :--- |
| 1 | `REJECT_PARALOG` | `p_transcript < 0.25` (`LOW_CONFIDENCE_DECOY`) |
| 2 | `REJECT_PARALOG` | `has_diamond_hits` and `best_paralog_bitscore >= 50.0` and `delta_paralog_whole < -0.15` (`PARALOG_MISPROJECTION`) |
| 3 | `MASK_CHIMERIC_EXON` | `1 <= len(mask_exons) <= max_mask` on exons with aligned `max(nt_id, aa_id) < 0.85` (`LOCALIZED_CHIMERA_EXONS_*`) |
| 4 | `HOLD_SISTER_COPY_SWITCH` | Pruned Layer-4 sister 4-fold `dS` ratio `>= 3.0` (`ds_obs >= 0.05`) unresolvable as clean by 3-taxon cousin triangulation (`>= 1.5x`) |
| 5 | `HOLD_TANDEM_REVIEW` | `is_tandem_family_caution >= 0.5` with `-0.15 <= delta_whole <= 0.05`, or `dup_vs_spec_ratio >= 0.95` in that window |
| 6 | `HOLD_BORDERLINE_REVIEW` | `0.25 <= p_transcript < pass_cutoff` (`0.80` in `strict`, `0.50` in `balanced`) |
| 7 | `PASS_ORTHOLOG` | Passed all 4 layers above `pass_cutoff` |

## Output Format

`predict_orthology.py` writes an 18-column tab-separated file combining
transcript-level confidence (`p_transcript`, `tier`, `d_k2p`, `d_aa`,
`delta_paralog_whole`), exon-resolution diagnostics (`min_exon_p`,
`delta_paralog_min_exon`, `mask_exons`), and Layer 3/4 gate decisions:

```text
gene_model_id    transcript_id    species    p_transcript    tier    d_k2p    d_aa    delta_paralog_whole    delta_paralog_min_exon    dup_vs_spec_ratio    best_paralog_bitscore    is_tandem_family_caution    min_exon_p    mask_exons    sister_ds_ratio    mode    action    reason
```

## Benchmark Results

Full per-sample predictions and machine-readable summaries are provided in
`results/` (`results/benchmark_summary.json`), and all 6 raw Ensembl validation
datasets are bundled in `benchmarks/ensembl_validation/`.

### Disjoint Test And 6-Species Ensembl Benchmarks (`exonrnn_orthology`)

| Benchmark Slice | `N` (`Pos / Neg`) | `AUC` | `F1 @0.50` | `FPR @0.50` | `F1 @0.80` | `FPR @0.80` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `curated_placental` | `10,128` (`6,230 / 3,898`) | `0.99991` | `0.99855` | `0.026%` (`1 FP`) | `0.98170` | `0.026%` (`1 FP`) |
| `non_placental` | `5,794` (`4,265 / 1,529`) | `0.98577` | `0.96248` | `3.205%` (`49 FP`) | `0.86553` | `0.523%` (`8 FP`) |
| `rn6` (Rat) | `1,933` (`961 / 972`) | `1.00000` | `1.00000` | `0.000%` (`0 FP`) | `0.97493` | `0.000%` (`0 FP`) |
| `bisBis1` (Bison) | `1,942` (`983 / 959`) | `0.99992` | `0.99796` | `0.104%` (`1 FP`) | `0.97872` | `0.104%` (`1 FP`) |
| `myoLuc2` (Microbat) | `1,910` (`981 / 929`) | `0.99994` | `0.99949` | `0.108%` (`1 FP`) | `0.96954` | `0.000%` (`0 FP`) |
| `phyCat1` (Sperm whale) | `1,968` (`975 / 993`) | `0.99894` | `0.99019` | `0.302%` (`3 FP`) | `0.95620` | `0.201%` (`2 FP`) |
| `monDom5` (Opossum) | `1,899` (`966 / 933`) | `0.99715` | `0.98199` | `2.465%` (`23 FP`) | `0.92554` | `0.857%` (`8 FP`) |
| `ornAna2` (Platypus) | `1,582` (`794 / 788`) | `0.96749` | `0.92658` | `6.853%` (`54 FP`) | `0.83393` | `2.157%` (`17 FP`) |
| **`ensembl_6sp_pooled`** | **`11,234` (`5,660 / 5,574`)** | **`0.99742`** | **`0.98453`** | **`1.471%` (`82 FP`)** | **`0.94491`** | **`0.502%` (`28 FP`)** |

### Strict `<30%` Sequence-Identity Generalization

| Subset (`max_pid < 30%`) | `N` (`Pos / Neg`) | `AUC` | `F1 @0.50` | `FPR @0.50` | `F1 @0.80` | `FPR @0.80` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `curated_placental` | `3,996` (`2,778 / 1,218`) | `0.99979` | `0.99946` | `0.082%` | `0.99165` | `0.082%` |
| `non_placental` | `2,374` (`1,825 / 549`) | `0.98985` | `0.97469` | `3.279%` | `0.91163` | `0.729%` |
| `ensembl_6sp_pooled` | `4,523` (`2,617 / 1,906`) | `0.99873` | `0.98970` | `1.626%` | `0.97163` | `0.577%` |
| `ornAna2` | `630` (`365 / 265`) | `0.98112` | `0.94952` | `7.547%` | `0.90616` | `3.019%` |

### Stratified `mm10` Full-Proteome Catalog (`N = 88,866`) & 94-Mammal Skin Replay

- **Mouse proteome (`results/mouse_proteome_catalog_predictions.tsv`):**
  `ortholog_one2one` retains `94.36%` (`N=78,745`) overall and `93.65%`
  (`N=46,367`) on held-out genes (`balanced` PASS), while `ortholog_many2many`
  is filtered to `7.30%` (`N=4,359`) overall and `5.76%` (`N=4,271`) held-out.
- **94-mammal skin replay (`results/mammalian_skin_*.tsv`):** `ALOX12B`
  cetacean misprojections `6/6 REJECT_PARALOG`; `PLA2G2F` isolates `HLturTru3`
  (`74.05x`, `HOLD_SISTER_COPY_SWITCH`) while keeping `HLorcOrc1` clean; `AWAT2`
  prunes `HLbosInd1` (`REJECT_PARALOG`) with `0` collateral holds on clean
  bovids; `Bats:SERPINB7` isolates `HLpteVam2` (`6.23x`) while `pteAle1` passes;
  `LPIN1` passes `88/88` aligned species; `POF1B` passes `148/148`; `CLDN1`
  has `0` pinniped Exon-2 false masks.

## Repository Layout

```text
.
├── README.md
├── requirements.txt
├── predict_orthology.py
├── exonrnn/
│   ├── __init__.py
│   ├── exon_metrics.py
│   ├── features.py
│   ├── model.py
│   └── orthology_gate.py
├── models/
│   ├── SHA256SUMS.txt
│   ├── ensg_to_enst.tsv
│   ├── enst_to_meta.tsv
│   ├── exonrnn_orthology.pth
│   ├── exonrnn_sequence_only.pth
│   ├── human_mane_proteins.dmnd
│   ├── human_mane_proteins.fa
│   ├── human_self_paralogs.tsv
│   ├── mammalian_species_tree.nh
│   └── species_clock_table.json
├── examples/
│   ├── sample_aligned_cds.fa
│   └── sample_aligned_exons.csv
├── benchmarks/
│   └── ensembl_validation/
│       ├── bisBis1.csv
│       ├── monDom5.csv
│       ├── myoLuc2.csv
│       ├── ornAna2.csv
│       ├── phyCat1.csv
│       └── rn6.csv
├── results/
│   ├── benchmark_summary.json
│   ├── curated_placental_test_predictions.tsv
│   ├── ensembl_6species_predictions.tsv
│   ├── mammalian_sebum_controls.tsv
│   ├── mammalian_skin_audit_predictions.tsv
│   ├── mammalian_skin_paralog_controls.tsv
│   ├── mouse_proteome_catalog_predictions.tsv
│   └── non_placental_test_predictions.tsv
└── tests/
    └── test_orthology_gate.py
```

## Testing

Run the full unit and end-to-end CLI test suite:

```bash
python3 -m unittest discover -s tests -v
```

## Notes And Scope

- This public release provides standalone inference, pretrained checkpoints,
  6-species Ensembl validation inputs, and manuscript benchmark results.
- Use `--mode strict` (`p_transcript >= 0.80`) before HyPhy `RELAX` or
  branch-site selection scans, particularly on monotreme/marsupial assemblies
  (`ornAna2` residual FPR drops from `6.853%` at `t=0.50` to `2.157%` at
  `t=0.80`).
- Layer-2 chimera masking and Layer-4 sister-`dS` holds remain intentionally
  conservative on short `<85%`-identity exons in paralog-rich families
  (`KLK7`, `KRT15/27/28`) and ultra-short cetacean sister branches (`ELOVL4`,
  `TRIM29`).
