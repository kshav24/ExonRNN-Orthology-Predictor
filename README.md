# ExonRNN Orthology Predictor (V13.1)

This repository contains the locked V13.1 release of **ExonRNN** and its 4-layer **OrthologyGate**, together with the fixed CESAR training-data pipeline and 6-species Ensembl validation benchmarks. It is designed to sit directly downstream of CESAR multi-exon realignment (such as [`geneloss_pipeline`](https://github.com/kshav24/geneloss_pipeline)) and upstream of `GeneLossCaller` or HyPhy `RELAX` to filter paralog misprojections, localized chimeric exons, tandem family ambiguity, and sister-taxon copy switches before selection or gene-loss inference.

Two frozen checkpoints are included:

- `checkpoints/v13b_balanced_best.pth` (`V13-B_Balanced`): Primary 1:1 / strict-gate model combining exon-level alignment, reading-frame, 4D evolutionary-clock FiLM features, and competitive Human MANE `diamond blastp` paralog margins.
- `checkpoints/v13a_unified_best.pth` (`V13-A_Unified`): Sequence-only catalog model without competitive proteome scoring.

Terminal pure-gap (`---`) exon rows introduced by 5' or 3' assembly/projection truncation are stripped prior to feature extraction and `total_exons` calculation, whereas internal pure-gap exons (flanked on both sides by aligned coding exons) are retained as genuine biological exon-deletion evidence.

## What The Pipeline Does

For each transcript-species gene model, the V13.1 profiler and `OrthologyGate`:

1. Sorts exon alignments by `exon_number`, strips leading and trailing pure-`---` terminal truncation artifacts, and preserves internal deleted exons.
2. Computes 25/26 exon-level features (reading-frame retention, K2P, Ka/Ks, codon usage, frame-preserving vs frameshifting indels, internal PTCs, and aligned nucleotide/amino-acid identities) plus macroscopic structural invariants.
3. Queries translated query CDS against `checkpoints/human_mane_proteins.dmnd` using two-pass `diamond blastp` (`--sensitive`, with `--masking 0` fallback for zero-hit low-complexity queries) aggregated to canonical `ENSG` gene IDs.
4. Calibrates 4D evolutionary clocks `[d_K2P, d_relative, d_aa, d_aa_relative]` using the precomputed neutral `checkpoints/species_clock_table.json` (`121` mammalian assemblies, prevalence-safe).
5. **Layer 1 (`V13ExonRNN`):** Scores transcript-level orthology probability `p_transcript` and per-exon probabilities `p_exons`.
6. **Layer 2 (Chimera Masking):** Flags localized chimeric exons (`MASK_CHIMERIC_EXON`) while blocking masking on any exon with aligned nucleotide or amino-acid identity `>= 0.85`.
7. **Layer 3 (Competitive Paralog & Tandem Guard):** Rejects paralog misprojections (`p_transcript < 0.25` or `best_paralog_bitscore >= 50.0` with `delta_paralog_whole < -0.15`) and holds ambiguous tandem/co-ortholog families (`HOLD_TANDEM_REVIEW`).
8. **Layer 4 (Pruned Sister-Taxon `dS` Consistency):** Excludes Layer 1–3 `REJECT_PARALOG` decoy tips from the tree, detects sister pairs exceeding `3.0x` background 4-fold `dS` rate (`min_ds_obs >= 0.05`), and applies 3-taxon cousin triangulation (`>= 1.5x` asymmetry) to isolate only the outlier tip as `HOLD_SISTER_COPY_SWITCH`.

## Repository Layout

```text
.
├── README.md
├── RELEASE_MANIFEST.json
├── RELEASE_SHA256SUMS.txt
├── requirements.txt
├── checkpoints/
│   ├── ensg_to_enst.tsv
│   ├── enst_to_meta.tsv
│   ├── human_mane_proteins.dmnd
│   ├── human_mane_proteins.fa
│   ├── human_self_paralogs.tsv
│   ├── species_clock_table.json
│   ├── tree_hg38_assembly_120mammal.nh
│   ├── v13a_unified_best.pth
│   └── v13b_balanced_best.pth
├── code/
│   ├── build_release_v13_1_locked.py
│   ├── exon_confidence_profiler_v12_fixed.py
│   ├── orthology_gate.py
│   ├── run_phase5_1_followup_audit.py
│   ├── run_phase5_1_polish.py
│   ├── run_phase5_2_bugfix.py
│   ├── run_phase5_forensic_eval.py
│   ├── test_orthology_gate.py
│   ├── train_v13.py
│   ├── v13_features.py
│   └── v13_model.py
├── data/
│   └── ensembl_validation/
│       ├── raw_validation_data_bisBis1.csv
│       ├── raw_validation_data_monDom5.csv
│       ├── raw_validation_data_myoLuc2.csv
│       ├── raw_validation_data_ornAna2.csv
│       ├── raw_validation_data_phyCat1.csv
│       └── raw_validation_data_rn6.csv
├── dl_model/
│   ├── extract_features_minimal.py
│   └── v12/
│       └── train_v12_fresh.py
├── raw_predictions/
│   ├── curated_placental_disjoint_preds.tsv
│   ├── ensembl_6sp_preds.tsv
│   ├── mm10_catalog_preds.tsv
│   ├── non_placental_disjoint_preds.tsv
│   ├── skin_3216_strict_and_balanced.tsv
│   ├── skin_alox12b_pla2g2f.tsv
│   └── skin_sebum_controls.tsv
├── scripts/
│   ├── build_human_proteome.py
│   ├── run_phase0_audit.py
│   ├── run_phase2_quickwins_and_baselines.py
│   └── run_v13_master_pipeline.sh
├── splits/
│   └── v13_zero_leakage_manifest.json
└── training_data_pipeline/
    ├── STRAND_VERIFICATION_REPORT.md
    ├── alignment_parser.py
    ├── assembly_config.py
    ├── cesar_runner.py
    ├── clean_raw_dataset.py
    ├── family_split.py
    ├── generate_training_data.py
    ├── queryExon.py
    ├── refExon.py
    ├── stage1_build_cesar_inputs.py
    ├── stage2_run_cesar_tower.py
    ├── strand_verification_report.json
    ├── test_pipeline_unit.py
    ├── test_strand_orientations.py
    └── utils.py
```

## External Tools And Installation

Python `>= 3.10` is required. Install Python dependencies from the repository root:

```bash
pip install -r requirements.txt
```

External CLI dependencies:

- `diamond` (`>= 2.1`): required on `PATH` (or passed via `diamond_bin=...`) for Stage `V13-B` competitive Human MANE proteome scoring.
- `cesar`, `twoBitToFa`, `mafExtract`: only required if regenerating raw exon alignment CSVs from scratch via `training_data_pipeline/`.

Verify integrity of the 29 locked release artifacts:

```bash
sha256sum -c RELEASE_SHA256SUMS.txt
```

## Required Inputs

### Exon Alignment CSV

Feature extraction (`code/v13_features.py`) expects an exon-level CSV with one row per `(gene_model_id, exon_number)`:

```text
gene_model_id    transcript_id    species    exon_number    ref_seq    query_seq    label
```

- `gene_model_id`: unique identifier per transcript-species projection (e.g. `ENST00000000442_rn6_ortho_0`).
- `transcript_id`: Human reference transcript ID (`ENST...`); composite suffixes (`__...`) and `.version` suffixes are normalized internally by `normalize_tid()`.
- `species`: assembly identifier matching `checkpoints/species_clock_table.json` when available (e.g. `rn6`, `mm10`, `ornAna2`).
- `exon_number`: 1-based coding exon index in transcript orientation.
- `ref_seq`, `query_seq`: aligned CDS strings (gaps `-` preserved). Terminal pure-`---` rows are stripped before feature extraction; internal pure-`---` rows are scored as deleted exons.
- `label`: optional binary ground truth (`1` = 1:1 ortholog, `0` = paralog decoy; defaults to `1` during unlabeled inference).

### Precomputed Neutral Species Clock Table

`checkpoints/species_clock_table.json` stores neutral background evolutionary distances `(d_genome, d_aa_genome)` for `121` mammalian assemblies:

- `7` Train-split assemblies (`bosTau8`, `canFam3`, `equCab2`, `mm10`, `monDom5`, `ornAna1`, `sarHar1`) use empirical 25th-percentile distances computed strictly on Train transcripts (`6,262` transcripts).
- `114` remaining assemblies (including `rn6`, `bisBis1`, `myoLuc2`, `phyCat1`, `ornAna2`) are scaled from `checkpoints/tree_hg38_assembly_120mammal.nh` using Train-derived median branch slopes (`slope_k2p = 0.24742`, `slope_aa = 0.153879`). Zero validation or test CSV data is used.
- For unmapped assemblies, `build_calibrated_clocks()` falls back to batch `p25(d_K2P)` and logs a warning if `N < 500`.

### Human MANE Proteome And Paralog Assets

- `checkpoints/human_mane_proteins.fa` and `checkpoints/human_mane_proteins.dmnd`: Human MANE reference proteome with canonical `ENSG` mappings.
- `checkpoints/human_self_paralogs.tsv`: precomputed self-hit vs best non-self human paralog bitscores and tandem-family caution flags.
- `checkpoints/enst_to_meta.tsv` (`19,290 / 19,290` populated HGNC `gene_symbol` entries) and `checkpoints/ensg_to_enst.tsv`.

### Phylogenetic Tree And Aligned CDS (Optional, Layer 4)

If running Layer 4 sister-taxon `dS` checks (`compute_sister_ds_flags()`), supply a Newick tree string (`tree_nwk_str`) and a dictionary mapping assembly IDs to aligned CDS strings (`aligned_cds_by_species`, preserving gaps so homologous 4-fold degenerate codons remain aligned).

## Recommended End-To-End Run (4-Layer OrthologyGate)

Run `OrthologyGate` from Python on any exon CSV (for example, the bundled `data/ensembl_validation/raw_validation_data_rn6.csv`):

```python
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, "code")
import v13_features as vf
from orthology_gate import OrthologyGate, write_orthology_audit_tsv

df = pd.read_csv("data/ensembl_validation/raw_validation_data_rn6.csv")
df["species"] = "rn6"
grp = df.groupby(["transcript_id", "species"])
idx = (
    (grp["label"].diff().fillna(0) != 0)
    | (grp["exon_number"].diff().fillna(1) <= 0)
).groupby([df["transcript_id"], df["species"]]).cumsum()
df["gene_model_id"] = (
    df["transcript_id"].astype(str) + "_rn6_" + idx.astype(str)
)

records = vf.extract_v13_base_features(df, data_root=Path("."), n_workers=8)

gate = OrthologyGate(
    ckpt_path="checkpoints/v13b_balanced_best.pth",
    dmnd_path="checkpoints/human_mane_proteins.dmnd",
    self_paralog_tsv="checkpoints/human_self_paralogs.tsv",
    diamond_bin="diamond",
    n_threads=8,
    mode="strict_relax",
)
audit_rows = gate.score_and_gate_records(records)
write_orthology_audit_tsv(audit_rows, Path("rn6_orthology_audit.tsv"))
```

### Operating Modes And Gate Actions

| Mode | `PASS_ORTHOLOG` Cutoff | Intended Downstream Use |
| :--- | :--- | :--- |
| `strict_relax` (default) | `p_transcript >= 0.80` | Pre-HyPhy `RELAX` / positive-selection filtering where false paralog inclusion must be minimized |
| `balanced` | `p_transcript >= 0.50` | General 1:1 ortholog retention and catalog screening |

Decision priority inside `decide_gate_action()` (`code/orthology_gate.py`):

| Priority | Action | Trigger Condition |
| :---: | :--- | :--- |
| 1 | `REJECT_PARALOG` | `p_transcript < 0.25` (`LOW_V13_CONFIRMED_DECOY`) |
| 2 | `REJECT_PARALOG` | `has_diamond_hits` and `best_paralog_bitscore >= 50.0` and `delta_paralog_whole < -0.15` (`PARALOG_MISPROJECTION`) |
| 3 | `MASK_CHIMERIC_EXON` | `1 <= len(mask_exons) <= max_mask` on exons with aligned `max(nt_id, aa_id) < 0.85` (`LOCALIZED_CHIMERA_EXONS_*`) |
| 4 | `HOLD_SISTER_COPY_SWITCH` | Pruned Layer-4 sister 4-fold `dS` ratio `>= 3.0` (`ds_obs >= 0.05`) unresolvable as clean by 3-taxon cousin triangulation (`>= 1.5x`) |
| 5 | `HOLD_TANDEM_REVIEW` | `is_tandem_family_caution >= 0.5` with `-0.15 <= delta_whole <= 0.05`, or `dup_vs_spec_ratio >= 0.95` in that window |
| 6 | `HOLD_BORDERLINE_REVIEW` | `0.25 <= p_transcript < pass_cutoff` (`0.80` in `strict_relax`, `0.50` in `balanced`) |
| 7 | `PASS_ORTHOLOG` | Passed all 4 layers above `pass_cutoff` |

## Output Layout And Schema

`write_orthology_audit_tsv()` emits an 18-column tab-separated audit file:

```text
gene_model_id    transcript_id    species    p_transcript    tier    d_k2p    d_aa    delta_paralog_whole    delta_paralog_min_exon    dup_vs_spec_ratio    best_paralog_bitscore    is_tandem_family_caution    min_exon_p    mask_exons    sister_ds_ratio    mode    action    reason
```

Precomputed predictions for all audited benchmarks and controls are stored in `raw_predictions/`:

- `curated_placental_disjoint_preds.tsv`, `non_placental_disjoint_preds.tsv`, `ensembl_6sp_preds.tsv`: per-model `p_v13b_bal`, `p_v13a`, `d_k2p`, `d_aa`, and `delta_paralog_whole`.
- `mm10_catalog_preds.tsv`: `88,866` mouse projections with `orthology_type`, `in_train_val_ensg`, `target_in_mane_db`, and `strict`/`balanced` actions.
- `skin_3216_strict_and_balanced.tsv`, `skin_alox12b_pla2g2f.tsv`, `skin_sebum_controls.tsv`: 94-mammal skin candidate and control replay tables.
- `RELEASE_MANIFEST.json`: machine-readable summary of all metrics, thresholds, and fixes.

## Model Architecture, Splits, And Retraining

- **Architecture (`code/v13_model.py`):** `V13ExonRNN` encodes exon sequences with a 2-layer bidirectional GRU (`hidden_dim=128`, `dropout=0.2`), modulates hidden states with 4D clock FiLM `(gamma, beta)`, pools exons via length-masked self-attention gated against a macroscopic invariant MLP (`gate_net`), and computes hypersphere cosine prototype similarity `(cos(e, w_pos) - cos(e, w_neg) - m_d) / tau` (`tau=0.10`).
- **Zero-Leakage Splits (`splits/v13_zero_leakage_manifest.json`):** `6,262` Train transcripts, `834` Val transcripts, `9,107` Test transcripts with `0` `ENST`, `0` `ENSG`, and `0` paralog-graph connected-component overlap against all evaluation datasets and all 38 audited skin genes.
- **Full Rebuild / Retraining:** `code/build_release_v13_1_locked.py` runs end-to-end cache extraction, `species_clock_table.json` generation, GPU retraining of `V13-B_Balanced` and `V13-A_Unified`, benchmark export, and SHA-256 sealing.

## Verified V13.1 Benchmarks

All metrics below are from `RELEASE_MANIFEST.json` and an independent zero-trust verification of `raw_predictions/*.tsv`:

### Disjoint Test And 6-Species Ensembl Benchmarks (`V13-B_Balanced`)

| Benchmark Slice | `N` (`Pos / Neg`) | `AUC` | `F1 @0.50` | `FPR @0.50` | `F1 @0.80` | `FPR @0.80` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `curated_placental_disjoint` | `10,128` (`6,230 / 3,898`) | `0.99991` | `0.99855` | `0.026%` (`1 FP`) | `0.98170` | `0.026%` (`1 FP`) |
| `non_placental_disjoint` | `5,794` (`4,265 / 1,529`) | `0.98577` | `0.96248` | `3.205%` (`49 FP`) | `0.86553` | `0.523%` (`8 FP`) |
| `val_rn6` (Rat) | `1,933` (`961 / 972`) | `1.00000` | `1.00000` | `0.000%` (`0 FP`) | `0.97493` | `0.000%` (`0 FP`) |
| `val_bisBis1` (Bison) | `1,942` (`983 / 959`) | `0.99992` | `0.99796` | `0.104%` (`1 FP`) | `0.97872` | `0.104%` (`1 FP`) |
| `val_myoLuc2` (Microbat) | `1,910` (`981 / 929`) | `0.99994` | `0.99949` | `0.108%` (`1 FP`) | `0.96954` | `0.000%` (`0 FP`) |
| `val_phyCat1` (Sperm whale) | `1,968` (`975 / 993`) | `0.99894` | `0.99019` | `0.302%` (`3 FP`) | `0.95620` | `0.201%` (`2 FP`) |
| `val_monDom5` (Opossum) | `1,899` (`966 / 933`) | `0.99715` | `0.98199` | `2.465%` (`23 FP`) | `0.92554` | `0.857%` (`8 FP`) |
| `val_ornAna2` (Platypus) | `1,582` (`794 / 788`) | `0.96749` | `0.92658` | `6.853%` (`54 FP`) | `0.83393` | `2.157%` (`17 FP`) |
| **`val_6sp_pooled`** | **`11,234` (`5,660 / 5,574`)** | **`0.99742`** | **`0.98453`** | **`1.471%` (`82 FP`)** | **`0.94491`** | **`0.502%` (`28 FP`)** |

### Strict `<30%` Sequence-Identity Subset (`diamond blastp --sensitive --evalue 1e-3` vs `Train ∪ Val`)

| Subset (`max_pid < 30%`) | `N` (`Pos / Neg`) | `AUC` | `F1 @0.50` | `FPR @0.50` | `F1 @0.80` | `FPR @0.80` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `curated_placental_disjoint` | `3,996` (`2,778 / 1,218`) | `0.99979` | `0.99946` | `0.082%` | `0.99165` | `0.082%` |
| `non_placental_disjoint` | `2,374` (`1,825 / 549`) | `0.98985` | `0.97469` | `3.279%` | `0.91163` | `0.729%` |
| `val_6sp_pooled` | `4,523` (`2,617 / 1,906`) | `0.99873` | `0.98970` | `1.626%` | `0.97163` | `0.577%` |
| `val_ornAna2` | `630` (`365 / 265`) | `0.98112` | `0.94952` | `7.547%` | `0.90616` | `3.019%` |

### Stratified `mm10` Full-Proteome Catalog (`N = 88,866`)

| Stratum | `ortholog_one2one` | `ortholog_one2many` | `ortholog_many2many` |
| :--- | :---: | :---: | :---: |
| `ALL_MM10` (`V13-B` `balanced` PASS) | `94.36%` (`N=78,745`) | `65.12%` (`N=5,762`) | `7.30%` (`N=4,359`) |
| `STRICTLY_DISJOINT_FROM_TV` (`V13-B` `balanced` PASS) | `93.65%` (`N=46,367`) | `58.77%` (`N=4,128`) | `5.76%` (`N=4,271`) |
| `STRICTLY_DISJOINT_FROM_TV` (`V13-A` `p >= 0.50`) | `99.41%` (`N=46,367`) | `97.14%` (`N=4,128`) | `84.31%` (`N=4,271`) |

### 94-Mammal Skin Replay & Forensic Stress Checks

- **Known Traps & Controls:** `ALOX12B` cetacean misprojections `6/6 REJECT_PARALOG`; `PLA2G2F` isolates `HLturTru3` (`74.05x`, `HOLD_SISTER_COPY_SWITCH`) while keeping `HLorcOrc1` clean; `AWAT2` prunes `HLbosInd1` (`REJECT_PARALOG`) with `0` collateral holds on `bosMut1`, `bosTau8`, `bubBub1`; `Bats:SERPINB7` isolates `HLpteVam2` (`6.23x`) while `pteAle1` passes; `LPIN1` passes `88/88` aligned species (4 empty `0-ACGT` projections stripped); `POF1B` passes `148/148`; `CLDN1` has `0` pinniped Exon-2 false masks.
- **Forensic Checks:** `max|Δp| = 0.0` on trailing and leading terminal `---` exon counterfactuals across `val_ornAna2` paralogs (`N=788`) for both `V13-A` and `V13-B`; `0.00%` `val_rn6` FPR across `90%/50%/10%` prevalence skew (`20` seeds each); 6-seed label-shuffle canary mean `0.512 ± 0.166` (`curated_placental_disjoint`).

## Testing And Integrity Verification

Run the release hash verification and unit tests from the repository root:

```bash
sha256sum -c RELEASE_SHA256SUMS.txt
python3 -m unittest discover -s training_data_pipeline -p "test_*.py" -v
python3 -m unittest discover -s code -p "test_*.py" -v
```

Note: inside `code/test_orthology_gate.py`, `test_gate_actions_all_4_layers` skips automatically if legacy Phase 2/3 scratch checkpoint paths are absent; all Layer-2, Layer-4 pruning, 3-taxon triangulation, and terminal `---` invariance tests run directly.

## Notes And Current Scope

- Large raw training CSVs (`train_curated.csv`, `train_non_placental_v3.csv`) and raw `mm10` alignment CSVs exceed GitHub's 100 MB per-file limit and are excluded from this repository; use `training_data_pipeline/` (`stage1_build_cesar_inputs.py`, `stage2_run_cesar_tower.py`, `clean_raw_dataset.py`) to regenerate them from raw MAF/2bit alignments. All 6 raw Ensembl validation CSVs (`data/ensembl_validation/`), zero-leakage splits, trained checkpoints, and audited prediction tables are bundled.
- Use `mode="strict_relax"` (`p_transcript >= 0.80`) before HyPhy `RELAX` or branch-site selection scans, particularly on monotreme/marsupial assemblies (`val_ornAna2` residual FPR drops from `6.853%` at `t=0.50` to `2.157%` at `t=0.80`).
- Layer-2 chimera masking (`34 / 3,216` skin rows) and Layer-4 sister-`dS` holds (`32 / 3,216` skin rows) remain intentionally conservative on short `<85%`-identity exons in paralog-rich families (`KLK7`, `KRT15/27/28`) and ultra-short cetacean sister branches (`ELOVL4`, `TRIM29`).
