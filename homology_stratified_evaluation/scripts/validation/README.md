# Validation Set Homology-Stratified Evaluation

This directory contains scripts to run homology-stratified evaluation on the **VALIDATION set** instead of the test set.

## Overview

These scripts perform the same analysis as the test set pipeline but for validation data:
1. Convert validation pickle files to FASTA format
2. Run BLAST to measure similarity between validation and training sequences
3. Stratify validation sequences into 20 bins based on similarity
4. Evaluate BERT_rewrite and Enformer pretrained models on each bin
5. Generate performance plots

## Quick Start

### Option 1: Run the Full Pipeline (Recommended)

Submit the full pipeline job to the cluster:

```bash
cd /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/validation
qsub submit_full_pipeline.sh
```

This will:
- Convert validation pickles to FASTA (~5 min)
- Run BLAST valid vs train (~30-60 min)
- Create 20 similarity bins (~5 min)
- Create bin pickle files (~10 min)
- Evaluate BERT_rewrite (~2-4 hours)
- Evaluate Enformer pretrained (~2-4 hours)

### Option 2: Run Steps Separately

If you want more control, you can run steps separately:

#### Step 1-3: Create validation bins (no GPU needed)
```bash
bash run_full_pipeline_validation.sh --skip-evaluation
```

#### Step 4a: Evaluate BERT_rewrite (GPU needed)
```bash
qsub submit_bert_rewrite_eval.sh
```

#### Step 4b: Evaluate Enformer pretrained (GPU needed)
```bash
qsub submit_enformer_pretrained_eval.sh
```

## Output Files

All outputs are saved to a timestamped directory:
```
validation_blast_out_YYYYMMDD_HHMMSS_hostname/
├── valid_vs_train.blast.tsv           # BLAST results
├── union_coverage.tsv                 # Similarity scores per sequence
├── union_coverage_with_bins.tsv       # With bin assignments
├── stratified_pickles_20bins/         # Bin pickle files
│   ├── bin_0.pickle
│   ├── bin_1.pickle
│   └── ...
├── results_20bins_bert_rewrite_tfmetric_validation.json
├── results_20bins_enformer_pretrained_tfmetric_validation.json
├── performance_20bins_bert_rewrite_tfmetric_validation.png
└── performance_20bins_enformer_pretrained_tfmetric_validation.png
```

## Files in This Directory

| File | Description |
|------|-------------|
| `run_full_pipeline_validation.sh` | Master script that runs all steps |
| `step3_create_bin_pickles_valid.py` | Creates bin pickles from validation data |
| `submit_full_pipeline.sh` | SGE job script for full pipeline |
| `submit_bert_rewrite_eval.sh` | SGE job script for BERT_rewrite evaluation |
| `submit_enformer_pretrained_eval.sh` | SGE job script for Enformer evaluation |

## Models Evaluated

1. **BERT_rewrite**
   - Checkpoint: `/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20221023_194124-2uududie/files/model`
   - Custom trained Enformer-style model

2. **Enformer Pretrained**
   - Model: `EleutherAI/enformer-official-rough` from HuggingFace
   - Official DeepMind Enformer weights

## Notes

- The validation set has ~2213 samples (vs ~1937 test samples)
- Validation data is in `valid-*.pickle` files
- Training data is used as the reference for similarity calculation
- Bins are created using quantile-based binning on union coverage (total aligned bp)

