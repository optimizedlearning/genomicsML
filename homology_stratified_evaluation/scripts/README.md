# Homology-Stratified Evaluation Scripts

This folder contains all scripts needed to reproduce the homology-stratified evaluation pipeline.

## Quick Start

```bash
# Activate environment
source /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_torch2_10/bin/activate

# Run the full pipeline (creates new output directory with timestamp)
./run_full_pipeline.sh

# Or skip certain steps if data already exists:
./run_full_pipeline.sh --skip-step0 --skip-blast

# To also evaluate a model:
./run_full_pipeline.sh --checkpoint /path/to/model.pt
```

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    HOMOLOGY-STRATIFIED EVALUATION PIPELINE                   │
└─────────────────────────────────────────────────────────────────────────────┘

  Step 0: pickle → FASTA
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ step0_pickle_to_fasta.py                                                │
  │   Input:  /projectnb/aclab/datasets/basenji/expanded/human/196608/*.pickle │
  │   Output: train.fa, test.fa, train_index.json, test_index.json          │
  └─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
  Step 1: BLAST similarity analysis
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ step1_run_blast.sh                                                      │
  │   Uses: makeblastdb, blastn                                             │
  │   Output: test_vs_train.blast.tsv                                       │
  │                                                                         │
  │ step1c_find_union_coverage.py                                           │
  │   Output: union_coverage.tsv (coverage per test sequence)               │
  └─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
  Step 2: Create bins
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ step2_create_bins.py                                                    │
  │   Input:  union_coverage.tsv                                            │
  │   Output: union_coverage_with_bins.tsv                                  │
  │           bins_5_visualization.png                                      │
  │           bins_10_visualization.png                                     │
  │           bins_20_visualization.png                                     │
  └─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
  Step 3: Create bin-stratified pickles
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ step3_create_bin_pickles.py                                             │
  │   Input:  union_coverage_with_bins.tsv + original pickle files          │
  │   Output: stratified_pickles_5bins/bin_*.pickle                         │
  │           stratified_pickles_10bins/bin_*.pickle                        │
  │           stratified_pickles_20bins/bin_*.pickle                        │
  └─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
  Step 4: Evaluate model (optional)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ step4_evaluate_bins_tfmetric.py    (Your PyTorch model)                 │
  │ step4_evaluate_bins_tf_official.py (Official TF Enformer)               │
  │   Input:  stratified_pickles_*bins/bin_*.pickle + model checkpoint      │
  │   Output: results_*bins.json, performance_*bins.png                     │
  └─────────────────────────────────────────────────────────────────────────┘
```

## Script Descriptions

### Step 0: Convert Pickle to FASTA
**`step0_pickle_to_fasta.py`**

Converts Basenji pickle files to FASTA format for BLAST analysis.

```bash
python step0_pickle_to_fasta.py \
    --dataset-dir /projectnb/aclab/datasets/basenji/expanded/human/196608 \
    --output-dir /path/to/output \
    --splits train test
```

### Step 1: Run BLAST
**`step1_run_blast.sh`**

Runs BLAST to measure sequence similarity between test and training sequences.

```bash
# Uses 16 threads by default
./step1_run_blast.sh

# Or specify thread count
./step1_run_blast.sh 32
```

**Helper scripts:**
- `step1b_find_largest_overlap.py` - Find largest single alignment per sequence
- `step1c_find_union_coverage.py` - Find total coverage of all alignments
- `step1_parse_blast_and_stratify.py` - Parse BLAST output and create FASTA bins

### Step 2: Create Bins
**`step2_create_bins.py`**

Creates bins based on union coverage (total base pairs covered by BLAST alignments).

```bash
python step2_create_bins.py \
    --input union_coverage.tsv \
    --output-dir ./ \
    --bin-configs 5 10 20
```

### Step 3: Create Bin-Stratified Pickles
**`step3_create_bin_pickles.py`**

Creates separate pickle files for each bin containing sequences and targets.

```bash
python step3_create_bin_pickles.py \
    --output-dir /path/to/blast_out_dir \
    --work-dir /path/to/work_dir \
    --bin-configs 5 10 20
```

### Step 4: Evaluate Model
**`step4_evaluate_bins_tfmetric.py`** (PyTorch model)

Evaluates your trained model on the stratified test bins.

```bash
python step4_evaluate_bins_tfmetric.py \
    --checkpoint /path/to/model.pt \
    --bin-config 20 \
    --device cuda \
    --batch-size 1 \
    --pickles-dir /path/to/blast_out_dir
```

**`step4_evaluate_bins_tf_official.py`** (TensorFlow Hub Enformer)

Evaluates the official DeepMind Enformer model as a baseline.

```bash
python step4_evaluate_bins_tf_official.py \
    --bin-configs 5 10 20 \
    --head human \
    --batch-size 1
```

## Environment

Use the following environment:
```bash
source /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_torch2_10/bin/activate
```

For BLAST, load the module:
```bash
module load blast+
# or
module load ncbi-blast
```

## Output Structure

After running the full pipeline:

```
blast_out_YYYYMMDD_HHMMSS_hostname/
├── blast_db/                       # BLAST database files
├── test_vs_train.blast.tsv         # Raw BLAST output
├── union_coverage.tsv              # Coverage per test sequence
├── union_coverage_with_bins.tsv    # Coverage + bin assignments
├── bin_edges_*.txt                 # Bin boundary definitions
├── bin_stats_*.txt                 # Statistics per bin
├── bins_*_visualization.png        # Bin distribution plots
├── stratified_pickles_5bins/       # 5-bin pickle files
│   ├── bin_0.pickle
│   ├── bin_1.pickle
│   ├── ...
│   └── bin_summary.json
├── stratified_pickles_10bins/      # 10-bin pickle files
├── stratified_pickles_20bins/      # 20-bin pickle files
├── results_*bins.json              # Evaluation results (if run)
└── performance_*bins.png           # Performance plots (if run)
```

## What the Bins Represent

The bins are based on **`total_coverage_bp`** - the total number of base pairs in each test sequence that have BLAST alignments (with E-value < 1e-5) to the training sequences.

| Bin | Meaning |
|-----|---------|
| **0** | Lowest homology to training data |
| **...** | Increasing homology |
| **N-1** | Highest homology to training data |

This stratification allows you to evaluate how model performance varies with sequence similarity to the training set:
- **High bins**: Test how well the model learned from similar sequences
- **Low bins**: Test the model's generalization ability to novel sequences

