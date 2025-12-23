#!/bin/bash
#
# Step 1 & 2: Run BLAST to measure sequence similarity and stratify test set
# This is a faster alternative to hashFrag using NCBI BLAST
#
# BLAST approach:
# 1. Create BLAST database from training sequences (makeblastdb)
# 2. Query test sequences against training database (blastn)
# 3. Extract minimum e-value (best match) for each test sequence
# 4. Stratify test sequences into similarity groups based on e-value
# 5. Output separate FASTA files for each group

set -e  # Exit on error

# Parse command line arguments
NUM_THREADS=${1:-16}  # Default: 16 threads, or use first argument

# Configuration
WORK_DIR="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation"
TRAIN_FASTA="${WORK_DIR}/train.fa"
TEST_FASTA="${WORK_DIR}/test.fa"

# Add timestamp to output directory to avoid conflicts when running on multiple nodes
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
HOSTNAME=$(hostname -s)
OUTPUT_DIR="${WORK_DIR}/blast_out_${TIMESTAMP}_${HOSTNAME}"
BLAST_DB_DIR="${OUTPUT_DIR}/blast_db"
BLAST_OUTPUT="${OUTPUT_DIR}/test_vs_train.blast.tsv"

# Also create a "latest" symlink for convenience
LATEST_LINK="${WORK_DIR}/blast_stratify_out_latest"

# Stratification parameters
# Number of bins for stratification (3 = high/medium/low, 5 = more granular, etc.)
NUM_BINS=3

# Stratification method: "thresholds" or "quantiles"
# - "thresholds": Use fixed e-value thresholds (better for biological interpretation)
# - "quantiles": Create equal-sized bins (better for balanced datasets)
STRATIFY_METHOD="thresholds"

# E-value thresholds (only used if STRATIFY_METHOD="thresholds")
# Lower e-value = better match = higher similarity
# For 3 bins (default):
THRESHOLDS="1e-10 1e-3"
# For 5 bins (uncomment and set NUM_BINS=5):
# THRESHOLDS="1e-20 1e-10 1e-5 1e-3"

# Load required modules
source ~/.bashrc
# Try both common BLAST module names
module load blast+ 2>/dev/null || module load ncbi-blast 2>/dev/null || true

echo "================================================================================"
echo "STEP 1 & 2: MEASURING SEQUENCE SIMILARITY WITH BLAST"
echo "================================================================================"
echo ""
echo "Configuration:"
echo "  Working directory: ${WORK_DIR}"
echo "  Train FASTA: ${TRAIN_FASTA}"
echo "  Test FASTA: ${TEST_FASTA}"
echo "  Output directory: ${OUTPUT_DIR}"
echo "  BLAST database: ${BLAST_DB_DIR}"
echo "  Number of bins: ${NUM_BINS}"
echo "  Stratification method: ${STRATIFY_METHOD}"
if [ "${STRATIFY_METHOD}" = "thresholds" ]; then
    echo "  E-value thresholds: ${THRESHOLDS}"
fi
echo ""

# Check if input files exist
if [ ! -f "${TRAIN_FASTA}" ]; then
    echo "Error: Train FASTA file not found: ${TRAIN_FASTA}"
    echo "Please run step0_pickle_to_fasta.py first."
    exit 1
fi

if [ ! -f "${TEST_FASTA}" ]; then
    echo "Error: Test FASTA file not found: ${TEST_FASTA}"
    echo "Please run step0_pickle_to_fasta.py first."
    exit 1
fi

# Check if BLAST is available
if ! command -v makeblastdb &> /dev/null; then
    echo "Error: makeblastdb command not found"
    echo "Please load BLAST module:"
    echo "  module load blast+"
    echo "  or: module load ncbi-blast"
    exit 1
fi

if ! command -v blastn &> /dev/null; then
    echo "Error: blastn command not found"
    echo "Please load BLAST module:"
    echo "  module load blast+"
    echo "  or: module load ncbi-blast"
    exit 1
fi

# Create output directories
mkdir -p "${OUTPUT_DIR}"
mkdir -p "${BLAST_DB_DIR}"

echo "-------------------------------------------------------------------------------"
echo "Step 1: Creating BLAST database from training sequences..."
echo "-------------------------------------------------------------------------------"
echo ""

# Create BLAST database from training sequences
makeblastdb \
  -in "${TRAIN_FASTA}" \
  -out "${BLAST_DB_DIR}/train_db" \
  -dbtype nucl \
  -title "Training sequences" \
  -parse_seqids

echo "BLAST database created successfully."
echo ""

echo "-------------------------------------------------------------------------------"
echo "Step 2: Running BLAST to compare test sequences against training database..."
echo "-------------------------------------------------------------------------------"
echo ""

# Run BLAST
# Output format 6 (tabular) with comprehensive columns:
# qseqid: query sequence ID
# sseqid: subject (database) sequence ID
# qlen: query sequence length
# slen: subject sequence length
# qstart: start of alignment in query
# qend: end of alignment in query
# sstart: start of alignment in subject
# send: end of alignment in subject
# length: alignment length
# pident: percentage of identical matches
# nident: number of identical matches
# mismatch: number of mismatches
# positive: number of positive-scoring matches
# gapopen: number of gap openings
# gaps: total number of gaps
# ppos: percentage of positive-scoring matches
# evalue: e-value (lower is better match)
# bitscore: bit score (higher is better match)
# score: raw alignment score
# qcovs: query coverage per subject
# qcovhsp: query coverage per HSP
# sstrand: subject strand (plus/minus)

blastn \
  -db "${BLAST_DB_DIR}/train_db" \
  -query "${TEST_FASTA}" \
  -out "${BLAST_OUTPUT}" \
  -evalue 1.0 \
  -outfmt "6 qseqid sseqid qlen slen qstart qend sstart send length pident nident mismatch positive gapopen gaps ppos evalue bitscore score qcovs qcovhsp sstrand" \
  -num_threads ${NUM_THREADS} \
  -max_target_seqs 1

BLAST_END_TIME=$(date)
echo "BLAST search completed successfully."
echo "Output saved to: ${BLAST_OUTPUT}"
echo "Completed at: ${BLAST_END_TIME}"
echo ""

echo "-------------------------------------------------------------------------------"
echo "Step 2b: Finding largest overlapping region with e-value < 1e-5..."
echo "-------------------------------------------------------------------------------"
echo ""

# Run Python script to find largest overlapping region for each test sequence
LARGEST_OVERLAPS_OUTPUT="${OUTPUT_DIR}/largest_overlaps.tsv"
python3 ${WORK_DIR}/step1b_find_largest_overlap.py \
  --blast-output ${BLAST_OUTPUT} \
  --output-file ${LARGEST_OVERLAPS_OUTPUT} \
  --evalue-threshold 1e-5

echo ""
echo "Largest overlapping regions saved to: ${LARGEST_OVERLAPS_OUTPUT}"
echo ""

echo "-------------------------------------------------------------------------------"
echo "Step 2c: Finding union of all regions with e-value < 1e-5..."
echo "-------------------------------------------------------------------------------"
echo ""

# Run Python script to find union coverage (all regions combined)
UNION_COVERAGE_OUTPUT="${OUTPUT_DIR}/union_coverage.tsv"
BED_OUTPUT="${OUTPUT_DIR}/high_similarity_regions.bed"

python3 ${WORK_DIR}/step1c_find_union_coverage.py \
  --blast-output ${BLAST_OUTPUT} \
  --output-file ${UNION_COVERAGE_OUTPUT} \
  --bed-output ${BED_OUTPUT} \
  --evalue-threshold 1e-5

echo ""
echo "Union coverage saved to: ${UNION_COVERAGE_OUTPUT}"
echo "BED format saved to: ${BED_OUTPUT}"
echo ""

echo "-------------------------------------------------------------------------------"
echo "Step 3: Stratifying test sequences based on similarity to training set..."
echo "-------------------------------------------------------------------------------"
echo ""

# Build Python command based on stratification method
PYTHON_CMD="python3 ${WORK_DIR}/step1_parse_blast_and_stratify.py \
  --blast-output ${BLAST_OUTPUT} \
  --test-fasta ${TEST_FASTA} \
  --output-dir ${OUTPUT_DIR} \
  --num-bins ${NUM_BINS}"

if [ "${STRATIFY_METHOD}" = "quantiles" ]; then
    PYTHON_CMD="${PYTHON_CMD} --use-quantiles"
else
    PYTHON_CMD="${PYTHON_CMD} --thresholds ${THRESHOLDS}"
fi

# Run Python script to parse BLAST output and stratify sequences
eval $PYTHON_CMD

echo ""
echo "================================================================================"
echo "BLAST STRATIFICATION COMPLETE"
echo "================================================================================"
echo ""
echo "Output files in: ${OUTPUT_DIR}/"
echo ""
echo "Output files created:"
echo "  - *_similarity_sequences.fa (or bin_*_sequences.fa) - Stratified FASTA files"
echo "  - similarity_scores.tsv - E-values and similarity metrics for all test seqs"
echo "  - largest_overlaps.tsv - Largest single region with e-value < 1e-5 per sequence"
echo "  - union_coverage.tsv - Total coverage of ALL regions with e-value < 1e-5"
echo "  - high_similarity_regions.bed - BED format for bedtools analysis"
echo "  - stratification_summary.txt - Summary statistics"
echo "  - test_vs_train.blast.tsv - Raw BLAST output (can be reused!)"
echo ""
echo "To re-stratify with different parameters WITHOUT re-running BLAST:"
echo "  python3 step1_parse_blast_and_stratify.py \\"
echo "    --blast-output ${BLAST_OUTPUT} \\"
echo "    --test-fasta ${TEST_FASTA} \\"
echo "    --output-dir ${OUTPUT_DIR} \\"
echo "    --num-bins 5 \\"
echo "    --thresholds 1e-20 1e-10 1e-5 1e-3"
echo ""
echo "Next step:"
echo "  Run: python step3_fasta_to_pickle.py"
echo ""

# List output files
if [ -d "${OUTPUT_DIR}" ]; then
    echo "Files created:"
    ls -lh "${OUTPUT_DIR}/" | grep -v "^d" | grep -v "blast_db"
fi

echo ""
echo "Stratification summary:"
if [ -f "${OUTPUT_DIR}/stratification_summary.txt" ]; then
    cat "${OUTPUT_DIR}/stratification_summary.txt"
fi

# Create/update symlink to latest output
rm -f "${LATEST_LINK}"
ln -s "${OUTPUT_DIR}" "${LATEST_LINK}"
echo ""
echo "Latest output symlink created: ${LATEST_LINK}"
echo ""
echo "This run's unique output directory: ${OUTPUT_DIR}"
echo ""

# Save run metadata
cat > "${OUTPUT_DIR}/run_metadata.txt" <<EOF
Run Metadata
============
Timestamp: ${TIMESTAMP}
Hostname: ${HOSTNAME}
Number of threads: ${NUM_THREADS}
Available CPUs: $(nproc 2>/dev/null || echo 'unknown')
Memory: $(free -h 2>/dev/null | grep Mem | awk '{print $2}' || echo 'unknown')
Start time: ${TIMESTAMP}
End time: $(date +"%Y%m%d_%H%M%S")
Train FASTA: ${TRAIN_FASTA}
Test FASTA: ${TEST_FASTA}
Number of bins: ${NUM_BINS}
Stratification method: ${STRATIFY_METHOD}
Thresholds: ${THRESHOLDS}
EOF

echo "Run metadata saved to: ${OUTPUT_DIR}/run_metadata.txt"
