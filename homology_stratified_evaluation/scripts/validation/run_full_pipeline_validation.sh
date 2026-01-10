#!/bin/bash
#
# Full Pipeline for Homology-Stratified Evaluation on VALIDATION SET
# This script runs all steps from 0 to 4 to generate homology-stratified VALIDATION data
# and evaluate models on the stratified bins.
#
# Usage:
#   ./run_full_pipeline_validation.sh [--skip-step0] [--skip-blast] [--evaluate-only]
#
# Steps:
#   Step 0: Convert pickle files to FASTA (train.fa, valid.fa)
#   Step 1: Run BLAST to measure similarity (valid vs train)
#   Step 1c: Find union coverage of aligned regions
#   Step 2: Create bins based on union coverage
#   Step 3: Create bin-stratified pickle files for validation
#   Step 4: Evaluate models on bins (BERT_rewrite and Enformer pretrained)

set -e  # Exit on error

# =============================================================================
# CONFIGURATION
# =============================================================================

# Paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_SCRIPTS_DIR="$(dirname "$SCRIPT_DIR")"
WORK_DIR="$(dirname "$PARENT_SCRIPTS_DIR")"
DATASET_DIR="/projectnb/aclab/datasets/basenji/expanded/human/196608"

# Output directory (with timestamp)
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
HOSTNAME=$(hostname -s)
OUTPUT_DIR="${WORK_DIR}/validation_blast_out_${TIMESTAMP}_${HOSTNAME}"

# Environment
ENV_PATH="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_torch2_10"

# BLAST settings
NUM_THREADS=${NUM_THREADS:-16}
EVALUE_THRESHOLD="1e-5"

# Bin configurations
NUM_BINS="5 10 20"

# Model checkpoints
BERT_REWRITE_CHECKPOINT="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20221023_194124-2uududie/files/model"

# Parse command line arguments
SKIP_STEP0=false
SKIP_BLAST=false
EVALUATE_ONLY=false
SKIP_EVALUATION=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-step0)
            SKIP_STEP0=true
            shift
            ;;
        --skip-blast)
            SKIP_BLAST=true
            shift
            ;;
        --evaluate-only)
            EVALUATE_ONLY=true
            shift
            ;;
        --skip-evaluation)
            SKIP_EVALUATION=true
            shift
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --skip-step0        Skip FASTA conversion (use existing train.fa/valid.fa)"
            echo "  --skip-blast        Skip BLAST (use existing BLAST output)"
            echo "  --evaluate-only     Only run evaluation (requires existing bin pickles)"
            echo "  --skip-evaluation   Skip model evaluation (just create bins)"
            echo "  --output-dir DIR    Output directory (default: timestamped)"
            echo "  --help              Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# =============================================================================
# SETUP
# =============================================================================

echo "================================================================================"
echo "HOMOLOGY-STRATIFIED EVALUATION PIPELINE - VALIDATION SET"
echo "================================================================================"
echo ""
echo "Configuration:"
echo "  Script directory: ${SCRIPT_DIR}"
echo "  Work directory: ${WORK_DIR}"
echo "  Output directory: ${OUTPUT_DIR}"
echo "  Dataset directory: ${DATASET_DIR}"
echo "  Environment: ${ENV_PATH}"
echo "  BLAST threads: ${NUM_THREADS}"
echo "  E-value threshold: ${EVALUE_THRESHOLD}"
echo ""

# Activate environment
echo "Activating environment..."
source "${ENV_PATH}/bin/activate"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Save run configuration
cat > "${OUTPUT_DIR}/run_config.txt" <<EOF
Run Configuration - VALIDATION SET
===================================
Timestamp: ${TIMESTAMP}
Hostname: ${HOSTNAME}
Script directory: ${SCRIPT_DIR}
Work directory: ${WORK_DIR}
Output directory: ${OUTPUT_DIR}
Dataset directory: ${DATASET_DIR}
Environment: ${ENV_PATH}
BLAST threads: ${NUM_THREADS}
E-value threshold: ${EVALUE_THRESHOLD}
Skip step0: ${SKIP_STEP0}
Skip BLAST: ${SKIP_BLAST}
Evaluate only: ${EVALUATE_ONLY}
BERT_rewrite checkpoint: ${BERT_REWRITE_CHECKPOINT}
EOF

# =============================================================================
# STEP 0: Convert pickle files to FASTA
# =============================================================================

if [ "$EVALUATE_ONLY" = false ] && [ "$SKIP_STEP0" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 0: Converting VALIDATION pickle files to FASTA"
    echo "================================================================================"
    
    # Use step0_final.py which correctly handles multiple samples per pickle file
    STEP0_SCRIPT="${WORK_DIR}/step0_final.py"
    
    # Check if train.fa already exists
    if [ ! -f "${WORK_DIR}/train.fa" ]; then
        echo "Creating train.fa and valid.fa..."
        python "${STEP0_SCRIPT}" \
            --dataset-dir "${DATASET_DIR}" \
            --output-dir "${WORK_DIR}" \
            --splits train valid
    else
        echo "train.fa already exists, only creating valid.fa..."
        python "${STEP0_SCRIPT}" \
            --dataset-dir "${DATASET_DIR}" \
            --output-dir "${WORK_DIR}" \
            --splits valid
    fi
    
    echo "✓ Step 0 complete"
else
    echo "Skipping Step 0 (using existing FASTA files)"
fi

# =============================================================================
# STEP 1: Run BLAST (valid vs train)
# =============================================================================

if [ "$EVALUATE_ONLY" = false ] && [ "$SKIP_BLAST" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 1: Running BLAST (valid vs train)"
    echo "================================================================================"
    
    TRAIN_FASTA="${WORK_DIR}/train.fa"
    VALID_FASTA="${WORK_DIR}/valid.fa"
    BLAST_DB_DIR="${OUTPUT_DIR}/blast_db"
    BLAST_OUTPUT="${OUTPUT_DIR}/valid_vs_train.blast.tsv"
    
    # Check input files
    if [ ! -f "${TRAIN_FASTA}" ]; then
        echo "Error: train.fa not found. Run step 0 first."
        exit 1
    fi
    
    if [ ! -f "${VALID_FASTA}" ]; then
        echo "Error: valid.fa not found. Run step 0 first."
        exit 1
    fi
    
    # Load BLAST module
    module load blast+ 2>/dev/null || module load ncbi-blast 2>/dev/null || true
    
    # Check BLAST availability
    if ! command -v makeblastdb &> /dev/null || ! command -v blastn &> /dev/null; then
        echo "Error: BLAST not found. Please load BLAST module."
        exit 1
    fi
    
    # Create BLAST database from training sequences
    echo "Creating BLAST database from training sequences..."
    mkdir -p "${BLAST_DB_DIR}"
    makeblastdb \
        -in "${TRAIN_FASTA}" \
        -out "${BLAST_DB_DIR}/train_db" \
        -dbtype nucl \
        -title "Training sequences" \
        -parse_seqids
    
    # Run BLAST: query validation sequences against training database
    echo "Running BLAST search (valid vs train)..."
    blastn \
        -db "${BLAST_DB_DIR}/train_db" \
        -query "${VALID_FASTA}" \
        -out "${BLAST_OUTPUT}" \
        -evalue 1.0 \
        -outfmt "6 qseqid sseqid qlen slen qstart qend sstart send length pident nident mismatch positive gapopen gaps ppos evalue bitscore score qcovs qcovhsp sstrand" \
        -num_threads ${NUM_THREADS} \
        -max_target_seqs 1000
    
    echo "✓ BLAST complete"
    
    # Step 1c: Find union coverage
    echo ""
    echo "Finding union coverage..."
    python "${PARENT_SCRIPTS_DIR}/step1c_find_union_coverage.py" \
        --blast-output "${BLAST_OUTPUT}" \
        --output-file "${OUTPUT_DIR}/union_coverage.tsv" \
        --bed-output "${OUTPUT_DIR}/high_similarity_regions.bed" \
        --evalue-threshold ${EVALUE_THRESHOLD}
    
    echo "✓ Union coverage complete"
else
    echo "Skipping BLAST (using existing output)"
    # Find existing output directory
    if [ "$EVALUATE_ONLY" = true ]; then
        OUTPUT_DIR=$(ls -td ${WORK_DIR}/validation_blast_out_* 2>/dev/null | head -1)
        if [ -z "$OUTPUT_DIR" ]; then
            echo "Error: No existing validation_blast_out directory found"
            exit 1
        fi
        echo "Using existing output directory: ${OUTPUT_DIR}"
    fi
fi

# =============================================================================
# STEP 2: Create bins
# =============================================================================

if [ "$EVALUATE_ONLY" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 2: Creating bins from union coverage"
    echo "================================================================================"
    
    # Copy step2 script to output directory and run from there
    cp "${PARENT_SCRIPTS_DIR}/step2_create_bins.py" "${OUTPUT_DIR}/"
    cd "${OUTPUT_DIR}"
    python step2_create_bins.py
    
    echo "✓ Step 2 complete"
fi

# =============================================================================
# STEP 3: Create bin-stratified pickle files for VALIDATION
# =============================================================================

if [ "$EVALUATE_ONLY" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 3: Creating bin-stratified pickle files for VALIDATION"
    echo "================================================================================"
    
    # Copy and modify step3 script for validation
    cp "${SCRIPT_DIR}/step3_create_bin_pickles_valid.py" "${OUTPUT_DIR}/"
    
    cd "${OUTPUT_DIR}"
    python step3_create_bin_pickles_valid.py \
        --output-dir "${OUTPUT_DIR}" \
        --work-dir "${WORK_DIR}" \
        --dataset-dir "${DATASET_DIR}" \
        --bin-configs 5 10 20
    
    echo "✓ Step 3 complete"
fi

# =============================================================================
# STEP 4: Evaluate models
# =============================================================================

if [ "$SKIP_EVALUATION" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 4: Evaluating models on VALIDATION bins"
    echo "================================================================================"
    
    # Copy evaluation scripts to output directory
    cp "${PARENT_SCRIPTS_DIR}/step4_evaluate_bins_tfmetric.py" "${OUTPUT_DIR}/"
    cp "${PARENT_SCRIPTS_DIR}/step4_evaluate_bins_enformer_pretrained.py" "${OUTPUT_DIR}/"
    
    cd "${OUTPUT_DIR}"
    
    # Evaluate BERT_rewrite
    echo ""
    echo "Evaluating BERT_rewrite on 20-bin configuration..."
    python step4_evaluate_bins_tfmetric.py \
        --checkpoint "${BERT_REWRITE_CHECKPOINT}" \
        --bin-config 20 \
        --device cuda \
        --batch-size 1 \
        --output-tag bert_rewrite_tfmetric_validation \
        --pickles-dir "${OUTPUT_DIR}"
    
    echo "✓ BERT_rewrite evaluation complete"
    
    # Evaluate Enformer pretrained
    echo ""
    echo "Evaluating Enformer Pretrained on 20-bin configuration..."
    python step4_evaluate_bins_enformer_pretrained.py \
        --bin-config 20 \
        --device cuda \
        --batch-size 1 \
        --output-tag enformer_pretrained_tfmetric_validation \
        --pickles-dir "${OUTPUT_DIR}"
    
    echo "✓ Enformer pretrained evaluation complete"
fi

# =============================================================================
# SUMMARY
# =============================================================================

echo ""
echo "================================================================================"
echo "VALIDATION PIPELINE COMPLETE"
echo "================================================================================"
echo ""
echo "Output directory: ${OUTPUT_DIR}"
echo ""
echo "Generated files:"
ls -la "${OUTPUT_DIR}/"
echo ""
echo "Stratified pickle directories:"
ls -d "${OUTPUT_DIR}"/stratified_pickles_*bins 2>/dev/null || echo "  (none found)"
echo ""
echo "Performance plots:"
ls "${OUTPUT_DIR}"/performance_*.png 2>/dev/null || echo "  (none found)"
echo ""
echo "Results JSON files:"
ls "${OUTPUT_DIR}"/results_*.json 2>/dev/null || echo "  (none found)"

