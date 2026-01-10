#!/bin/bash
#
# Full Pipeline for Homology-Stratified Evaluation
# This script runs all steps from 0 to 4 to generate homology-stratified test data
# and optionally evaluate a model on the stratified bins.
#
# Usage:
#   ./run_full_pipeline.sh [--skip-step0] [--skip-blast] [--evaluate-only] [--checkpoint PATH]
#
# Steps:
#   Step 0: Convert pickle files to FASTA (train.fa, test.fa)
#   Step 1: Run BLAST to measure similarity
#   Step 1c: Find union coverage of aligned regions
#   Step 2: Create bins based on union coverage
#   Step 3: Create bin-stratified pickle files
#   Step 4: Evaluate model on bins (optional, requires --checkpoint)

set -e  # Exit on error

# =============================================================================
# CONFIGURATION
# =============================================================================

# Paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="$(dirname "$SCRIPT_DIR")"
DATASET_DIR="/projectnb/aclab/datasets/basenji/expanded/human/196608"

# Output directory (with timestamp)
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
HOSTNAME=$(hostname -s)
OUTPUT_DIR="${WORK_DIR}/blast_out_${TIMESTAMP}_${HOSTNAME}"

# Environment
ENV_PATH="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_torch2_10"

# BLAST settings
NUM_THREADS=${NUM_THREADS:-16}
EVALUE_THRESHOLD="1e-5"

# Bin configurations
NUM_BINS="5 10 20"

# Parse command line arguments
SKIP_STEP0=false
SKIP_BLAST=false
EVALUATE_ONLY=false
CHECKPOINT=""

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
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --skip-step0      Skip FASTA conversion (use existing train.fa/test.fa)"
            echo "  --skip-blast      Skip BLAST (use existing BLAST output)"
            echo "  --evaluate-only   Only run evaluation (requires existing bin pickles)"
            echo "  --checkpoint PATH Path to model checkpoint for evaluation"
            echo "  --output-dir DIR  Output directory (default: timestamped)"
            echo "  --help            Show this help message"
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
echo "HOMOLOGY-STRATIFIED EVALUATION PIPELINE"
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
Run Configuration
=================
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
Checkpoint: ${CHECKPOINT}
EOF

# =============================================================================
# STEP 0: Convert pickle files to FASTA
# =============================================================================

if [ "$EVALUATE_ONLY" = false ] && [ "$SKIP_STEP0" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 0: Converting pickle files to FASTA"
    echo "================================================================================"
    
    python "${SCRIPT_DIR}/step0_pickle_to_fasta.py" \
        --dataset-dir "${DATASET_DIR}" \
        --output-dir "${WORK_DIR}" \
        --splits train test
    
    echo "✓ Step 0 complete"
else
    echo "Skipping Step 0 (using existing FASTA files)"
fi

# =============================================================================
# STEP 1: Run BLAST
# =============================================================================

if [ "$EVALUATE_ONLY" = false ] && [ "$SKIP_BLAST" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 1: Running BLAST"
    echo "================================================================================"
    
    TRAIN_FASTA="${WORK_DIR}/train.fa"
    TEST_FASTA="${WORK_DIR}/test.fa"
    BLAST_DB_DIR="${OUTPUT_DIR}/blast_db"
    BLAST_OUTPUT="${OUTPUT_DIR}/test_vs_train.blast.tsv"
    
    # Check input files
    if [ ! -f "${TRAIN_FASTA}" ] || [ ! -f "${TEST_FASTA}" ]; then
        echo "Error: FASTA files not found. Run step 0 first."
        exit 1
    fi
    
    # Load BLAST module
    module load blast+ 2>/dev/null || module load ncbi-blast 2>/dev/null || true
    
    # Check BLAST availability
    if ! command -v makeblastdb &> /dev/null || ! command -v blastn &> /dev/null; then
        echo "Error: BLAST not found. Please load BLAST module."
        exit 1
    fi
    
    # Create BLAST database
    echo "Creating BLAST database..."
    mkdir -p "${BLAST_DB_DIR}"
    makeblastdb \
        -in "${TRAIN_FASTA}" \
        -out "${BLAST_DB_DIR}/train_db" \
        -dbtype nucl \
        -title "Training sequences" \
        -parse_seqids
    
    # Run BLAST
    echo "Running BLAST search..."
    blastn \
        -db "${BLAST_DB_DIR}/train_db" \
        -query "${TEST_FASTA}" \
        -out "${BLAST_OUTPUT}" \
        -evalue 1.0 \
        -outfmt "6 qseqid sseqid qlen slen qstart qend sstart send length pident nident mismatch positive gapopen gaps ppos evalue bitscore score qcovs qcovhsp sstrand" \
        -num_threads ${NUM_THREADS} \
        -max_target_seqs 1000
    
    echo "✓ BLAST complete"
    
    # Step 1c: Find union coverage
    echo ""
    echo "Finding union coverage..."
    python "${SCRIPT_DIR}/step1c_find_union_coverage.py" \
        --blast-output "${BLAST_OUTPUT}" \
        --output-file "${OUTPUT_DIR}/union_coverage.tsv" \
        --bed-output "${OUTPUT_DIR}/high_similarity_regions.bed" \
        --evalue-threshold ${EVALUE_THRESHOLD}
    
    echo "✓ Union coverage complete"
else
    echo "Skipping BLAST (using existing output)"
    # Find existing output directory
    if [ "$EVALUATE_ONLY" = true ]; then
        # Use latest existing directory
        OUTPUT_DIR=$(ls -td ${WORK_DIR}/blast_out_* 2>/dev/null | head -1)
        if [ -z "$OUTPUT_DIR" ]; then
            echo "Error: No existing blast_out directory found"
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
    cp "${SCRIPT_DIR}/step2_create_bins.py" "${OUTPUT_DIR}/"
    cd "${OUTPUT_DIR}"
    python step2_create_bins.py
    
    echo "✓ Step 2 complete"
fi

# =============================================================================
# STEP 3: Create bin-stratified pickle files
# =============================================================================

if [ "$EVALUATE_ONLY" = false ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 3: Creating bin-stratified pickle files"
    echo "================================================================================"
    
    # Update step3 script paths and copy to output directory
    sed "s|OUTPUT_BASE = .*|OUTPUT_BASE = Path(\"${OUTPUT_DIR}\")|" \
        "${SCRIPT_DIR}/step3_create_bin_pickles.py" > "${OUTPUT_DIR}/step3_create_bin_pickles.py"
    
    cd "${OUTPUT_DIR}"
    python step3_create_bin_pickles.py
    
    echo "✓ Step 3 complete"
fi

# =============================================================================
# STEP 4: Evaluate model (optional)
# =============================================================================

if [ -n "$CHECKPOINT" ]; then
    echo ""
    echo "================================================================================"
    echo "STEP 4: Evaluating model on bins"
    echo "================================================================================"
    
    # Copy evaluation script to output directory
    cp "${SCRIPT_DIR}/step4_evaluate_bins_tfmetric.py" "${OUTPUT_DIR}/"
    
    cd "${OUTPUT_DIR}"
    
    for BIN_CONFIG in 5 10 20; do
        echo ""
        echo "Evaluating ${BIN_CONFIG}-bin configuration..."
        python step4_evaluate_bins_tfmetric.py \
            --checkpoint "${CHECKPOINT}" \
            --bin-config ${BIN_CONFIG} \
            --device cuda \
            --batch-size 1 \
            --pickles-dir "${OUTPUT_DIR}"
    done
    
    echo "✓ Step 4 complete"
else
    echo ""
    echo "Skipping Step 4 (no checkpoint provided)"
    echo "To evaluate, run with: --checkpoint /path/to/model.pt"
fi

# =============================================================================
# SUMMARY
# =============================================================================

echo ""
echo "================================================================================"
echo "PIPELINE COMPLETE"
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
echo "To evaluate a model on the bins, run:"
echo "  python ${SCRIPT_DIR}/step4_evaluate_bins_tfmetric.py \\"
echo "    --checkpoint /path/to/model.pt \\"
echo "    --bin-config 20 \\"
echo "    --device cuda \\"
echo "    --pickles-dir ${OUTPUT_DIR}"

