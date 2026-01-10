#!/bin/bash -l
#$ -P aclab
#$ -l h_rt=24:00:00
#$ -l mem_per_core=16G
#$ -pe omp 16
#$ -N homology_pipeline
#$ -j y
#$ -o /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/logs/pipeline_$JOB_ID.log

# =============================================================================
# Full Homology-Stratified Evaluation Pipeline
# Submits the entire pipeline to the cluster
# =============================================================================

set -e

# Configuration
SCRIPT_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts"
WORK_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation"
ENV_PATH="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_torch2_10"

# Create logs directory
mkdir -p "${WORK_DIR}/logs"

echo "================================================================================"
echo "HOMOLOGY-STRATIFIED EVALUATION PIPELINE - CLUSTER JOB"
echo "================================================================================"
echo ""
echo "Job ID: ${JOB_ID}"
echo "Hostname: $(hostname)"
echo "Date: $(date)"
echo "Working directory: ${WORK_DIR}"
echo "Script directory: ${SCRIPT_DIR}"
echo ""

# Activate environment
echo "Activating environment..."
source "${ENV_PATH}/bin/activate"
echo "Python: $(which python)"
echo "Python version: $(python --version)"
echo ""

# Load BLAST module
echo "Loading BLAST module..."
module load blast+ 2>/dev/null || module load ncbi-blast 2>/dev/null || echo "Warning: BLAST module not loaded"
echo ""

# Run the full pipeline
echo "Starting pipeline..."
cd "${SCRIPT_DIR}"

# Run with --skip-step0 if FASTA files already exist
if [ -f "${WORK_DIR}/train.fa" ] && [ -f "${WORK_DIR}/test.fa" ]; then
    echo "FASTA files exist, skipping step 0"
    SKIP_STEP0="--skip-step0"
else
    SKIP_STEP0=""
fi

# Run the pipeline
bash run_full_pipeline.sh ${SKIP_STEP0}

echo ""
echo "================================================================================"
echo "PIPELINE COMPLETE"
echo "================================================================================"
echo "End time: $(date)"

