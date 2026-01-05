#!/bin/bash -l

#$ -P aclab
#$ -N valid_pipeline
#$ -j y
#$ -o logs/valid_pipeline_$JOB_ID.log
#$ -l h_rt=24:00:00
#$ -l mem_per_core=16G
#$ -pe omp 8
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -m e

set -euo pipefail

# Create logs directory
mkdir -p logs

echo "=========================================="
echo "VALIDATION PIPELINE - Full Run"
echo "=========================================="
echo "Job ID: ${JOB_ID:-unknown}"
echo "Job Name: ${JOB_NAME:-unknown}"
echo "Hostname: ${HOSTNAME:-unknown}"
echo "Date: $(date)"
echo "=========================================="

# Load required modules
module load python3/3.10
module load gcc
module load blast+ 2>/dev/null || module load ncbi-blast 2>/dev/null || true

# Activate environment
source /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_torch2_10/bin/activate

# Ensure enformer-pytorch is installed
pip install enformer-pytorch --upgrade --quiet
pip install "transformers>=4.40.0" --quiet

# Use absolute path to script directory (SGE copies job scripts to temp location)
SCRIPT_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/validation"
cd "$SCRIPT_DIR"

echo ""
echo "Script directory: $SCRIPT_DIR"
echo "Python: $(which python)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo ""

# Run the full pipeline
# Note: You can add --skip-step0 if train.fa and valid.fa already exist
# Note: You can add --skip-blast if BLAST output already exists
bash "$SCRIPT_DIR/run_full_pipeline_validation.sh"

echo ""
echo "=========================================="
echo "VALIDATION PIPELINE COMPLETED"
echo "Date: $(date)"
echo "=========================================="

