#!/bin/bash -l

#$ -P aclab
#$ -N bert_rewrite_valid_eval
#$ -j y
#$ -o logs/bert_rewrite_valid_eval_$JOB_ID.log
#$ -l h_rt=12:00:00
#$ -l mem_per_core=16G
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -m e

set -euo pipefail

# Create logs directory
mkdir -p logs

echo "=========================================="
echo "BERT_rewrite Evaluation on VALIDATION bins"
echo "=========================================="
echo "Job ID: ${JOB_ID:-unknown}"
echo "Job Name: ${JOB_NAME:-unknown}"
echo "Hostname: ${HOSTNAME:-unknown}"
echo "Date: $(date)"
echo "=========================================="

# Configuration - Use absolute paths (SGE copies job scripts to temp location)
SCRIPT_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/validation"
WORK_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation"
OUTPUT_DIR=$(ls -td ${WORK_DIR}/validation_blast_out_* 2>/dev/null | head -1)

if [ -z "$OUTPUT_DIR" ]; then
    echo "Error: No validation_blast_out directory found!"
    echo "Run the full pipeline first: qsub submit_full_pipeline.sh"
    exit 1
fi

echo "Using output directory: $OUTPUT_DIR"

CHECKPOINT="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20221023_194124-2uududie/files/model"

# Load required modules
module load python3/3.10
module load gcc

# Activate environment
source /projectnb/aclab/fangruih/genomicsML_v2/genomicsML/env_vance/bin/activate

# Navigate to output directory
cd "$OUTPUT_DIR"

echo ""
echo "Checkpoint: $CHECKPOINT"
echo "Python: $(which python)"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")')"
echo ""

# Copy evaluation script if not present
if [ ! -f "step4_evaluate_bins_tfmetric.py" ]; then
    cp "${WORK_DIR}/scripts/step4_evaluate_bins_tfmetric.py" .
fi

# Run evaluation
echo "Starting BERT_rewrite evaluation on VALIDATION bins..."
python step4_evaluate_bins_tfmetric.py \
    --checkpoint "$CHECKPOINT" \
    --bin-config 20 \
    --device cuda \
    --batch-size 1 \
    --output-tag bert_rewrite_tfmetric_validation \
    --pickles-dir "$OUTPUT_DIR"

echo ""
echo "=========================================="
echo "BERT_rewrite Evaluation COMPLETED"
echo "Date: $(date)"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - results_20bins_bert_rewrite_tfmetric_validation.json"
echo "  - performance_20bins_bert_rewrite_tfmetric_validation.png"

