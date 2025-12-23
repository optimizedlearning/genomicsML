#!/bin/bash -l

#$ -P aclab                  # Specify the project
#$ -N eval_official_enf      # Job name
#$ -j y                       # Merge output and error files
#$ -o logs/eval_tf_official_$JOB_ID.log  # Output log file
#$ -l h_rt=10:00:00          # Runtime (10 hours)
#$ -l mem_per_core=16G       # Memory per core
#$ -pe omp 4                 # Number of cores
#$ -l gpus=1                 # Request 1 GPU
#$ -l gpu_c=7.0              # Request V100 (7.0) to avoid H200

# Create logs directory if it doesn't exist
mkdir -p logs

# Print job information
echo "=========================================="
echo "Job ID: $JOB_ID"
echo "Job Name: $JOB_NAME"
echo "Hostname: $HOSTNAME"
echo "Date: $(date)"
echo "=========================================="
echo ""

module load python3/3.10
module load gcc

# Activate conda environment
source ~/.bashrc
source /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_vance/bin/activate

# Check if TensorFlow is available
python -c "import tensorflow as tf; print(f'TensorFlow version: {tf.__version__}')"
python -c "import tensorflow_hub as hub; print('TensorFlow Hub available')"

# Working directory
WORK_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/blast_out_20251126_190657_scc-yj3"

cd $WORK_DIR

echo ""
echo "Working directory: $WORK_DIR"
echo "Model: Official DeepMind Enformer (TensorFlow Hub)"
echo ""
echo "=========================================="
echo "Starting evaluation..."
echo "=========================================="
echo ""

# Run evaluation on all bin configurations
# Uses the official Enformer from TensorFlow Hub
python step4_evaluate_bins_tf_official.py \
    --bin-configs 20 \
    --head human \
    --batch-size 1 \
    --output-tag official_enformer

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "Evaluation completed with exit code: $EXIT_CODE"
echo "Date: $(date)"
echo "=========================================="
echo ""
echo "Results saved to:"
echo "  - evaluation_summary_official_enformer.json"
echo "  - results_5bins_official_enformer.json"
echo "  - results_10bins_official_enformer.json"
echo "  - results_20bins_official_enformer.json"
echo "  - performance_5bins_official_enformer.png"
echo "  - performance_10bins_official_enformer.png"
echo "  - performance_20bins_official_enformer.png"

exit $EXIT_CODE

