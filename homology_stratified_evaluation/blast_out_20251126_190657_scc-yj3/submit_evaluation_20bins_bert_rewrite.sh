#!/bin/bash -l

#$ -P aclab
#$ -N eval_20bins_bert_rewrite
#$ -j y
#$ -o logs/eval_20bins_bert_rewrite_$JOB_ID.log
#$ -l h_rt=12:00:00
#$ -l mem_per_core=16G
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -m e

set -euo pipefail

mkdir -p logs

module load python3/3.10
module load ucscutils
module load gcc

source /projectnb/aclab/fangruih/genomicsML_v2/genomicsML/env_vance/bin/activate

CHECKPOINT="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20221023_194124-2uududie/files/model"
WORK_DIR="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/blast_out_20251126_190657_scc-yj3"

cd "$WORK_DIR"

echo "=========================================="
echo "Job ID: ${JOB_ID:-unknown}"
echo "Job Name: ${JOB_NAME:-unknown}"
echo "Hostname: ${HOSTNAME:-unknown}"
echo "Date: $(date)"
echo "Work dir: $WORK_DIR"
echo "Checkpoint: $CHECKPOINT"
echo "=========================================="

python step4_evaluate_bins.py \
  --checkpoint "$CHECKPOINT" \
  --device cuda \
  --bin-configs 20 \
  --head human \
  --batch-size 1 \
  --output-tag bert_rewrite

