#!/bin/bash -l

#$ -P aclab
#$ -N valid_continue
#$ -j y
#$ -o logs/valid_continue_$JOB_ID.log
#$ -l h_rt=4:00:00
#$ -l mem_per_core=64G
#$ -pe omp 2

module load python3/3.10
source /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/env_torch2_10/bin/activate

OUTPUT_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/validation_blast_out_20260102_205608_scc-a05"
cd "$OUTPUT_DIR"

echo "Starting from Step 1c: Union Coverage"
echo "BLAST file size: $(du -h valid_vs_train.blast.tsv | cut -f1)"

# Step 1c: Find union coverage (needs lots of RAM for 19GB file)
python /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/step1c_find_union_coverage.py \
    --blast-output valid_vs_train.blast.tsv \
    --output-file union_coverage.tsv \
    --bed-output high_similarity_regions.bed \
    --evalue-threshold 1e-5

echo "Step 1c complete. Starting Step 2: Create bins"

# Step 2: Create bins
python /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/step2_create_bins.py \
    --input union_coverage.tsv \
    --output-dir . \
    --bin-configs 20

echo "Step 2 complete. Starting Step 3: Create bin pickles"

# Step 3: Create bin pickles
python /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/validation/step3_create_bin_pickles_valid.py \
    --output-dir . \
    --work-dir /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation \
    --dataset-dir /projectnb/aclab/datasets/basenji/expanded/human/196608 \
    --bin-configs 20

echo "Steps 1c-3 complete!"
