#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 8

# Request 4 GPU
# -l gpus=1

# Request at least capability 3.5/6.0/7.0
# -l gpu_c=7.0

#specify a project
#$ -P aclab

#merge the error and output
#$ -j y

#send email at the end
#$ -m e

# Set maximum time to 20 days
#   -l h_rt=600:00:00
#  -l h_rt=600:00:00
set -e
set -x

# IF THE LAST THING OUTPUT BY THIS SCRIPT IS NOT "all done, no errors!"
# THEN THERE WAS AN ERROR! CHECK THE FINAL OUTPUT TO SEE THE LAST THING THAT WAS RUN.


###### VARIABLES TO BE SET BY USER (MAKE A COPY OF THIS SCRIPT AND CHANGE THEM)

# base directory to store the output data: you should change this!
# OUTPUT_BASE=/projectnb/aclab/cutkosky/genomics_fangrui_debug/data
OUTPUT_BASE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data

# # chicken
# # organism naming. Output will be stored in $OUPUT_BASE/$ORGANISM. You should change this too!
# ORGANISM_ORIGINAL=species_chicken_debug_again
# ORGANISM=${ORGANISM_ORIGINAL}_reassigned

# # gap and fasta files, and the txt file taken as input by basenji_data.py (again, should be changed!)
# GAP_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_chicken/galGal6.gap.bed
# FASTA_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_chicken/galGal6.fa

# TXT_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/data/chicken_5_June8.txt

# # chrom.sizes file and chain file used by the reasssignment script (also needs to be changed)
# CHROM_SIZES=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_chicken/galGal6.chrom.sizes 
# ALIGNMENT=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_chicken/galGal6ToHg38.over.chain 


# COW
# organism naming. Output will be stored in $OUPUT_BASE/$ORGANISM. You should change this too!
ORGANISM_ORIGINAL=cattle_nooverlap
ORGANISM=${ORGANISM_ORIGINAL}_reassigned
GAP_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9.gap.bed
FASTA_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9.fa
TXT_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/data/species_cattle_test_new/targets.txt
# chrom.sizes file and chain file used by the reasssignment script (also needs to be changed)
CHROM_SIZES=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9.chrom.sizes
ALIGNMENT=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9ToHg38.over.chain


####### INTERNAL VARIABLES (SHOULD NOT NEED TO CHANGE)

# code sources: COPY_FANGRUI_BASE is a copy of the code at FANGRUI_BASE created on June 11 2023
# this way, the script will continue to work hopefully even if the code at FANGRUI_BASE changes.
COPY_FANGRUI_BASE=/projectnb/aclab/cutkosky/genomics_fangrui_debug/basenji_data_generation/basenji
FANGRUI_BASE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji
COPY_FANGRUI_BASE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/basenji_data_generation/basenji

OUTPUT_ORIGINAL=${OUTPUT_BASE}/${ORGANISM_ORIGINAL}
OUTPUT_REASSIGNED=${OUTPUT_BASE}/${ORGANISM}
# SCRIPT_DIR=/projectnb/aclab/cutkosky/genomics_fangrui_debug/script
SCRIPT_DIR=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/script


source ${SCRIPT_DIR}/scc_setup.sh

cd ${COPY_FANGRUI_BASE}/tutorials/

# # use this to get txt file and tf record (not sure if the tfrecord here is used )
echo "about to basenji2"
python ${COPY_FANGRUI_BASE}/bin/basenji_data2.py \
-g ${GAP_FILE} \
-l 196608 \
--local \
-o ${OUTPUT_ORIGINAL} \
-p 8 \
-t .1 \
 -v .1 \
-w 128 \
${FASTA_FILE} \
${TXT_FILE} 

echo "end to basenji2"

# Generate pickle files of pytorch tensors for non-reassigned data
# This should be the same as the original experiments hopefully.
# python ${SCRIPT_DIR}/expanded_basenji.py \
# --organism ${ORGANISM_ORIGINAL} \
# --split 'valid' \
# --input_dir ${OUTPUT_BASE} \
# --output_dir ${OUTPUT_BASE}


# python ${SCRIPT_DIR}/expanded_basenji.py \
# --organism ${ORGANISM_ORIGINAL} \
# --split 'train' \
# --input_dir ${OUTPUT_BASE} \
# --output_dir ${OUTPUT_BASE}

# You should now have bed files, tf record files, and pickle files for original data

# UP TO HERE 

# copy data to begin reassigning train/test labels
cp -r ${OUTPUT_ORIGINAL} ${OUTPUT_REASSIGNED}




echo "about to reassign..."

/projectnb/aclab/utils2/reassignTrainSeqs.sh \
${OUTPUT_REASSIGNED}/sequences.bed \
${CHROM_SIZES} \
${ALIGNMENT} \
${OUTPUT_REASSIGNED}/sequences_reassigned.bed

cat ${OUTPUT_REASSIGNED}/sequences_reassigned.bed | grep train > ${OUTPUT_REASSIGNED}/sequences_reassigned_grouped.bed
cat ${OUTPUT_REASSIGNED}/sequences_reassigned.bed | grep valid >> ${OUTPUT_REASSIGNED}/sequences_reassigned_grouped.bed
# cat ${OUTPUT_REASSIGNED}/sequences_reassigned.bed | grep test >> ${OUTPUT_REASSIGNED}/sequences_reassigned_grouped.bed # this last line hopefully does nothing, but just in case
mv ${OUTPUT_REASSIGNED}/sequences_reassigned_grouped.bed ${OUTPUT_REASSIGNED}/sequences_reassigned.bed # overwrite original sequences_reassigned with grouped one

# overwrite sequences.bed so that basenji_data_hack can use it
# Notice that we've already saved the original data so this is not deleting anything
mv ${OUTPUT_REASSIGNED}/sequences_reassigned.bed ${OUTPUT_REASSIGNED}/sequences.bed

echo "about to regenerate reassigned tfrecords..."

rm -r -f ${OUTPUT_REASSIGNED}/tfrecords
# UP TO HERE 

# basenji_data_hack has been changed as the original version did not run without errors when
# I tried it. The changes were fairly minor, run a diff to see what they were.
python ${SCRIPT_DIR}/basenji_data_hack.py \
-g ${GAP_FILE} \
-l 196608 \
--local \
-o ${OUTPUT_REASSIGNED} \
-p 8 \
-t .1 \
-v .1 \
-w 128 \
${FASTA_FILE} \
${TXT_FILE}


echo "about to run expansion..."

# # A couple  of changes have been made to expanded_basenji.py (basically just fixing typos in variable names)
python ${SCRIPT_DIR}/expanded_basenji.py \
--organism ${ORGANISM} \
--split 'valid' \
--input_dir ${OUTPUT_BASE} \
--output_dir ${OUTPUT_BASE}


python ${SCRIPT_DIR}/expanded_basenji.py \
--organism ${ORGANISM} \
--split 'train' \
--input_dir ${OUTPUT_BASE} \
--output_dir ${OUTPUT_BASE}


# You should now have bed files, tf record files, and pickle files for reassigned data

echo "all done, no errors!"
