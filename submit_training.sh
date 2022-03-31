#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 8

# Request 4 GPU
#$ -l gpus=1

# Request at least capability 3.5 /6.0/7.0
# -l gpu_c=7.0

#specify a project
#$ -P aclab

#merge the error and output
#$ -j y

#send email at the end
#$ -m e



module load python3
module load pytorch
module load tensorflow
source env/bin/activate

timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs/pretraining/
logging_path="${logging_path_root}/run_$timestamp"
mkdir -p $logging_path



python submit_training.py

