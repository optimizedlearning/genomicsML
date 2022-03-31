#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 1

# Request 4 GPU
#$ -l gpus=1

# Request at least capability 3.5/6.0/7.0
#$ -l gpu_c=7.0

#specify a project
#$ -P aclab

#merge the error and output
# -j y

#send email at the end
#$ -m e

# Set maximum time to 20 days
#$ -l h_rt=600:00:00


<<<<<<< HEAD
module load python3
module load pytorch
module load tensorflow
source env/bin/activate

timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs/pretraining/
logging_path="${logging_path_root}/run_$timestamp"
mkdir -p $logging_path


=======
#module load python3
#module load tensorflow/2.3.1
#module load pytorch/1.10
module load python3/3.7.9
module load tensorflow/2.3.1
module load pytorch/1.7.0
#[ ! -d "env" ] && virtualenv --system-site-packages env
#source env/bin/activate
#pip install -r requirements.txt
>>>>>>> 899c4821f3c6d640e4d6e38b4e6970204c0d214b

python submit_training.py

