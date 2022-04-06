#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 1

# Request 4 GPU
#$ -l gpus=2

# Request at least capability 3.5/6.0/7.0
#$ -l gpu_c=3.5

#specify a project
#$ -P aclab

#merge the error and output
# -j y

#send email at the end
#$ -m e

# Set maximum time to 20 days
#$ -l h_rt=600:00:00


module load python3/3.7.9
module load tensorflow/2.3.1
module load pytorch/1.7.0

lr=3e-4
batch_size=16
n_layer=8
n_head=8
n_embd=200
numlines=2000
seq_size=100000



timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs/test_path/
logging_path="${logging_path_root}lr_$lr/batch_size$batch_size/n_layer$n_layer/n_head$n_head/numlines$numlines/seq_size$seq_size/run_$timestamp"
mkdir -p $logging_path

#logging_path="${logging_path_root}/$genome_file_name/blank_$prob_blank/random_$prob_random/seq_$seq_size/shift_$shift_size/token_$token_size/layer_$n_layer/head_$n_head/embd_$n_embd/lr_$lr/wd_$weight_decay/batchsize_$batch_size/z_resid_${use_z_residuals}/control_$random_control/run_$timestamp"

#mkdir -p $logging_path/checkpoints


python submit_training.py \
--logdir $logging_path \
--learning_rate $lr \
--batch_size $batch_size \
--n_layer $n_layer \
--n_head $n_head \
--n_embd $n_embd \
--numlines $numlines \
--seq_size $seq_size \




#FIX THIS
#timestamp=$(date +%m-%d-%Y_%H-%M-%S)
#logging_path_root=./runs/pretraining/
#logging_path="${logging_path_root}/run_$timestamp"
#mkdir -p $logging_path

#[ ! -d "env" ] && virtualenv --system-site-packages env
#source env/bin/activate
#pip install -r requirements.txt

#python submit_training.py


