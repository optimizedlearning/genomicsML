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
n_attention_layer=8
n_head=8
n_embd=1024
numlines=10000
seq_len=100000
epochs=200
lr_decay=1
embd_pdrop=0.1
resid_pdrop=0.1
attn_pdrop=0.1


timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs/
logging_path="${logging_path_root}lr_$lr/lr_decay_$lr_decay/batch_size$batch_size/n_attention_layer$n_attention_layer/n_head$n_head/n_embd_$n_embd/seq_size$seq_size/embd_pdrop$embd_pdrop/resid_pdrop$resid_pdrop/attn_pdrop$attn_pdrop/epochs$epochs/numlines$numlines/run_$timestamp"
mkdir -p $logging_path

#logging_path="${logging_path_root}/$genome_file_name/blank_$prob_blank/random_$prob_random/seq_$seq_size/shift_$shift_size/token_$token_size/layer_$n_layer/head_$n_head/embd_$n_embd/lr_$lr/wd_$weight_decay/batchsize_$batch_size/z_resid_${use_z_residuals}/control_$random_control/run_$timestamp"

#mkdir -p $logging_path/checkpoints


python submit_training.py \
--logdir $logging_path \
--learning_rate $lr \
--lr_decay $lr_decay \
--batch_size $batch_size \
--n_attention_layer $n_attention_layer \
--n_head $n_head \
--n_embd $n_embd \
--numlines $numlines \
--seq_len $seq_len \
--epochs $epochs \
--embd_pdrop $embd_pdrop \
--resid_pdrop $resid_pdrop \
--attn_pdrop $attn_pdrop \



#FIX THIS
#timestamp=$(date +%m-%d-%Y_%H-%M-%S)
#logging_path_root=./runs/pretraining/
#logging_path="${logging_path_root}/run_$timestamp"
#mkdir -p $logging_path

#[ ! -d "env" ] && virtualenv --system-site-packages env
#source env/bin/activate
#pip install -r requirements.txt

#python submit_training.py


