#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 1

# Request 4 GPU
#$ -l gpus=2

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


module load python3/3.7.9
module load tensorflow/2.3.1
module load pytorch/1.7.0


lr=3e-4
batch_size=4
n_attention_layer=1
n_head=20
n_embd=6000
#numlines=29295
numlines=12
#validation_numlines=2213
validation_numlines=16
seq_len=100000
epochs=2
lr_decay=1
embd_pdrop=0
resid_pdrop=0
attn_pdrop=0
human_mouse='human'




timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs_basenji/
#logging_path="${logging_path_root}no_pretrain/classic/lr$lr/lrdecay$lr_decay/bs$batch_size/n_att_layer$n_attention_layer/head$n_head/n_embd$n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"


logging_path="./runs_test/"
mkdir -p $logging_path



python submit_basenji_classic.py \
--logdir $logging_path \
--learning_rate $lr \
--lr_decay $lr_decay \
--batch_size $batch_size \
--n_attention_layer $n_attention_layer \
--n_head $n_head \
--n_embd $n_embd \
--numlines $numlines \
--validation_numlines $validation_numlines \
--seq_len $seq_len \
--epochs $epochs \
--embd_pdrop $embd_pdrop \
--resid_pdrop $resid_pdrop \
--attn_pdrop $attn_pdrop \
--human_mouse $human_mouse \



