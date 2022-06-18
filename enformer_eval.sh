#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 2

# Request 4 GPU
# -l gpus=1

# Request at least capability 3.5/6.0/7.0
# -l gpu_c=3.5

# -l gpu_memory=16

#specify a project
#$ -P aclab

#merge the error and output
#$ -j y

#send email at the end
#$ -m e

# Set maximum time to 20 days
#$ -l h_rt=300:00:00


# module load python3/3.8.6
# module load tensorflow/2.4.1
# module load pytorch/1.7.0

# #source eval_enformer_q36_7/bin/activate

module load python3
module load pytorch
module load tensorflow
[ ! -d "env" ] && virtualenv --system-site-packages env
source env/bin/activate
#pip install -r requirements.txt

lr=3e-4
batch_size=2
n_attention_layer=1
n_head=20
n_embd=6000
#numlines=29295
numlines=8
#validation_numlines=2213
validation_numlines=16
seq_len=100000
epochs=1
lr_decay=1
embd_pdrop=0
resid_pdrop=0
attn_pdrop=0
human_mouse='human'
script_name=$FOO
wandb_project='compare'
notes="this_one_uses_non-library_poisson_loss"


#loading_path="${logging_path_root}load/classic/human/lr$lr/lrdecay$lr_decay/bs$batch_size/n_att_layer$n_attention_layer/head$n_head/n_embd$n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"
loading_path="./runs/embd_lr3e-4/lrdecay1/bs16/n_att_layer1/head20/n_embd6000/seq_len100000/em_dr0/res_dr0/att_dr/epoch20/nlines100000/04-15-2022_02-37-06/model"


timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs_basenji/
logging_path="${logging_path_root}load/classic/human/lr$lr/lrdecay$lr_decay/bs$batch_size/n_att_layer$n_attention_layer/head$n_head/n_embd$n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"


#logging_path="./runs_test/test/"
mkdir -p $logging_path

export CURL_CA_BUNDLE=/etc/ssl/certs/ca-bundle.crt


python submit_enformer_eval.py \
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
--notes $notes \
# --script_name $script_name \
# --wandb_project $wandb_project \
