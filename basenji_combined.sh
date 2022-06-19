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

module load python3
module load pytorch
module load tensorflow
[ ! -d "env" ] && virtualenv --system-site-packages env
source env/bin/activate

# Share variables
lr=3e-4
batch_size=5
numlines=29295
#numlines=8
validation_numlines=2213
#validation_numlines=4
seq_len=100000
epochs=10
lr_decay=1
embd_pdrop=0
resid_pdrop=0
attn_pdrop=0
organism_tag='human'
pretrain_tag='6000' # this variable can be 'no_pretrain', '3500', '6000', '7000'
model_type_tag='classic'
script_name=$FOO
wandb_project='compare'
loss_type='manual_poisson' # options: MSE, manual_poisson, torch_poisson, cross_entropy
freeze_pretrained_layers='False' #'True'# haven't figured uot how to use boolean so string for now 
unfreeze_pretrained_layers=0 # if this number more than 0 then unfreeze the pretrained layers after # iteration
zero_last_layer='True' 
notes="this_one_uses_MSE_loss"

timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs_basenji

if [ $pretrain_tag == 'no_pretrain' ]; then 
    # The following 3 variables can be changed 
    n_attention_layer=1
    n_head=20
    n_embd=6000 
    logging_path="${logging_path_root}/$organism_tag/$model_type_tag/$pretrain_tag/lr$lr/lrdecay$lr_decay/bs$batch_size/n_att_layer$n_attention_layer/head$n_head/n_embd$n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"
    loading_path="None"
elif [ $pretrain_tag == '6000' ]; then 
    # The following 3 variables might not be changed because only one model of this n_embd is trained
    n_attention_layer=1
    n_head=20
    n_embd=6000
    logging_path="${logging_path_root}/$organism_tag/$model_type_tag/$pretrain_tag/lr$lr/lrdecay$lr_decay/bs$batch_size/n_att_layer$n_attention_layer/head$n_head/n_embd$n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"
    loading_path="./runs/embd_lr3e-4/lrdecay1/bs16/n_att_layer1/head20/n_embd6000/seq_len100000/em_dr0/res_dr0/att_dr/epoch20/nlines100000/04-15-2022_02-37-06/model"
elif [ $pretrain_tag == '7000' ]; then 
    # The following 3 variables might not be changed because only one model of this n_embd is trained
    n_attention_layer=1
    n_head=10
    n_embd=7000
    logging_path="${logging_path_root}/$organism_tag/$model_type_tag/$pretrain_tag/lr$lr/lrdecay$lr_decay/bs$batch_size/n_att_layer$n_attention_layer/head$n_head/n_embd$n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"
    loading_path="./runs/embd_lr3e-4/lrdecay1/bs16/n_att_layer1/head10/n_embd7000/seq_len100000/em_dr0/res_dr0/att_dr/epoch20/nlines100000/04-15-2022_02-39-58/model"
elif [ $pretrain_tag == '3500' ]; then 
    # The following 3 variables might not be changed because only one model of this n_embd is trained
    n_attention_layer=5
    n_head=4
    n_embd=3500
    logging_path="${logging_path_root}/$organism_tag/$model_type_tag/$pretrain_tag/lr$lr/lrdecay$lr_decay/bs$batch_size/n_att_layer$n_attention_layer/head$n_head/n_embd$n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"
    loading_path="./runs_performer/classic_transformer_4embd_lr3e-4/lrdecay1/bs8/n_att_layer5/head4/n_embd3500/seq_len100000/epoch20/nlines100000/04-23-2022_13-33-43/model"
else 
    echo "enter none"
fi


#logging_path="./runs_test/"
mkdir -p $logging_path



python submit_basenji_combined.py \
--logdir $logging_path \
--loaddir $loading_path \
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
--organism_tag $organism_tag \
--model_type_tag $model_type_tag \
--timestamp $timestamp \
--pretrain_tag $pretrain_tag \
--loss_type $loss_type \
--notes $notes \
--freeze_pretrained_layers $freeze_pretrained_layers \
--unfreeze_pretrained_layers $unfreeze_pretrained_layers \
--zero_last_layer $zero_last_layer \
# --script_name $script_name \
# --wandb_project $wandb_project \




