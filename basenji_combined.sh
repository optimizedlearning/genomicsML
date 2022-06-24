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
## -l h_rt=600:00:00

#$ -l gpu_memory=32

module load python3
module load pytorch
module load tensorflow
[ ! -d "env" ] && virtualenv --system-site-packages env
source env/bin/activate

# Share variables
lr=1e-4
batch_size=2 #1 #5
numlines=29295
#numlines=8
validation_numlines=2213
#validation_numlines=4
seq_len=100000
epochs=10
lr_decay='true'
organism_tag='human'
script_name=$FOO
wandb_project='array_tuning' # 'test_fangrui' #  'compare' #
loss_type='manual_poisson' # options: MSE, manual_poisson, torch_poisson, cross_entropy
freeze_pretrained_layers='false' #'True'# haven't figured uot how to use boolean so string for now 
unfreeze_pretrained_layers=0 # if this number more than 0 then unfreeze the pretrained layers after # iteration
zero_last_layer='false' 
notes="this_one_has_batch_norm_in_conv"
model_architecture='enformer_pytorch_adjust' #'bert' #'enformer_pytorch' # 

efa_enformer_n_layer=11
efa_no_batch_norm='false'
efa_no_residual='false'
efa_change_attention_pool_to_max_pool='false'
efa_change_relative_positional_encod_to_normal='false'

br_embd_pdrop=0
br_resid_pdrop=0
br_attn_pdrop=0
br_pretrain_tag='7000' # this variable can be 'no_pretrain', '3500', '6000', '7000'



timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs_basenji
logging_path="${logging_path_root}/$organism_tag/$model_type_tag/$br_pretrain_tag/lr$lr/lrdecay$lr_decay/bs$batch_size/br_n_att_layer$br_n_attention_layer/br_head$br_n_head/br_n_embd$br_n_embd/seq_len$seq_len/epoch$epochs/nlines$numlines/$timestamp"



if [ $br_pretrain_tag == 'no_pretrain' ]; then 
    # The following 3 variables can be changed 
    br_n_attention_layer=1
    br_n_head=20
    br_n_embd=6000 
    
elif [ $br_pretrain_tag == '6000' ]; then 
    # The following 3 variables might not be changed because only one model of this n_embd is trained
    br_n_attention_layer=1
    br_n_head=20
    br_n_embd=6000

elif [ $br_pretrain_tag == '7000' ]; then 
    # The following 3 variables might not be changed because only one model of this n_embd is trained
    br_n_attention_layer=1
    br_n_head=10
    br_n_embd=7000
    
elif [ $br_pretrain_tag == '3500' ]; then 
    # The following 3 variables might not be changed because only one model of this n_embd is trained
    br_n_attention_layer=5
    br_n_head=4
    br_n_embd=3500
else 
    echo "enter none"
fi


#logging_path="./runs_test/"
mkdir -p $logging_path



python submit_basenji_combined.py \
--learning_rate $lr \
--lr_decay $lr_decay \
--batch_size $batch_size \
--numlines $numlines \
--validation_numlines $validation_numlines \
--seq_len $seq_len \
--epochs $epochs \
--organism_tag $organism_tag \
--timestamp $timestamp \
--loss_type $loss_type \
--notes $notes \
--freeze_pretrained_layers $freeze_pretrained_layers \
--unfreeze_pretrained_layers $unfreeze_pretrained_layers \
--zero_last_layer $zero_last_layer \
--model_architecture $model_architecture \
--wandb_project $wandb_project \
--logdir $logging_path \
--br_n_attention_layer $br_n_attention_layer \
--br_n_head $br_n_head \
--br_n_embd $br_n_embd \
--br_pretrain_tag $br_pretrain_tag \
--br_embd_pdrop $br_embd_pdrop \
--br_resid_pdrop $br_resid_pdrop \
--br_attn_pdrop $br_attn_pdrop \
--efa_enformer_n_layer $efa_enformer_n_layer \
--efa_no_batch_norm $efa_no_batch_norm \
--efa_no_residual $efa_no_residual \
--efa_change_attention_pool_to_max_pool $efa_change_attention_pool_to_max_pool \
--efa_change_relative_positional_encod_to_normal $efa_change_relative_positional_encod_to_normal \


# --script_name $script_name \
# --loaddir $loading_path \




