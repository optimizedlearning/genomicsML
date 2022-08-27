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
# -l h_rt=100:00:00
#$ -l h_rt=600:00:00

# -l gpu_memory=32

# model_script=$1
# submit_model_dir="./model"
# mkdir -p ${submit_model_dir}
# timestamp=$(date +%s)
# submitted_model_script=${submit_dir}/${model_script}.${timestamp}
# cp $model_script $submitted_model_script


module load python3
module load pytorch
module load tensorflow
[ ! -d "env" ] && virtualenv --system-site-packages env
source env/bin/activate

# Share variables
lr=1e-4
batch_size=1 #1 #5
numlines=29295
#numlines=8
validation_numlines=2213
#validation_numlines=4
lr_type='cosine' # 'cosine' 'enformer'
weight_decay=0 #0.01 #0.01 #
grad_norm_clip=0.2 #0.05


# training values 
epochs=10
lr_decay='true'
organism_tag='human'
#script_name=$FOO
loss_type='manual_poisson' # 'MSE' #options: MSE, manual_poisson, torch_poisson, cross_entropy
to_train='true' # 'true' 'false'
include_mouse='true'
task_type='rhesus_caudate_nucleus' # 'basenji', 'pretraining' 'rhesus_caudate_nucleus'
optim_type='adamw' # 'adafactor' 'adamw' 'adamw_norm'


# general info
#wandb_project='pretraining' #'change_enformer_train' 'test_fangrui' 'array_tuning' 'compare' 'pretraining'
wandb_project='pretraining'
#wandb_project='change_enformer_train'
model_architecture='enformer_rewrite' # Options: 'enformer_rewrite' 'pretrained_enformer''enformer_pytorch' 'bert'  #
wandb_offline='false'
no_wandb='false'
notes="196k_pretraining_again"

# pretraining
pretrain_length=196 # 100 196
both_middle_100k='false'
mlm_dataset_size=500
freeze_pretrained_layers_test='false'

# bert
br_embd_pdrop=0
br_resid_pdrop=0
br_attn_pdrop=0
br_pretrain_tag='no_pretrain' # this variable can be 'no_pretrain', '3500', '6000', '7000'
br_seq_len=196608
br_freeze_pretrained_layers='false' #'True'# haven't figured uot how to use boolean so string for now 
br_unfreeze_pretrained_layers=0 # if this number more than 0 then unfreeze the pretrained layers after # iteration
br_zero_last_layer='false' 


# enformer
efa_enformer_n_layer=10
efa_no_batch_norm='false'
efa_no_residual='false'
efa_change_attention_pool_to_max_pool='false'
efa_change_relative_positional_encod_to_normal='false'


# rewrite our model 
ro_n_attention_layer=1
ro_n_head=8
ro_n_embd=6000 #1536 # 
ro_embd_pdrop=0
ro_resid_pdrop=0
ro_attn_pdrop=0
ro_seq_len=196608
ro_n_encod=5
ro_token_embd='false' #'true' 'false' 
ro_enformer_n_cnn_layer_coefficient=1

# shared 
ro_attention_type='enformer' # 'enformer', 'enformer_no_out', 'bert', 'performer','enformer_performer_attention''enformer_no_out_less_linear1''enformer_no_out_less_linear2' 
ro_conv_type='enformer' # options: 'enformer_residual_resnet_kernel_pointwise', 'enformer_residual_resnet_kernel', 'enformer', 'enformer_max_pool', 'enformer_residual_for_pointwise_kernel', 'enformer_residual_for_kernel',  'enformer_residual_for_pointwise', 'bert_embd', 'bert_residual_pointwise', 'bert_max_pool', 'bert_atten_pool'
ro_no_cut='false'
ro_pretrained_pretraining='false'
ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/offline-run-20220819_153046-2ge9740z/files/model'
no_pretrain_last_layer='true' 

# only pretraining 
ro_pretrain_middle_896='false'
ro_pretrain_middle_1536='false'

# only basenji 
ro_softplus='true'

# bert
ro_posi_embd='false' #'true' 'false' 
ro_mid_norm='false' #'true' 'false' 

# enformer 
ro_final_pointwise='false'
ro_use_checkpointing='false'

ro_enformer_dim=1536
ro_enformer_depth=5
ro_enformer_heads=8
ro_enformer_target_length=896
ro_enformer_attn_dim_key=64
ro_enformer_dropout_rate=0.4 #0.4
ro_enformer_attn_dropout=0.05
ro_enformer_pos_dropout=0.01
ro_enformer_use_checkpointing='false'
ro_enformer_use_convnext='false'
ro_enformer_num_downsamples=7    # genetic sequence is downsampled 2 ** 7 == 128x in default Enformer - can be changed for higher resolution
ro_enformer_dim_divisible_by=128

ro_performer_dim=1536
ro_performer_depth=5
ro_performer_heads=8
ro_performer_feature_redraw_interval=1000
ro_performer_nb_features=256
ro_performer_ff_mult=2



timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs_basenji
logging_path="${logging_path_root}/$organism_tag/$model_type_tag/$br_pretrain_tag/lr$lr/lrdecay$lr_decay/bs$batch_size/br_n_att_layer$br_n_attention_layer/br_head$br_n_head/br_n_embd$br_n_embd/seq_len$br_seq_len/epoch$epochs/nlines$numlines/$timestamp"



if [ $br_pretrain_tag == 'no_pretrain' ]; then 
    # The following 3 variables can be changed 
    br_n_attention_layer=5
    br_n_head=10
    br_n_embd=3500 
    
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
--model_architecture $model_architecture \
--learning_rate $lr \
--lr_decay $lr_decay \
--batch_size $batch_size \
--numlines $numlines \
--validation_numlines $validation_numlines \
--br_seq_len $br_seq_len \
--epochs $epochs \
--organism_tag $organism_tag \
--timestamp $timestamp \
--loss_type $loss_type \
--wandb_offline $wandb_offline \
--weight_decay $weight_decay \
--lr_type $lr_type \
--notes $notes \
--to_train $to_train \
--task_type $task_type \
--optim_type $optim_type \
--grad_norm_clip $grad_norm_clip \
--include_mouse $include_mouse \
--wandb_project $wandb_project \
--logdir $logging_path \
--pretrain_length $pretrain_length \
--no_wandb $no_wandb \
--no_pretrain_last_layer $no_pretrain_last_layer \
--freeze_pretrained_layers_test $freeze_pretrained_layers_test \
--mlm_dataset_size $mlm_dataset_size \
--br_n_attention_layer $br_n_attention_layer \
--br_n_head $br_n_head \
--br_n_embd $br_n_embd \
--br_pretrain_tag $br_pretrain_tag \
--br_embd_pdrop $br_embd_pdrop \
--br_resid_pdrop $br_resid_pdrop \
--br_attn_pdrop $br_attn_pdrop \
--br_freeze_pretrained_layers $br_freeze_pretrained_layers \
--br_unfreeze_pretrained_layers $br_unfreeze_pretrained_layers \
--br_zero_last_layer $br_zero_last_layer \
--ro_n_attention_layer $ro_n_attention_layer \
--ro_n_head $ro_n_head \
--ro_n_embd $ro_n_embd \
--ro_embd_pdrop $ro_embd_pdrop \
--ro_resid_pdrop $ro_resid_pdrop \
--ro_attn_pdrop $ro_attn_pdrop \
--ro_seq_len $ro_seq_len \
--ro_token_embd $ro_token_embd \
--ro_posi_embd $ro_posi_embd \
--ro_n_encod $ro_n_encod \
--ro_mid_norm $ro_mid_norm \
--ro_final_pointwise $ro_final_pointwise \
--ro_attention_type $ro_attention_type \
--ro_conv_type $ro_conv_type \
--ro_softplus $ro_softplus \
--ro_use_checkpointing $ro_use_checkpointing \
--both_middle_100k $both_middle_100k \
--ro_enformer_dim $ro_enformer_dim \
--ro_enformer_depth $ro_enformer_depth \
--ro_enformer_heads $ro_enformer_heads \
--ro_enformer_target_length $ro_enformer_target_length \
--ro_enformer_attn_dim_key $ro_enformer_attn_dim_key \
--ro_enformer_dropout_rate $ro_enformer_dropout_rate \
--ro_enformer_attn_dropout $ro_enformer_attn_dropout \
--ro_enformer_pos_dropout $ro_enformer_pos_dropout \
--ro_enformer_use_checkpointing $ro_enformer_use_checkpointing \
--ro_enformer_use_convnext $ro_enformer_use_convnext \
--ro_enformer_num_downsamples $ro_enformer_num_downsamples \
--ro_enformer_dim_divisible_by $ro_enformer_dim_divisible_by \
--ro_enformer_n_cnn_layer_coefficient $ro_enformer_n_cnn_layer_coefficient \
--ro_performer_dim $ro_performer_dim \
--ro_performer_depth $ro_performer_depth \
--ro_performer_heads $ro_performer_heads \
--ro_performer_feature_redraw_interval $ro_performer_feature_redraw_interval \
--ro_performer_nb_features $ro_performer_nb_features \
--ro_performer_ff_mult $ro_performer_ff_mult \
--ro_no_cut $ro_no_cut \
--ro_pretrained_pretraining $ro_pretrained_pretraining \
--ro_pretrained_path $ro_pretrained_path \
--ro_pretrain_middle_896 $ro_pretrain_middle_896 \
--ro_pretrain_middle_1536 $ro_pretrain_middle_1536 \
--efa_enformer_n_layer $efa_enformer_n_layer \
--efa_no_batch_norm $efa_no_batch_norm \
--efa_no_residual $efa_no_residual \
--efa_change_attention_pool_to_max_pool $efa_change_attention_pool_to_max_pool \
--efa_change_relative_positional_encod_to_normal $efa_change_relative_positional_encod_to_normal \


# --script_name $script_name \
# --loaddir $loading_path \