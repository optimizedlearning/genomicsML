#!/bin/bash -l

# Request 8 CPUs
#$ -pe omp 1

# Request 4 GPU
#$ -l gpus=1

# Request at least capability 3.5/6.0/7.0
#$ -l gpu_c=8.0

#specify a project
#$ -P aclab

#merge the error and output
#$ -j y

#send email at the end
#$ -m e

# Set maximum time to 50 hours
#$ -l h_rt=20:00:00 


# -l gpu_memory=48G

# Give the job a name (default: script name)
#$ -N f800_n3_3e-5



module load python3/3.10 ucscutils gcc cuda/11.8 torch/2.1
module load ucscutils
module load gcc
module load cuda/11.8
source env_vance/bin/activate



# SHARED TRAINING VARIABLE
lr=3e-5  #3e-5
weight_decay=1e-4 #1e-4 #0.001 #0 #0.001 #0.01 #0.01 
ro_pretrained_pretraining='true'
freeze_pretrained_layers_test='false'
# id_name='pig_td_13_y_freeze_12_20_2023_08_13_19' #'pig_td_1_y_12_03_2023_20_20_09'
# wandb_resume='true'
id_name='none' #'pig_td_1_y_12_03_2023_20_20_09'
wandb_resume='false'


# FOLLOWUP experiments 

# contribution score experiment
contribution_score="none" # options: none, input_gradient_multiple_positions,input_gradient_single_position,attention_avg

# distribution experiment
track_distribution=0


finetune_mouse='false'

# num tracks experiments
num_tracks=800 #options: 1,100,200,500,800,1000,1500,1643; 0 means not use this one 

# correlation experiments
corr_tissue="none" #options: adipose, hypothalamus, liver, lung, skeletal muscle, spleen


epochs=10 #10
batch_size=1  
numlines=10
validation_numlines=2213
lr_type='cosine' # 'cosine' 'enformer'
grad_norm_clip=0.2 #0.05
lr_decay='true'
organism_tag='human'
loss_type='manual_poisson' #'manual_poisson' # 'MSE' #options: MSE, manual_poisson, torch_poisson, cross_entropy
to_train='true' # 'true' 'false'
notes="half"
max_train_examples=0 #1000000000 #8936  #4164 #  #4160 #10000
optim_type='adamw' # 'adafactor' 'adamw' 'adamw_norm'
timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path_root=./runs_basenji
logging_path="${logging_path_root}/$organism_tag/$model_type_tag/$br_pretrain_tag/lr$lr/lrdecay$lr_decay/bs$batch_size/br_n_att_layer$br_n_attention_layer/br_head$br_n_head/br_n_embd$br_n_embd/seq_len$br_seq_len/epoch$epochs/nlines$numlines/$timestamp"
metric_type="tf" #"enformer_pytorch" The "tf" version is from enformer people and is cumulative, "enformer_pytorch" is as its name



# SPECIE TYPE
include_mouse='false'
fine_tune_human='false'
ro_only_human='false'
ro_only_mouse='true'       #'true'
ro_only_mouse_new='false'
ro_only_rhesus='false'

ro_only_mouse_12='false'
ro_only_cattle='false'
ro_only_pig='false'

ro_only_chicken='false'
ro_only_mole_rat='false'
ro_only_dog='false'

ro_only_mouse_h3k27ac='false'
ro_only_mouse_h3k27me3='false'
ro_only_rhesus_h3k27ac='false'
ro_only_rhesus_h3k27me3='false'
ro_only_chicken_h3k27ac='false'
ro_only_chicken_h3k27me3='false'



# WANDB INFO
wandb_project='test_enformer'



wandb_offline='false'
no_wandb='false'


# MODEL TYPE and model architecture parameters
task_type='basenji'    #basenji' #'basenji' # 'basenji', 'pretraining' 'rhesus_caudate_nucleus' 'rhesus_12'
model_architecture='enformer_pytorch' #'enformer_rewrite' #'enformer_rewrite' # Options: 'enformer_rewrite' 'pretrained_enformer''enformer_pytorch' 'bert'  #
dataset_type="tf" #"pickle", "tf"

# pretraining
pretrain_length=196 # 100 196
both_middle_100k='false'
mlm_dataset_size=500


# bert
br_embd_pdrop=0
br_resid_pdrop=0
br_attn_pdrop=0
br_pretrain_tag='no_pretrain' # this variable can be 'no_pretrain', '3500', '6000', '7000'
br_seq_len=196608
br_freeze_pretrained_layers='false' #'True'# haven't figured uot how to use boolean so string for now 
br_unfreeze_pretrained_layers=0 # if this number more than 0 then unfreeze the pretrained layers after # iteration
zero_last_layer='false' 


# enformer
efa_enformer_n_layer=11
efa_no_batch_norm='false'
efa_no_residual='false'
efa_change_attention_pool_to_max_pool='false'
efa_change_relative_positional_encod_to_normal='false'
efa_transformer_with_linear='false'
efa_with_final_pointwise='false'


# rewrite bert model 
# bert params not enformer param
ro_n_attention_layer=5
ro_n_head=8
ro_n_embd=6000 #1536 # 
ro_embd_pdrop=0
ro_resid_pdrop=0
ro_attn_pdrop=0
ro_seq_len=196608
ro_n_encod=5
ro_token_embd='false' #'true' 'false' 
ro_enformer_n_cnn_layer_coefficient=1

# shared model param
ro_attention_type='enformer_no_out' # 'enformer', 'enformer_no_out', 'bert', 'performer','enformer_performer_attention''enformer_no_out_less_linear1''enformer_no_out_less_linear2' 
ro_conv_type='enformer' # options: 'enformer_residual_resnet_kernel_pointwise', 'enformer_residual_resnet_kernel', 'enformer', 'enformer_max_pool', 'enformer_residual_for_pointwise_kernel', 'enformer_residual_for_kernel',  'enformer_residual_for_pointwise', 'bert_embd', 'bert_residual_pointwise', 'bert_max_pool', 'bert_atten_pool'
ro_no_cut='false'

# This one is middle 100k 
#ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/offline-run-20220819_153046-2ge9740z/files/model'
# This one is middle 896
#ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20220823_224104-33t2kvrn/files/model'
# This one is very enformer
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20220827_174303-117xmx36/files/model'
# This is from enformer basenji model on human and mouse 
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20220821_160009-3pym2dwj/files/model'
# This is from enformer basenji model on human 
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20220715_135529-2n55ck28/files/model'
# This is from enformer basenji model on human - no final pointwise
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20220715_140747-rnp2e0pe/files/model'
# This is from enformer basenji model on human new
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20220907_221648-2xxlvw2x/files/model'
# This is from enformer basenji model on human new no cut 
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20221023_194124-2uududie/files/model'
# This is from enformer basenji model on mouse 1642 tracks
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20230104_020439-35rik9v4/files/model'
# This is from enformer basenji model with 11 layers 
# ro_pretrained_path=

# This is mouse 100
#ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/numtracks_100_n_01_20_2024_05_11_40/model'

# This is mouse 200
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/numtracks_200_n_01_20_2024_06_07_01/model'

# This is mouse 500
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/numtracks_500_n_01_20_2024_04_59_06/model'

# This is mouse 1000
# ro_pretrained_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/numtracks_1000_n_01_20_2024_04_59_06/model'

# This is mouse 1500
#ro_pretrained_path='/projectnb/aclab/ellywang/genomicsML/checkpoints/numtracks_1500_n_01_20_2024_14_43_51/model'

ro_pretrained_path="/projectnb/aclab/ellywang/genomicsML/wandb/checkpoints/numtracks_800_n_04_13_2025_18_25_30/checkpoint*"

no_pretrain_last_layer='false' 
ro_crop_7='false'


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
ro_use_checkpointing='true'

ro_enformer_dim=1536
ro_enformer_depth=5
ro_enformer_heads=8
ro_enformer_target_length=896
ro_enformer_attn_dim_key=64
ro_enformer_dropout_rate=0.4 
ro_enformer_attn_dropout=0.05
ro_enformer_pos_dropout=0.01
ro_enformer_use_checkpointing='true'
ro_enformer_use_convnext='false'
ro_enformer_num_downsamples=7    # genetic sequence is downsampled 2 ** 7 == 128x in default Enformer - can be changed for higher resolution
ro_enformer_dim_divisible_by=128

ro_performer_dim=1536
ro_performer_depth=5
ro_performer_heads=8
ro_performer_feature_redraw_interval=1000
ro_performer_nb_features=256
ro_performer_ff_mult=2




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

if [ $task_type == 'pretraining' ]; then 
    if [ $mlm_dataset_size -eq 500 ]; then 
    
        numlines=500000 
    elif [ $mlm_dataset_size == 100 ]; then 
        numlines=100000
    fi

elif [ $task_type == "basenji" ]; then 
    numlines=29295

elif [ $task_type == "rhesus_caudate_nucleus" ]; then 
    numlines=13644
elif [ $task_type == "rhesus_12" ]; then 
    numlines=12000
fi 

if [ $ro_crop_7 == 'true' ]; then 
    ro_pretrain_middle_896='true'
fi

echo "numlines $numlines"
#logging_path="./runs_test/"
mkdir -p $logging_path


echo "python submit_basenji_combined.py \
--model_architecture $model_architecture \
--id_name $id_name \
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
--max_train_examples $max_train_examples \
--include_mouse $include_mouse \
--num_tracks $num_tracks \
--finetune_mouse $finetune_mouse \
--dataset_type $dataset_type \
--track_distribution $track_distribution \
--ro_only_mouse $ro_only_mouse \
--ro_only_mouse_new $ro_only_mouse_new \
--ro_only_rhesus $ro_only_rhesus \
--ro_only_mouse_12 $ro_only_mouse_12 \
--ro_only_cattle $ro_only_cattle \
--ro_only_pig $ro_only_pig \
--ro_only_chicken $ro_only_chicken \
--ro_only_mole_rat $ro_only_mole_rat \
--ro_only_human $ro_only_human \
--ro_only_dog $ro_only_dog \
--ro_only_mouse_h3k27ac $ro_only_mouse_h3k27ac \
--ro_only_mouse_h3k27me3 $ro_only_mouse_h3k27me3 \
--ro_only_rhesus_h3k27ac $ro_only_rhesus_h3k27ac \
--ro_only_rhesus_h3k27me3 $ro_only_rhesus_h3k27me3 \
--ro_only_chicken_h3k27ac $ro_only_chicken_h3k27ac \
--ro_only_chicken_h3k27me3 $ro_only_chicken_h3k27me3 \
--wandb_project $wandb_project \
--logdir $logging_path \
--pretrain_length $pretrain_length \
--no_wandb $no_wandb \
--wandb_resume $wandb_resume \
--no_pretrain_last_layer $no_pretrain_last_layer \
--freeze_pretrained_layers_test $freeze_pretrained_layers_test \
--mlm_dataset_size $mlm_dataset_size \
--fine_tune_human $fine_tune_human \
--metric_type $metric_type \
--br_n_attention_layer $br_n_attention_layer \
--br_n_head $br_n_head \
--br_n_embd $br_n_embd \
--br_pretrain_tag $br_pretrain_tag \
--br_embd_pdrop $br_embd_pdrop \
--br_resid_pdrop $br_resid_pdrop \
--br_attn_pdrop $br_attn_pdrop \
--br_freeze_pretrained_layers $br_freeze_pretrained_layers \
--br_unfreeze_pretrained_layers $br_unfreeze_pretrained_layers \
--zero_last_layer $zero_last_layer \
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
--ro_crop_7 $ro_crop_7 \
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
--efa_transformer_with_linear $efa_transformer_with_linear \
--efa_with_final_pointwise $efa_with_final_pointwise \
--contribution_score $contribution_score \
--corr_tissue $corr_tissue \
"

python submit_basenji_combined.py \
--model_architecture $model_architecture \
--id_name $id_name \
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
--max_train_examples $max_train_examples \
--include_mouse $include_mouse \
--num_tracks $num_tracks \
--finetune_mouse $finetune_mouse \
--dataset_type $dataset_type \
--track_distribution $track_distribution \
--ro_only_mouse $ro_only_mouse \
--ro_only_mouse_new $ro_only_mouse_new \
--ro_only_rhesus $ro_only_rhesus \
--ro_only_mouse_12 $ro_only_mouse_12 \
--ro_only_cattle $ro_only_cattle \
--ro_only_pig $ro_only_pig \
--ro_only_chicken $ro_only_chicken \
--ro_only_mole_rat $ro_only_mole_rat \
--ro_only_human $ro_only_human \
--ro_only_dog $ro_only_dog \
--ro_only_mouse_h3k27ac $ro_only_mouse_h3k27ac \
--ro_only_mouse_h3k27me3 $ro_only_mouse_h3k27me3 \
--ro_only_rhesus_h3k27ac $ro_only_rhesus_h3k27ac \
--ro_only_rhesus_h3k27me3 $ro_only_rhesus_h3k27me3 \
--ro_only_chicken_h3k27ac $ro_only_chicken_h3k27ac \
--ro_only_chicken_h3k27me3 $ro_only_chicken_h3k27me3 \
--wandb_project $wandb_project \
--logdir $logging_path \
--pretrain_length $pretrain_length \
--no_wandb $no_wandb \
--wandb_resume $wandb_resume \
--no_pretrain_last_layer $no_pretrain_last_layer \
--freeze_pretrained_layers_test $freeze_pretrained_layers_test \
--mlm_dataset_size $mlm_dataset_size \
--fine_tune_human $fine_tune_human \
--metric_type $metric_type \
--br_n_attention_layer $br_n_attention_layer \
--br_n_head $br_n_head \
--br_n_embd $br_n_embd \
--br_pretrain_tag $br_pretrain_tag \
--br_embd_pdrop $br_embd_pdrop \
--br_resid_pdrop $br_resid_pdrop \
--br_attn_pdrop $br_attn_pdrop \
--br_freeze_pretrained_layers $br_freeze_pretrained_layers \
--br_unfreeze_pretrained_layers $br_unfreeze_pretrained_layers \
--zero_last_layer $zero_last_layer \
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
--ro_crop_7 $ro_crop_7 \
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
--efa_transformer_with_linear $efa_transformer_with_linear \
--efa_with_final_pointwise $efa_with_final_pointwise \
--contribution_score $contribution_score \
--corr_tissue $corr_tissue \

# --script_name $script_name \
# --loaddir $loading_path \