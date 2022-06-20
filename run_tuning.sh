#!/bin/bash

# specify which architectures to tune
do_bert=false
do_statespace=true

# insert values below to do grid search
learning_rate=(1e-4 1e-3)
epochs=(10)
organism_tag=("human")
pretrain_tag=("no_pretrain")
model_type_tag=("classic") # IDK what this does...
numlines=(100) # I think this is can be deprecated
validation_numlines=(100) # I this can also be deprecated
lr_decay=(1)
batch_size=(4)
notes=("tuning_small_batch")
loss_type=('manual_poisson')
wandb_project=("bash_tuning")


# bert model config
n_attention_layer=(1)
n_head=(20)
n_embd=(6000)
embd_pdrop=(0.0)
resid_pdrop=(0.0)
attn_pdrop=(0.0)
seq_len=(100000)

# statespace model config
ss_n_encode=(6)
ss_n_layer=(4 8)
ss_k_size=(5)
ss_stride=(3)
ss_n_embed=(1024 2048)
ss_n_state=(1)
ss_n_model=(256 512)
ss_pos_embed_length=(0)
ss_real_init=(0.001)
ss_activation=(gelu)
ss_n_conv=(2)
ss_head_init=(kaimeng)


echo "launching jobs..."
for learning_rate_trial in ${learning_rate[@]}; do
for epochs_trial in ${epochs[@]}; do
for organism_tag_trial in ${organism_tag[@]}; do
for notes_trial in ${notes[@]}; do
for loss_type_trial in ${loss_type[@]}; do
for numlines_trial in ${numlines}; do
for validation_numlines_trial in ${validation_numlines[@]}; do
for lr_decay_trial in ${lr_decay[@]}; do
for batch_size_trial in ${batch_size[@]}; do
for wandb_project_trial in ${wandb_project[@]}; do

common_args=" \
--learning_rate ${learning_rate_trial} \
--epochs ${epochs_trial} \
--organism_tag ${organism_tag_trial} \
--notes ${notes_trial} \
--loss_type ${loss_type_trial} \
--numlines ${numlines_trial} \
--validation_numlines ${validation_numlines_trial} \
--lr_decay ${lr_decay_trial} \
--batch_size ${batch_size_trial} \
--wandb_project ${wandb_project_trial} \
"

## bert loop
if [ "${do_bert}" = true ]; then
for n_attention_layer_trial in ${n_attention_layer[@]}; do
for n_head_trial in ${n_head[@]}; do
for n_embd_trial in ${n_embd[@]}; do
for embd_pdrop_trial in ${embd_pdrop[@]}; do
for resid_pdrop_trial in ${resid_pdrop[@]}; do
for attn_pdrop_trial in ${attn_pdrop[@]}; do
for seq_len_trial in ${seq_len[@]}; do

bert_args=" \
--model_architecture bert \
--n_attention_layer ${n_attenion_layer_trial} \
--n_head ${n_head_trial} \
--n_embd ${n_embd_trial} \
--embd_pdrop ${embd_pdrop_trial} \
--resid_pdrop ${resid_pdrop_trial} \
--attn_pdrop ${attn_pdrop_trial} \
--seq_len ${seq_len_trial}
"


command="bash generic_submit.sh load_and_train.sh ${common_args} ${bert_args}"

echo "starting launcher with command: ${command}"
$command

# done for bert
done
done
done
done
done
done
done
fi

## statespace loop
if [ "${do_statespace}" = true ]; then
for ss_n_encode_trial in ${ss_n_encode[@]}; do
for ss_n_layer_trial in ${ss_n_layer[@]}; do
for ss_k_size_trial in ${ss_k_size[@]}; do
for ss_stride_trial in ${ss_stride[@]}; do
for ss_n_embed_trial in ${ss_n_embed[@]}; do
for ss_n_state_trial in ${ss_n_state[@]}; do
for ss_n_model_trial in ${ss_n_model[@]}; do
for ss_pos_embed_length_trial in ${ss_pos_embed_length[@]}; do
for ss_real_init_trial in ${ss_real_init[@]}; do
for ss_activation_trial in ${ss_activation[@]}; do
for ss_n_conv_trial in ${ss_n_conv[@]}; do
for ss_head_init_trial in ${ss_head_init[@]}; do


statespace_args=" \
--model_architecture statespace \
--ss_n_encode ${ss_n_encode_trial} \
--ss_n_layer ${ss_n_layer_trial} \
--ss_k_size ${ss_k_size_trial} \
--ss_stride ${ss_stride} \
--ss_n_embed ${ss_n_embed} \
--ss_n_state ${ss_n_state} \
--ss_n_model ${ss_n_model} \
--ss_pos_embed_length ${ss_pos_embed_length} \
--ss_real_init ${ss_real_init} \
--ss_activation ${ss_activation} \
--ss_n_conv ${ss_n_conv} \
--ss_head_init ${ss_head_init}
"


command="bash generic_submit.sh load_and_train.sh ${common_args} ${statespace_args}"
echo "starting launcher with command: ${command}"
$command
# done for state space
done
done
done
done
done
done
done
done
done
done
done
done


fi


# done for architecture agnostic options
done
done
done
done
done
done
done
done
done
done


echo "done launching jobs!"

