#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 4

# Request 4 GPU
#$ -l gpus=3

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


cd /projectnb/aclab/cutkosky/genomicsML/genomicsML
echo "loading modules"
module load python3/3.8.10
module load pytorch
module load tensorflow

echo "activating environment"
[ ! -d "env" ] && virtualenv --system-site-packages env
source env/bin/activate
pip install -r requirements.txt

# unfortunately, had to make some changes so can't use this to ensure correct git commit
# echo "checking git commit"
# # make sure we have the right version of the code checked out!
# expected="2dc5a69ed4625a369401bc369ae3c0845f66b4c1"
# actual=$(git rev-parse HEAD)

# if [ "$actual" != "$expected" ]; then
#     echo "Git hash mismatch! Expected $expected, got $actual" >&2
#     exit 1
# fi

echo "making log dir"
mkdir -p 50_epochs_retrain_commit_2dc5a69/ # make new logdir

echo "starting training!"
# manually duplicate command
python submit_basenji_combined.py --model_architecture enformer_rewrite --learning_rate 1e-4 --lr_decay true --batch_size 3 --numlines 29295 --validation_numlines 2213 --br_seq_len 196608 --epochs 50 --organism_tag human --timestamp Replicated_10-23-2022_19-40-50 --loss_type manual_poisson --wandb_offline false --weight_decay 0 --lr_type cosine --notes 50_epoch_retry_from_commit_2dc5a69 --to_train true --task_type basenji --optim_type adamw --grad_norm_clip 0.2 --max_train_examples 0 --include_mouse false --ro_only_mouse false --ro_only_mouse_new false --ro_only_rhesus false --ro_only_mouse_12 false --ro_only_cattle false --ro_only_pig false --ro_only_chicken false --ro_only_mole_rat false --ro_only_human true --ro_only_dog false --ro_only_mouse_h3k27ac false --ro_only_mouse_h3k27me3 false --ro_only_rhesus_h3k27ac false --ro_only_rhesus_h3k27me3 false --ro_only_chicken_h3k27ac false --ro_only_chicken_h3k27me3 false --wandb_project 50_epoch_retry_from_commit_2dc5a69 --logdir ./50_epochs_retrain_commit_2dc5a69/ --pretrain_length 196 --no_wandb false --no_pretrain_last_layer false --freeze_pretrained_layers_test false --mlm_dataset_size 500 --fine_tune_human false --br_n_attention_layer 5 --br_n_head 10 --br_n_embd 3500 --br_pretrain_tag no_pretrain --br_embd_pdrop 0 --br_resid_pdrop 0 --br_attn_pdrop 0 --br_freeze_pretrained_layers true --br_unfreeze_pretrained_layers 0 --zero_last_layer false --ro_n_attention_layer 1 --ro_n_head 8 --ro_n_embd 6000 --ro_embd_pdrop 0 --ro_resid_pdrop 0 --ro_attn_pdrop 0 --ro_seq_len 196608 --ro_token_embd false --ro_posi_embd false --ro_n_encod 5 --ro_mid_norm false --ro_final_pointwise false --ro_attention_type enformer_no_out --ro_conv_type enformer --ro_softplus true --ro_use_checkpointing false --ro_crop_7 false --both_middle_100k false --ro_enformer_dim 1536 --ro_enformer_depth 5 --ro_enformer_heads 8 --ro_enformer_target_length 896 --ro_enformer_attn_dim_key 64 --ro_enformer_dropout_rate 0.4 --ro_enformer_attn_dropout 0.05 --ro_enformer_pos_dropout 0.01 --ro_enformer_use_checkpointing true --ro_enformer_use_convnext false --ro_enformer_num_downsamples 7 --ro_enformer_dim_divisible_by 128 --ro_enformer_n_cnn_layer_coefficient 1 --ro_performer_dim 1536 --ro_performer_depth 5 --ro_performer_heads 8 --ro_performer_feature_redraw_interval 1000 --ro_performer_nb_features 256 --ro_performer_ff_mult 2 --ro_no_cut false --ro_pretrained_pretraining false --ro_pretrained_path /projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20220907_221648-2xxlvw2x/files/model --ro_pretrain_middle_896 false --ro_pretrain_middle_1536 false --efa_enformer_n_layer 5 --efa_no_batch_norm false --efa_no_residual false --efa_change_attention_pool_to_max_pool false --efa_change_relative_positional_encod_to_normal false

