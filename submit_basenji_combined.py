import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import os


import model.model_basenji as bert_model
import model.ss_model as ss_model
import model.training_loop_reg as trainer_regression_pytorch
import model.training_loop_reg_tfeval_resume as trainer_regression_tf
import model.training_loop_vance as trainer_regression_vance
import model.training_loop_reg_tracks_2 as trainer_regression_tracks
import model.training_loop_reg_track_distribution as trainer_regression_track_distribution
import model.training_loop_reg_human_mouse as trainer_regression_human_mouse
import model.training_loop_reg_rhesus_nucleus as trainer_regression_rhesus_nucleus
import model.training_loop_reg_corr as trainer_regression_corr
import model.adafactor as adafactor
import model.adamw_norm as adamw_norm
import torch.optim as optim

import model.training_loop as trainer_classification
import loader.pickledataset as pickle_dataset
import loader.beddataset_rhesus as bed_dataset
import wandb

import model.contribution_score as Contribution_Score

from loader.expanded_basenji import BasenjiDataset
from loader.basenji_dataset_tf import BasenjiDataset as BasenjiDataset_tf
from enformer_pytorch_2.enformer_pytorch.modeling_enformer import Enformer
from enformer_pytorch.modeling_enformer_adjust import Enformer_adjust
import model.model_basenji_rewrite as our_model_rewrite
import model.model_basenji_rewrite_enformer as Enformer_rewrite_enformer
################################################################
import argparse

parser = argparse.ArgumentParser(description='Pretrain a BERT model on genomic data.')

parser.add_argument('--learning_rate', '-lr', type=float, default= 3e-4)
parser.add_argument('--batch_size', '-b', type=int, default=16)
parser.add_argument('--epochs', '-e', type=int, default=992)
parser.add_argument('--pretrain_length',  type=int, default=100)
parser.add_argument('--numlines', type=int, default=992, help='number of lines of training data to process')
parser.add_argument('--validation_numlines', type=int, default=992, help='number of lines of validation data to process')
parser.add_argument('--lr_decay', default='true',type=str, choices=['true', 'false'])
parser.add_argument('--lr_type', default='true',type=str, choices=['enformer', 'cosine'])
parser.add_argument('--logdir', default='./runs/', help='Tensorboard logdir')
parser.add_argument('--script_name', default=None, help='name and time stamp of the submit script')
parser.add_argument('--wandb_project', default=None, help='set wandb project default loads from wand login setting in environment variable')
parser.add_argument('--id_name', default=None, help='previous id name used for resuming the runs')
parser.add_argument('--timestamp', default=None, help='time stamp of the submit script')
parser.add_argument('--organism_tag',type=str, default='human',choices=['human', 'mouse'])
parser.add_argument('--target_len', type=int, default=896, help='sequence length of targets')
parser.add_argument('--max_train_examples', type=int, default=0, help='maximum number of examples to run in one epoch. 0=use entire training set')
parser.add_argument('--validate', type=str, default='true', choices=['true', 'false'])
parser.add_argument('--to_train', type=str, default='true', choices=['true', 'false'])
parser.add_argument('--wandb_offline', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--wandb_resume', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--no_wandb', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--fine_tune_human', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--dataset_type', type=str,default='pickle')
parser.add_argument('--finetune_mouse', type=str, default='false', choices=['true', 'false'])


parser.add_argument('--include_mouse', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_human', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_mouse', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_mouse_new', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_rhesus', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_mouse_12', type=str, default='false', choices=['true', 'false'])

parser.add_argument('--ro_only_mouse_h3k27ac', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_mouse_h3k27me3', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_rhesus_h3k27ac', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_rhesus_h3k27me3', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_chicken_h3k27ac', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_chicken_h3k27me3', type=str, default='false', choices=['true', 'false'])



parser.add_argument('--ro_only_cattle', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_pig', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_dog', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_chicken', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_only_mole_rat', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--notes', default=None,type=str, help='any special thing that this trial has')
parser.add_argument('--loss_type', default=None,type=str, help='type of loss function',choices=['manual_poisson', 'torch_poisson', 'MSE','cross_entropy'])
parser.add_argument('--task_type', default='basenji',type=str, choices=['basenji', 'pretraining','rhesus_caudate_nucleus','rhesus_12'])
parser.add_argument('--metric_type', default='tf',type=str, choices=['enformer_pytorch', 'tf','vance'])
parser.add_argument('--optim_type', default='adamw',type=str, choices=['adamw', 'adafactor','adamw_norm'])
parser.add_argument('--weight_decay', type=float, default=0.01)
parser.add_argument('--grad_norm_clip', type=float, default=0.2)
parser.add_argument('--num_tracks', type=int, default=1642)
parser.add_argument('--track_distribution', type=int, default=0)
parser.add_argument('--corr_tissue', type=str, default='none')


parser.add_argument('--freeze_pretrained_layers_test', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--both_middle_100k', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--no_pretrain_last_layer', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--mlm_dataset_size', type=int, default=100)

parser.add_argument('--model_architecture', type=str, default='bert', help='which kind of model to run (i.e. bert vs statespace vs enformer_pytorch)')

# Bert model 
parser.add_argument('--br_n_attention_layer', type=int, default=12)
parser.add_argument('--br_n_head', type=int, default=12)
parser.add_argument('--br_n_embd', type=int, default=768)
parser.add_argument('--br_embd_pdrop', type=float, default=0.0)
parser.add_argument('--br_resid_pdrop', type=float, default=0.0)
parser.add_argument('--br_attn_pdrop', type=float, default=0.0)
parser.add_argument('--br_loaddir', default=None, help='Pretrained model loaddir')
parser.add_argument('--br_pretrain_tag',type=str, default='no_pretrain',choices=['no_pretrain', '6000', '7000', '3500'])
parser.add_argument('--br_seq_len', type=int, default=100000, help='number of base pairs in one training sequences.')
parser.add_argument('--br_freeze_pretrained_layers', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--zero_last_layer', default='true',type=str, choices=['true', 'false'])
parser.add_argument('--br_unfreeze_pretrained_layers', type=int, default=0)


# rewrite our model 
parser.add_argument('--ro_n_attention_layer', type=int, default=12)
parser.add_argument('--ro_n_head', type=int, default=12)
parser.add_argument('--ro_n_embd', type=int, default=768)
parser.add_argument('--ro_n_encod', type=int, default=5)
parser.add_argument('--ro_embd_pdrop', type=float, default=0.0)
parser.add_argument('--ro_resid_pdrop', type=float, default=0.0)
parser.add_argument('--ro_attn_pdrop', type=float, default=0.0)
parser.add_argument('--ro_seq_len', type=int, default=196608, help='number of base pairs in one training sequences.')
parser.add_argument('--ro_token_embd', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_posi_embd', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_mid_norm', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_final_pointwise', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_attention_type', type=str, default='bert')
parser.add_argument('--ro_conv_type', type=str, default='enformer')
parser.add_argument('--ro_softplus', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_use_checkpointing', type=str, default='fals', choices=['true', 'false'])
parser.add_argument('--ro_one_hot_encode', default='true',type=str, choices=['true', 'false'])
parser.add_argument('--ro_no_cut', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--ro_pretrained_pretraining', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--ro_pretrained_path', type=str)
parser.add_argument('--ro_pretrain_middle_896', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--ro_pretrain_middle_1536', default='false',type=str, choices=['true', 'false'])
parser.add_argument('--ro_crop_7', default='false',type=str, choices=['true', 'false'])

parser.add_argument('--ro_enformer_dim', type=int, default=1280)
parser.add_argument('--ro_enformer_depth', type=int, default=5)
parser.add_argument('--ro_enformer_heads', type=int, default=8)
parser.add_argument('--ro_enformer_target_length', type=int, default=896)
parser.add_argument('--ro_enformer_attn_dim_key', type=int, default=64)
parser.add_argument('--ro_enformer_dropout_rate', type=float, default=0.4)
parser.add_argument('--ro_enformer_attn_dropout', type=float, default=0.05)
parser.add_argument('--ro_enformer_pos_dropout', type=float, default=0.01)
parser.add_argument('--ro_enformer_use_checkpointing', type=str, default='true', choices=['true', 'false'])
parser.add_argument('--ro_enformer_use_convnext', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--ro_enformer_num_downsamples', type=int, default=7)
parser.add_argument('--ro_enformer_dim_divisible_by', type=int, default=128)
parser.add_argument('--ro_enformer_n_cnn_layer_coefficient', type=int, default=1)
parser.add_argument('--ro_performer_ff_mult', type=int, default=1)

parser.add_argument('--ro_performer_dim', type=int, default=1536)
parser.add_argument('--ro_performer_depth', type=int, default=5)
parser.add_argument('--ro_performer_heads', type=int, default=8)
parser.add_argument('--ro_performer_feature_redraw_interval', type=int, default=1000)
parser.add_argument('--ro_performer_nb_features', type=int, default=256)


# State space model parameters
parser.add_argument('--ss_n_encode', type=int, default=6, help='number of items in the encoding vocab')
parser.add_argument('--ss_n_layer', type=int, default=12, help='number of layers for statespace model')
parser.add_argument('--ss_k_size', type=int, default=5, help='kernel size for initial convolution in statespace model')
parser.add_argument('--ss_stride', type=int, default=3, help='kernel stride for initial convolution in statespace model')
parser.add_argument('--ss_n_embed', type=int, default=512, help='embedding dimension for statespace model')
parser.add_argument('--ss_n_state', type=int, default=1, help='number of states for statespace model (basically a matrix factorization dimension... consider deprecating)')
parser.add_argument('--ss_n_model', type=int, default=128, help='number of dimensions for statespace model')
parser.add_argument('--ss_pos_embed_length', type=int, default=65536, help='length of period position embeddings.')
parser.add_argument('--ss_real_init', type=float, default=0.01, help='initial value of model decay factor')
parser.add_argument('--ss_activation', type=str, default='gelu', help='activation function')
parser.add_argument('--ss_n_conv', type=int, default=1, help='number of initial conv layers (high reduces sequence length)')
parser.add_argument('--ss_head_init', type=str, default='kaimeng', help='how to initialize head linear layer', choices=['kaimeng', 'zero'])

# SGE model
parser.add_argument('--sge_stderr', type=str, default='none')
parser.add_argument('--sge_stdout', type=str, default='none')
parser.add_argument('--sge_task_id', type=str, default='none')
parser.add_argument('--sge_job_id', type=str, default='none')

# Enformer model and enformer with adjustments
parser.add_argument('--efa_enformer_n_layer', type=int, default=6, help='number of attention layers in enformer')
# Enformer adjustments
parser.add_argument('--efa_no_batch_norm', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--efa_no_residual', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--efa_change_attention_pool_to_max_pool', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--efa_change_relative_positional_encod_to_normal', type=str, default='false', choices=['true', 'false'])
parser.add_argument('--efa_transformer_with_linear', type=str, default='true', choices=['true', 'false'])
parser.add_argument('--efa_with_final_pointwise', type=str, default='true', choices=['true', 'false'])



# Contribution score 
parser.add_argument('--contribution_score', type=str, default='none',choices=['none', 'input_gradient_multiple_positions','input_gradient_single_position','attention_avg'])

args = parser.parse_args()

args.validate = args.validate == 'true'
args.efa_no_batch_norm = args.efa_no_batch_norm == 'true'
args.efa_no_residual = args.efa_no_residual == 'true'
args.efa_change_attention_pool_to_max_pool = args.efa_change_attention_pool_to_max_pool == 'true'
args.efa_change_relative_positional_encod_to_normal = args.efa_change_relative_positional_encod_to_normal == 'true'
args.efa_transformer_with_linear= args.efa_transformer_with_linear == 'true'
args.efa_with_final_pointwise= args.efa_with_final_pointwise == 'true'

args.br_freeze_pretrained_layers= args.br_freeze_pretrained_layers == 'true'
args.freeze_pretrained_layers_test= args.freeze_pretrained_layers_test == 'true'
args.lr_decay = args.lr_decay == 'true'
args.to_train = args.to_train == 'true'
args.include_mouse = args.include_mouse == 'true'
args.both_middle_100k = args.both_middle_100k == 'true'
args.wandb_offline = args.wandb_offline == 'true'
args.no_wandb = args.no_wandb == 'true'
args.wandb_resume = args.wandb_resume == 'true'
args.fine_tune_human = args.fine_tune_human == 'true'
args.finetune_mouse = args.finetune_mouse == 'true'

args.ro_only_human = args.ro_only_human == 'true'
args.ro_only_mouse = args.ro_only_mouse == 'true'
args.ro_only_mouse_new = args.ro_only_mouse_new == 'true'
args.ro_only_rhesus = args.ro_only_rhesus == 'true'
args.ro_only_mouse_12 = args.ro_only_mouse_12 == 'true'

args.ro_only_mouse_h3k27ac= args.ro_only_mouse_h3k27ac=='true'
args.ro_only_mouse_h3k27me3 = args.ro_only_mouse_h3k27me3 == 'true'
args.ro_only_rhesus_h3k27ac = args.ro_only_rhesus_h3k27ac == 'true'
args.ro_only_rhesus_h3k27me3 = args.ro_only_rhesus_h3k27me3 == 'true'
args.ro_only_chicken_h3k27ac = args.ro_only_chicken_h3k27ac == 'true'
args.ro_only_chicken_h3k27me3 = args.ro_only_chicken_h3k27me3 == 'true'

args.ro_only_mole_rat = args.ro_only_mole_rat == 'true'
args.ro_only_chicken = args.ro_only_chicken == 'true'
args.ro_only_pig = args.ro_only_pig == 'true'
args.ro_only_dog = args.ro_only_dog == 'true'
args.ro_only_cattle = args.ro_only_cattle == 'true'
args.ro_token_embd = args.ro_token_embd == 'true'
args.ro_posi_embd = args.ro_posi_embd == 'true'
args.ro_mid_norm = args.ro_mid_norm == 'true'
args.ro_final_pointwise = args.ro_final_pointwise == 'true'
# args.ro_enformer_attention = args.ro_enformer_attention == 'true'
args.ro_softplus = args.ro_softplus == 'true'
args.ro_enformer_use_checkpointing = args.ro_enformer_use_checkpointing == 'true'
args.ro_use_checkpointing = args.ro_use_checkpointing == 'true'
args.ro_one_hot_encode = args.ro_one_hot_encode == 'true'
args.ro_no_cut = args.ro_no_cut == 'true'
args.ro_pretrained_pretraining = args.ro_pretrained_pretraining == 'true'
args.ro_pretrain_middle_896 = args.ro_pretrain_middle_896 == 'true'
args.ro_pretrain_middle_1536 = args.ro_pretrain_middle_1536 == 'true'
args.no_pretrain_last_layer = args.no_pretrain_last_layer == 'true'
args.ro_crop_7 = args.ro_crop_7 == 'true'
args.zero_last_layer = args.zero_last_layer == 'true'
################################################################


# print("Pretraining Bert with the following arguments:")
# for arg in vars(args):
#     print(arg, getattr(args, arg))


# GPU setting: Define the device
device = 'cpu'# if no GPU then it is cpu
if torch.cuda.is_available():
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    device = torch.cuda.current_device() # if there is GPU then use GPU
    print("device",device)


device = 'cuda' if torch.cuda.is_available() else 'cpu'
# Settings

lr = args.learning_rate
lr_decay= args.lr_decay
batch_size=args.batch_size
lr_type=args.lr_type


epochs=args.epochs
numlines=(args.numlines-(args.numlines%args.batch_size))
validation_numlines=args.validation_numlines
logdir=args.logdir
timestamp=args.timestamp
script_name=args.script_name
organism_tag=args.organism_tag
loss_type=args.loss_type


br_n_attention_layer = args.br_n_attention_layer
br_n_head=args.br_n_head
br_n_embd=args.br_n_embd
br_loaddir=args.br_loaddir
br_pretrain_tag=args.br_pretrain_tag
br_embd_pdrop=args.br_embd_pdrop
br_resid_pdrop=args.br_resid_pdrop
br_attn_pdrop=args.br_attn_pdrop
br_seq_len=args.br_seq_len
br_unfreeze_pretrained_layers=args.br_unfreeze_pretrained_layers
br_freeze_pretrained_layers=args.br_freeze_pretrained_layers


efa_enformer_n_layer=args.efa_enformer_n_layer
efa_no_batch_norm = args.efa_no_batch_norm
efa_no_residual = args.efa_no_residual
efa_change_attention_pool_to_max_pool = args.efa_change_attention_pool_to_max_pool
efa_change_relative_positional_encod_to_normal = args.efa_change_relative_positional_encod_to_normal


if args.task_type=='basenji':
    if args.dataset_type=="pickle":
        train_dataset = BasenjiDataset('human', 'train')  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('human', 'valid')
        mouse_train_dataset = BasenjiDataset('mouse', 'train')  # -> returns a IterableDataset object
        mouse_validation_dataset = BasenjiDataset('mouse', 'valid')
    else:
        
        train_dataset = BasenjiDataset_tf(split='train', organism='human')  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset_tf(split='valid', organism='human')
        mouse_train_dataset = BasenjiDataset_tf(split='train', organism='mouse')  # -> returns a IterableDataset object
        mouse_validation_dataset = BasenjiDataset_tf(split='valid', organism='mouse') 
    
    if args.ro_only_mouse:
        train_dataset = BasenjiDataset('mouse', 'train')  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('mouse', 'valid')
        args.max_train_examples = 4164
        
    if args.ro_only_mouse_new:
        train_dataset = BasenjiDataset('mouse_new', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('mouse_new', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
    if args.ro_only_rhesus:
        train_dataset = BasenjiDataset('rhesus_nooverlap', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('rhesus_nooverlap', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")

    if args.ro_only_rhesus_h3k27ac or args.ro_only_rhesus_h3k27me3:
        train_dataset = BasenjiDataset('rhesus_nooverlap_reassigned', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('rhesus_nooverlap_reassigned', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")
        args.max_train_examples = 4164
    if args.ro_only_chicken_h3k27ac or args.ro_only_chicken_h3k27me3:
        # train_dataset = BasenjiDataset('chicken_2', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        # validation_dataset = BasenjiDataset('chicken_2', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
        print("chicken no overlap")
        # train_dataset = BasenjiDataset('species_chicken_debug_again', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        # validation_dataset = BasenjiDataset('species_chicken_debug_again', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
        train_dataset = BasenjiDataset('species_chicken_debug_again_reassigned', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('species_chicken_debug_again_reassigned', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")  # -> returns a IterableDataset object
        
        args.max_train_examples = 4164
    if args.ro_only_mouse_h3k27ac or args.ro_only_mouse_h3k27me3:
        train_dataset = BasenjiDataset('mouse', 'train')  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('mouse', 'valid')
        args.max_train_examples = 4164
    if args.ro_only_mouse_12:
        train_dataset = BasenjiDataset('mouse', 'train')  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('mouse', 'valid')
        args.max_train_examples = 8936
    if args.ro_only_cattle:
        # train_dataset = BasenjiDataset('cattle_new', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        # validation_dataset = BasenjiDataset('cattle_new', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
        # train_dataset = BasenjiDataset('cattle_nooverlap', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        # validation_dataset = BasenjiDataset('cattle_nooverlap', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
        
        train_dataset = BasenjiDataset('cattle_nooverlap_reassigned', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('cattle_nooverlap_reassigned', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")
        
        args.max_train_examples = 8936
    if args.ro_only_chicken:
        train_dataset = BasenjiDataset('species_chicken_debug_again', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('species_chicken_debug_again', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
    
    if args.ro_only_pig:
        train_dataset = BasenjiDataset('pig_nooverlap_reassigned', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('pig_nooverlap_reassigned', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")
        # train_dataset = BasenjiDataset('pig_nooverlap', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        # validation_dataset = BasenjiDataset('pig_nooverlap', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
        
        # if args.max_train_examples> 8936:
        args.max_train_examples = 8936
    if args.ro_only_mole_rat:
        train_dataset = BasenjiDataset('mole_rat', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('mole_rat', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
    if args.ro_only_dog:
        train_dataset = BasenjiDataset('dog', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('dog', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
    if args.ro_only_mouse_12:
        # train_dataset = BasenjiDataset('mouse_12', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
        # validation_dataset = BasenjiDataset('mouse_12', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")
        train_dataset = BasenjiDataset('mouse_12_nooverlap_reassigned', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")  # -> returns a IterableDataset object
        validation_dataset = BasenjiDataset('mouse_12_nooverlap_reassigned', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")
        
        args.max_train_examples = 8936



elif args.task_type=='pretraining':
    if args.pretrain_length==196 or args.both_middle_100k:

        if args.mlm_dataset_size==100:
            pickle_path= '100k_line_196k_len_June_26.pickle'
        elif args.mlm_dataset_size==500:
            epochs= epochs//5
            args.epochs= args.epochs//5
            print("500k data and epoch =", epochs)
            pickle_path= '100k_line_196k_Aug_14.pickle'
        # pickle_path= '100k_line_100k_len_Mar_25.pickle'

        
        train_dataset = pickle_dataset.SeqDataset(pickle_path,numlines=numlines,skip_numlines=validation_numlines, )
        validation_dataset = pickle_dataset.SeqDataset(pickle_path,numlines=validation_numlines,skip_numlines=0, )
    elif args.pretrain_length==100:
        pickle_path= '100k_line_100k_len_Mar_25.pickle'
        
        train_dataset = pickle_dataset.SeqDataset(pickle_path,numlines=numlines,skip_numlines=validation_numlines,)
        validation_dataset = pickle_dataset.SeqDataset(pickle_path,numlines=validation_numlines,skip_numlines=0,)
elif args.task_type == 'rhesus_caudate_nucleus':
    
    #bed_path= '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/list_w_target_sequence.bed'
    #bed_path= '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/shuffled_list_w_target_sequence.bed'
    bed_path= '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey/shuffled_list_w_target_sequence_minus.bed'

    
    numlines = 13644
    train_dataset = bed_dataset.SeqDataset(bed_path,numlines=numlines, task_type=args.task_type)
    # validation_dataset = bed_dataset.SeqDataset(pickle_path,numlines=validation_numlines,skip_numlines=0, )
elif args.task_type == 'rhesus_12':
    
    '''
    train_bed_path= '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey_norm_bin/rhesus_all_experiments_norm_bin_sequence_train_shuffle.txt'
    validation_bed_path= '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/monkey_norm_bin/rhesus_all_experiments_norm_bin_sequence_validation_shuffle.txt'
    
    numlines = 12000  #13644
    validation_numlines= 1644
    train_dataset = bed_dataset.SeqDataset(train_bed_path,numlines=numlines, task_type=args.task_type)
    # validation_dataset = bed_dataset.SeqDataset(pickle_path,numlines=validation_numlines,skip_numlines=0, )
    '''
    train_dataset = BasenjiDataset('rhesus', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")  # -> returns a IterableDataset object
    validation_dataset = BasenjiDataset('rhesus', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/")



if organism_tag=='mouse':
    exp_num = 1643
    
if organism_tag=='human':
    exp_num = 5313


print("args.model_architecture", args.model_architecture)
if args.model_architecture == 'bert':
    
    BERT = bert_model.BERT
    BERTConfig = bert_model.BERTConfig
    n_input_val = 1
    n_output_val = 1
    
    if not args.br_pretrain_tag=="no_pretrain":
        if args.br_pretrain_tag == '6000':
            
            br_n_attention_layer=1
            br_n_head=20
            br_n_embd=6000
            br_loaddir= "./runs/embd_lr3e-4/lrdecay1/bs16/n_att_layer1/head20/n_embd6000/seq_len100000/em_dr0/res_dr0/att_dr/epoch20/nlines100000/04-15-2022_02-37-06/model"
            mconf = BERTConfig(n_input_val,n_output_val,seq_len=br_seq_len,n_attention_layer=br_n_attention_layer,n_head=br_n_head,n_embd=br_n_embd, attn_pdrop=br_attn_pdrop,resid_pdrop=br_resid_pdrop, embd_pdrop=br_embd_pdrop,exp_num=exp_num, freeze_pretrained_layer=args.freeze_pretrained_layers )
            model = BERT(mconf)

        elif args.br_pretrain_tag == '7000':
            
            br_n_attention_layer=1
            br_n_head=10
            br_n_embd=7000
            br_loaddir = "./runs/embd_lr3e-4/lrdecay1/bs16/n_att_layer1/head10/n_embd7000/seq_len100000/em_dr0/res_dr0/att_dr/epoch20/nlines100000/04-15-2022_02-39-58/model"
            mconf = BERTConfig(n_input_val,n_output_val,seq_len=br_seq_len,n_attention_layer=br_n_attention_layer,n_head=br_n_head,n_embd=br_n_embd, attn_pdrop=br_attn_pdrop,resid_pdrop=br_resid_pdrop, embd_pdrop=br_embd_pdrop,exp_num=exp_num, freeze_pretrained_layer=args.freeze_pretrained_layers)
            model = BERT(mconf)
            
        elif args.br_pretrain_tag == '3500':
            br_n_attention_layer=5
            br_n_head=4
            br_n_embd=3500
            br_loaddir = "./runs_performer/classic_transformer_4embd_lr3e-4/lrdecay1/bs8/n_att_layer5/head4/n_embd3500/seq_len100000/epoch20/nlines100000/04-23-2022_13-33-43/model"
            mconf = BERTConfig(n_input_val,n_output_val,seq_len=br_seq_len,n_attention_layer=br_n_attention_layer,n_head=br_n_head,n_embd=br_n_embd, attn_pdrop=br_attn_pdrop,resid_pdrop=br_resid_pdrop, embd_pdrop=br_embd_pdrop,exp_num=exp_num, freeze_pretrained_layer=freeze_pretrained_layers)
            model = BERT(mconf)

        model =torch.nn.DataParallel(model)

        load_path = br_loaddir 
        loaded_model_dict = torch.load(load_path, map_location=torch.device('cpu')).state_dict()
        # initial model state
        model_dict = model.state_dict()
        unselected_layers = ['module.expand_layer.weight', 'module.expand_layer.bias','module.ablock.ln1.weight', 'module.ablock.ln1.bias', 'module.ablock.ln2.weight', 'module.ablock.ln2.bias', 'module.ablock.attn.key.weight', 'module.ablock.attn.key.bias', 'module.ablock.attn.query.weight', 'module.ablock.attn.query.bias', 'module.ablock.attn.value.weight', 'module.ablock.attn.value.bias', 'module.ablock.attn.proj.weight', 'module.ablock.attn.proj.bias','module.last_layer.human.weight', 'module.last_layer.human.bias", "module.last_layer.mouse.weight', 'module.last_layer.mouse.bias']
        # update initial with loaded model dict
        pretrained_dict = {k: v for k, v in loaded_model_dict.items() if (k not in unselected_layers)}
        model_dict.update(pretrained_dict)
        # load the updated initial to model
        model.load_state_dict(model_dict)
        
        if args.freeze_pretrained_layers:
            
            for name, param in model.named_parameters():
                
                # print(name)
                if param.requires_grad and 'basenji_last_layer' not in name:
                    param.requires_grad = False
        else:
            freeze_pretrained_layers=False
    else: 
        mconf = BERTConfig(n_input_val,n_output_val,seq_len=br_seq_len,n_attention_layer=br_n_attention_layer,n_head=br_n_head,n_embd=br_n_embd, attn_pdrop=br_attn_pdrop,resid_pdrop=br_resid_pdrop, embd_pdrop=br_embd_pdrop,exp_num=exp_num, freeze_pretrained_layer=args.freeze_pretrained_layers,pretrain_length=args.pretrain_length)
        model = BERT(mconf)    
        
elif args.model_architecture == 'statespace':
    # get args that start with 'ss_'. Strip the 'ss_' from the front of the name.
    ss_prefix = 'ss_'
    ss_config_args = {argname[len(ss_prefix):]: argval for argname, argval in vars(args).items() if argname.find(ss_prefix) == 0}
    ss_config_args['output_size'] = exp_num
    ss_config_args['target_len'] = args.target_len
    model_config = ss_model.SSModelConfig(**ss_config_args)
    model = ss_model.SSModel(model_config)

elif args.model_architecture =='enformer_pytorch':
    # print("enter enformer_pytorch")
    # print("efa_enformer_n_layer",efa_enformer_n_layer)
    if args.ro_only_mouse_12:
        num_features= 11
    elif args.ro_only_cattle or args.ro_only_pig:
        num_features= 13
    elif args.ro_only_mouse_h3k27me3 or args.ro_only_rhesus_h3k27me3 or args.ro_only_chicken_h3k27me3:
        num_features= 1
    elif args.ro_only_human:
        num_features= 5313
    elif args.ro_only_mouse:
        num_features= 1643
        if args.finetune_mouse:
            num_features= 1
    
    if not args.track_distribution==0:
        num_features= 1
    if not args.num_tracks==0:
        # print("num_features", args.num_tracks)
        num_features= 1+ args.num_tracks

    model = Enformer.from_hparams(
    dim = 1536,
    depth = efa_enformer_n_layer, 
    #depth = 11, # the orignial one is 11
    heads = 8,
    output_heads = dict(human = num_features),#, mouse = 1643),
    target_length = 896,
    use_checkpointing = args.ro_use_checkpointing,
    transformer_with_linear= args.efa_transformer_with_linear,
    with_final_pointwise= args.efa_with_final_pointwise
    )
    if args.ro_pretrained_pretraining :
        model =torch.nn.DataParallel(model)
        load_path = args.ro_pretrained_path
        loaded_model_dict = torch.load(load_path, map_location=torch.device('cpu')).state_dict()
        # initial model state
        model_dict = model.state_dict()
        unselected_layers = ['module._heads.human.0.weight', 'module._heads.human.0.bias']
        
        
        
        # if args.zero_last_layer:
        #     for name, param in model.named_parameters():
        #         if 'last_layer' in name:
        #             torch.nn.init.zeros_(param)
        # update initial with loaded model dict
        pretrained_dict = {k: v for k, v in loaded_model_dict.items() if (k not in unselected_layers)}
        # print("model_dict", model_dict.keys())
        # print("model_dict", model_dict.keys())
        model_dict.update(pretrained_dict)
        
        # print("pretrained_dict", pretrained_dict.keys())
        # load the updated initial to model
        
        model.load_state_dict(model_dict)

elif args.model_architecture == 'enformer_rewrite':
    print("enter enformer rewrite")
    
    n_input_val = 1
    n_output_val = 1
    
    ro_prefix = 'ro_'
    ro_config_args = {argname[len(ro_prefix):]: argval for argname, argval in vars(args).items() if argname.find(ro_prefix) == 0}
    ro_config_args['target_len'] = args.target_len
    ro_config_args['n_input'] = n_input_val
    ro_config_args['n_output'] = n_output_val
    ro_config_args['exp_num'] = exp_num
    ro_config_args['enformer_output_heads'] = dict(human = 5313)
    # print("ro_config_args",ro_config_args)
    mconf = our_model_rewrite.BERTConfig(task_type=args.task_type,include_mouse=args.include_mouse,pretrain_length=args.pretrain_length,both_middle_100k=args.both_middle_100k, **ro_config_args)
    model = our_model_rewrite.BERT_rewrite(mconf)

    if args.ro_pretrained_pretraining :
        model =torch.nn.DataParallel(model)
        load_path = args.ro_pretrained_path
        loaded_model_dict = torch.load(load_path, map_location=torch.device('cpu')).state_dict()
        # initial model state
        model_dict = model.state_dict()
        unselected_layers = ['module.expand_layer.weight', 'module.expand_layer.bias','module.ablock.ln1.weight', 'module.ablock.ln1.bias', 'module.ablock.ln2.weight', 'module.ablock.ln2.bias', 'module.ablock.attn.key.weight', 'module.ablock.attn.key.bias', 'module.ablock.attn.query.weight', 'module.ablock.attn.query.bias', 'module.ablock.attn.value.weight', 'module.ablock.attn.value.bias', 'module.ablock.attn.proj.weight', 'module.ablock.attn.proj.bias']
        if  args.task_type=='basenji' or args.no_pretrain_last_layer:
            unselected_layers = ['module.last_layer.weight', 'module.last_layer.bias']
            if not args.contribution_score =='none': 
                unselected_layers=[]
            print("unselected_layers")
        if  args.task_type=='rhesus_12': # or args.no_pretrain_last_layer:
            unselected_layers = ["module.last_layer.human.weight", "module.last_layer.human.bias", "module.last_layer.mouse.weight", "module.last_layer.mouse.bias"]
            # print("['module.last_layer.weight', 'module.last_layer.bias']")
        if args.fine_tune_human:
            unselected_layers = ["module.last_layer.mouse.weight", "module.last_layer.mouse.bias"]
        # if args.zero_last_layer:
        #     for name, param in model.named_parameters():
        #         if 'last_layer' in name:
        #             torch.nn.init.zeros_(param)
        # update initial with loaded model dict
        pretrained_dict = {k: v for k, v in loaded_model_dict.items() if (k not in unselected_layers)}
        
        # print("model_dict", model_dict.keys())
        model_dict.update(pretrained_dict)
        
        # print("pretrained_dict", pretrained_dict.keys())
        # load the updated initial to model
        
        model.load_state_dict(model_dict)
    
    # print("args.corr_tissue",args.corr_tissue)
    if not args.corr_tissue =="none":
        if args.ro_only_mouse_12:
            model =torch.nn.DataParallel(model)
            # load_path = args.ro_pretrained_path
            load_path='/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20221101_103414-2hel0fxw/files/model'
            loaded_model_dict = torch.load(load_path, map_location=torch.device('cpu')).state_dict()
            # initial model state
            model_dict = model.state_dict()
            unselected_layers = ['module.expand_layer.weight', 'module.expand_layer.bias','module.ablock.ln1.weight', 'module.ablock.ln1.bias', 'module.ablock.ln2.weight', 'module.ablock.ln2.bias', 'module.ablock.attn.key.weight', 'module.ablock.attn.key.bias', 'module.ablock.attn.query.weight', 'module.ablock.attn.query.bias', 'module.ablock.attn.value.weight', 'module.ablock.attn.value.bias', 'module.ablock.attn.proj.weight', 'module.ablock.attn.proj.bias']
            
            if not args.contribution_score =='none' or not args.corr_tissue =='none': 
                unselected_layers=[]
                print("unselected_layers")
            # print("544")
            pretrained_dict = {k: v for k, v in loaded_model_dict.items() if (k not in unselected_layers)}
            # print("model_dict", model_dict.keys())
            # print("model_dict", pretrained_dict.keys())
            keys = list(pretrained_dict.keys())
            for key in keys:
                print(key[7:])
                pretrained_dict[key[7:]] = pretrained_dict[key]
                del pretrained_dict[key]
            # print("553")
            model_dict.update(pretrained_dict)
            
            # print("pretrained_dict", pretrained_dict.keys())
            # load the updated initial to model
            
            model.load_state_dict(model_dict)
            
        
        if args.ro_only_pig:
            model =torch.nn.DataParallel(model)
            load_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/run-20221102_052514-3vd8pstm/files/model'
            loaded_model_dict = torch.load(load_path, map_location=torch.device('cpu')).state_dict()
            # initial model state
            unselected_layers=[]
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in loaded_model_dict.items() if (k not in unselected_layers)}
            
            keys = list(pretrained_dict.keys())
            for key in keys:
                # print(key[7:])
                pretrained_dict[key[7:]] = pretrained_dict[key]
                del pretrained_dict[key]
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            
            
    if args.zero_last_layer:
        
        for name, param in model.named_parameters():
            if 'last_layer' in name:
                torch.nn.init.zeros_(param)
                print("param",param)
        


elif args.model_architecture == 'pretrained_enformer':
    print("enter pretrained enformer")
    model = Enformer.from_pretrained('EleutherAI/enformer-official-rough',use_checkpointing = True)

else:
    raise ValueError('unknown model architecture!')


# Trainer part
# Extract class

if args.task_type=='basenji':
    if args.include_mouse == False or args.fine_tune_human :
        if args.metric_type=="enformer_pytorch":
            Trainer = trainer_regression_pytorch.Trainer
            TrainerConfig = trainer_regression_pytorch.TrainerConfig
        elif args.metric_type=="tf":
            Trainer = trainer_regression_tf.Trainer
            TrainerConfig = trainer_regression_tf.TrainerConfig
        elif args.metric_type=="vance":
            print("here")
            Trainer = trainer_regression_vance.Trainer
            TrainerConfig = trainer_regression_vance.TrainerConfig
    elif args.include_mouse ==True:
        print("include mouse")
        Trainer = trainer_regression_human_mouse.Trainer
        TrainerConfig = trainer_regression_human_mouse.TrainerConfig
    if args.ro_only_mouse or args.ro_only_mouse_12 or args.ro_only_cattle or args.ro_only_chicken or args.ro_only_mole_rat or args.ro_only_pig or args.ro_only_mouse_12 or args.ro_only_rhesus or args.ro_only_dog or args.ro_only_mouse_h3k27ac or args.ro_only_mouse_h3k27me3 or args.ro_only_rhesus_h3k27ac or args.ro_only_rhesus_h3k27me3 or args.ro_only_chicken_h3k27ac or args.ro_only_chicken_h3k27me3:
        if args.metric_type=="enformer_pytorch":
            Trainer = trainer_regression_pytorch.Trainer
            TrainerConfig = trainer_regression_pytorch.TrainerConfig
        if args.metric_type=="tf":
            Trainer = trainer_regression_tf.Trainer
            TrainerConfig = trainer_regression_tf.TrainerConfig
        print("match the experiments")
        if args.ro_only_mouse and (not args.num_tracks==0):
            Trainer = trainer_regression_tracks.Trainer
            TrainerConfig = trainer_regression_tracks.TrainerConfig
            args.max_train_examples = 4164
            # print("num_tracks", args.num_tracks)
        # if not args.track_distribution==0:
        #     print()
        #     Trainer = trainer_regression_track_distribution.Trainer
        #     TrainerConfig = trainer_regression_track_distribution.TrainerConfig
        
        if not args.corr_tissue=="none":
            Trainer = trainer_regression_corr.Trainer
            TrainerConfig = trainer_regression_corr.TrainerConfig
        
        
        # if args.ro_only_cattle or args.ro_only_pig or args.ro_only_mouse_12:
        #     args.max_train_examples = 5714
            
    # elif args.ro_only_rhesus:
    #     Trainer = trainer_regression_rhesus_nucleus.Trainer
    #     TrainerConfig = trainer_regression.TrainerConfig
elif args.task_type=='pretraining':
    Trainer = trainer_classification.Trainer
    TrainerConfig = trainer_classification.TrainerConfig
elif args.task_type=='rhesus_caudate_nucleus' or args.task_type=='rhesus_12':
    Trainer = trainer_regression_rhesus_nucleus.Trainer
    TrainerConfig = trainer_classification.TrainerConfig



if args.wandb_offline:
    os.environ["WANDB_API_KEY"] = "edbae7642a4b9abb9956aa5e88151020caec0605"
    os.environ["WANDB_MODE"] = "offline"
    print("offline")

model_path='./random/model'


if args.optim_type == 'adamw':
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
elif args.optim_type == 'adafactor':
    optimizer = adafactor.Adafactor(model.parameters(), lr=args.learning_rate)
elif args.optim_type == 'adamw_norm':
    optimizer = adamw_norm.AdamW_bias(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, use_norm_scaling=True)

if not args.no_wandb:
    
    job_name=""
    if not args.num_tracks==0:
        job_name=job_name+"numtracks_"+str(args.num_tracks)
        
    if args.track_distribution>0:
        job_name="td_"+str(args.track_distribution)
    # job_name="lr_"+str(args.learning_rate)+ "_wd"+ str(args.weight_decay)
    if args.ro_only_mouse_12:
        job_name="mouse_"+job_name
    elif args.ro_only_cattle :
        job_name="cattle_"+job_name
    elif args.ro_only_pig:
        job_name="pig_"+job_name
    elif args.ro_only_mouse_h3k27me3: 
        job_name="mouse_"+job_name
    elif args.ro_only_rhesus_h3k27me3 :
        job_name="rhesus_"+job_name
    elif args.ro_only_chicken_h3k27me3:
        job_name="chicken_"+job_name
    
    if args.ro_pretrained_pretraining:
        job_name= job_name+"_y"
    else:
        job_name= job_name+"_n"
    if args.freeze_pretrained_layers_test:
        job_name= job_name+"_freeze"
        
    
    
    # settings = wandb.Settings(job_name=job_name)
    from datetime import datetime
    now = datetime.now()
    date_time = now.strftime("%m_%d_%Y_%H_%M_%S")
    new_id_name= job_name+"_"+ date_time
    # id_name=new_id_name
    
    # args.checkpoint_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb_local/checkpoints/"+new_id_name+"/checkpoint*"
    # model_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb_local/checkpoints/"+new_id_name+"/model"
    args.checkpoint_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/"+new_id_name+"/checkpoint*"
    model_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/"+new_id_name+"/model"
    
    print("args.checkpoint_path",args.checkpoint_path)
    print(new_id_name)
    current_epoch=1
    it_total=0
    ex_total=0
    
    def compare_state_dicts(state_dict1, state_dict2):
        # Check if the state dicts have the same keys
        if set(state_dict1.keys()) != set(state_dict2.keys()):
            print("State dicts do not have the same keys")
            return False

        # Check if all parameters are the same for each key
        for key in state_dict1.keys():
            if not torch.equal(state_dict1[key], state_dict2[key]):
                print(f"Difference found in key: {key}")
            else:
                print(f"same for key: {key}")
                
                

        print("The state dicts are identical")
        return True
    
    if args.wandb_resume:
        # id_name=args.id_name
        
        # args.checkpoint_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb_local/checkpoints/"+args.id_name+"/checkpoint*"
        # model_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb_local/checkpoints/"+args.id_name+"/model"
        if args.num_tracks>0 or args.ro_only_mouse_12 :
            args.checkpoint_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/"+args.id_name+"/checkpoint*"
            model_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/"+args.id_name+"/model"
        else: 
            args.checkpoint_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb_local/checkpoints/"+args.id_name+"/checkpoint*"
            model_path = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb_local/checkpoints/"+args.id_name+"/model"
        
        run=wandb.init(project=args.wandb_project,name=job_name, id=args.id_name, resume=args.wandb_resume )
        print("args.checkpoint_path",args.checkpoint_path)
        
        # checkpoint = torch.load(wandb.restore(args.checkpoint_path))
        checkpoint = torch.load(args.checkpoint_path)
        # print("checkpoint['it_total']",checkpoint['it_total'])
        # print("checkpoint['ex_total']",checkpoint['ex_total'])
        it_total=checkpoint['it_total']
        ex_total=checkpoint['ex_total']
        
        model.to(device)
        # model_dict.update(pretrained_dict)
        # model.load_state_dict(model_dict)
        print("checkpoint['model_state_dict']", checkpoint['model_state_dict'].keys)
        
        new_state_dict = {key.replace('module.module.', 'module.'): value for key, value in checkpoint['model_state_dict'].items()}


        # Print the state dict
        # for key, value in state_dict.items():
        #     print(key, value.shape)
        # model.load_state_dict(checkpoint['model_state_dict'],strict=True)
        print("devide",device)
        
        random_state_dict = model.state_dict()
        print("checkpoint['current_epoch']",checkpoint['current_epoch'])
        
        # for key, value in new_state_dict.items():
        #     print(f"{key} is on {value.device}") #---- this in on cuda 0 
        # for key, value in state_dict.items():
        #     print(f"{key} is on {value.device}")
        
        # model.to('cpu')
        
        # print("change from old stat-dict to pretrained", compare_state_dicts(new_state_dict, random_state_dict))
        # print("change from old stat-dict to pretrained", compare_state_dicts(new_state_dict, checkpoint['model_state_dict']))
        model.load_state_dict(new_state_dict,strict=True)
        updated_state_dict = model.state_dict()
        print("change from new state-dic to pretrained", compare_state_dicts(new_state_dict, updated_state_dict))
        
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        current_epoch = checkpoint['current_epoch']
        # loss = checkpoint['loss']
        # id_name= checkpoint['id_name']
    else:
        # os.mkdir("/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb_local/checkpoints/"+new_id_name)
        os.mkdir("/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/wandb/checkpoints/"+new_id_name)
        
        run=wandb.init(project=args.wandb_project,name=job_name,id=new_id_name, resume=args.wandb_resume )
    
    # wandb.init(project=args.wandb_project,name=job_name,id=id_name )
    
    # model_path = os.path.join(wandb.run.dir, 'model')
    # checkpoint_path = os.path.join(wandb.run.dir, 'checkpoints')
    # print("model_path",model_path)

    # send all the arguments as wandb config so they are easily accessible from the web ui.
    args.model_path=model_path
    print("logdir",logdir)
    wandb.config.update(args, allow_val_change=True)



if args.freeze_pretrained_layers_test: #and args.task_type=='pretraining':
    
    for name, param in model.named_parameters():
        if param.requires_grad and '_heads' not in name:
            param.requires_grad = False

    # for name, param in model.named_parameters():
        # print(name, param.requires_grad)
   
# For the number of tracks of experiments      
import random
from itertools import chain

# For the num tracks experiment
sample_list=[]
select_list=[]
if not args.num_tracks==0:
    concatenated_range = chain(range(0,280), range(281, 1643))
    sample_list = random.sample(list(concatenated_range), args.num_tracks)
    sample_list.sort() 
    select_list=[280]+sample_list
    
    print(select_list)
print("args.max_train_examples",args.max_train_examples)
tconf = TrainerConfig(epochs=epochs, 
                    current_epoch= current_epoch,
                    it_total=it_total,
                    ex_total=ex_total,
                    batch_size=batch_size,
                    learning_rate= lr,
                    logdir= logdir,
                    lr_decay = lr_decay,
                    model_name=model_path,
                    checkpoint_path=args.checkpoint_path,
                    organism=organism_tag,
                    pretrain_tag=br_pretrain_tag,
                    loss_type=loss_type,
                    freeze_pretrained_layers=br_freeze_pretrained_layers,
                    unfreeze_pretrained_layers=br_unfreeze_pretrained_layers,
                    max_train_examples=args.max_train_examples,
                    validate=args.validate,
                    model_architecture=args.model_architecture,
                    lr_type=lr_type,
                    to_train=args.to_train,
                    include_mouse=args.include_mouse,
                    weight_decay=args.weight_decay,
                    grad_norm_clip=args.grad_norm_clip,
                    optim_type= args.optim_type,
                    optimizer=optimizer,
                    pretrain_length=args.pretrain_length,
                    conv_type=args.ro_conv_type,
                    both_middle_100k=args.both_middle_100k,
                    no_wandb=args.no_wandb,
                    no_cut=args.ro_no_cut,
                    pretrain_middle_896=args.ro_pretrain_middle_896,
                    pretrain_middle_1536=args.ro_pretrain_middle_1536,
                    task_type=args.task_type,
                    only_human=args.ro_only_human,
                    only_mouse=args.ro_only_mouse,
                    only_mouse_new=args.ro_only_mouse_new,
                    only_rhesus=args.ro_only_rhesus,
                    only_mouse_12=args.ro_only_mouse_12,
                    only_pig=args.ro_only_pig,
                    only_dog=args.ro_only_dog,
                    only_cattle=args.ro_only_cattle,
                    only_chicken=args.ro_only_chicken,
                    only_mole_rat=args.ro_only_mole_rat,
                    only_mouse_h3k27ac= args.ro_only_mouse_h3k27ac,
                    only_mouse_h3k27me3= args.ro_only_mouse_h3k27me3,
                    only_rhesus_h3k27ac = args.ro_only_rhesus_h3k27ac,
                    only_rhesus_h3k27me3 = args.ro_only_rhesus_h3k27me3,
                    only_chicken_h3k27ac = args.ro_only_chicken_h3k27ac,
                    only_chicken_h3k27me3 = args.ro_only_chicken_h3k27me3,
                    num_tracks= args.num_tracks,
                    sample_list=select_list,
                    track_distribution= args.track_distribution,
                    corr_tissue=args.corr_tissue,
                    finetune_mouse=args.finetune_mouse
                    )

if args.task_type=='basenji':
    trainer = Trainer(model, train_dataset, validation_dataset, tconf, mouse_train_dataset=mouse_train_dataset, mouse_validation_dataset=mouse_validation_dataset, num_tracks=args.num_tracks,sample_list=sample_list)
    
elif args.task_type=='pretraining':
    trainer = Trainer(model=model, train_dataset=train_dataset, config=tconf)

elif args.task_type=='rhesus_caudate_nucleus' or args.task_type=='rhesus_12':
    trainer = Trainer(model=model, train_dataset=train_dataset, validation_dataset=validation_dataset, config=tconf)


if args.contribution_score=="none": 
    trainer.train()
elif args.contribution_score=="input_gradient_single_position": 
    Score = Contribution_Score.InputGradient
    ScoreConfig = Contribution_Score.ScoreConfig
    
    sconf = ScoreConfig()
    score= Score(model=model, train_dataset=train_dataset, validation_dataset=validation_dataset, config=sconf)
    score.calculate_score_single_position()
    
elif args.contribution_score=="input_gradient_multiple_positions": 
    Score = Contribution_Score.InputGradient
    ScoreConfig = Contribution_Score.ScoreConfig
    
    sconf = ScoreConfig()
    score= Score(model=model, train_dataset=train_dataset, validation_dataset=validation_dataset, config=sconf)
    score.calculate_score_multiple_positions()
    
elif args.contribution_score=="attention_avg": 
    Score = Contribution_Score.AttentionAvg
    ScoreConfig = Contribution_Score.ScoreConfig
    sconf = ScoreConfig()
    score= Score(model=model, train_dataset=train_dataset, validation_dataset=validation_dataset, config=sconf)
    score.calculate_score()


