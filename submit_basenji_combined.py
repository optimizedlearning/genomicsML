import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys

import model.model_classic_basenji as model
import model.ss_model as ss_model
import model.training_loop_reg as trainer
import loader.pickledataset as dataset
import wandb

################################################################
import argparse

parser = argparse.ArgumentParser(description='Pretrain a BERT model on genomic data.')

parser.add_argument('--learning_rate', '-lr', type=float, default= 3e-4)
parser.add_argument('--batch_size', '-b', type=int, default=16)
parser.add_argument('--epochs', '-e', type=int, default=992)
parser.set_defaults(lr_decay=False)
parser.add_argument('--n_attention_layer', type=int, default=12)
parser.add_argument('--n_head', type=int, default=12)
#parser.add_argument('--type', type=int, default=1)
parser.add_argument('--n_embd', type=int, default=768)
parser.add_argument('--numlines', type=int, default=992, help='number of lines of training data to process')
parser.add_argument('--validation_numlines', type=int, default=992, help='number of lines of validation data to process')
parser.add_argument('--lr_decay', type=int, default=0)
parser.add_argument('--embd_pdrop', type=float, default=0.1)
parser.add_argument('--resid_pdrop', type=float, default=0.1)
parser.add_argument('--attn_pdrop', type=float, default=0.1)
parser.add_argument('--seq_len', type=int, default=100000, help='number of base pairs in one training sequences.')
parser.add_argument('--logdir', default='./runs/', help='Tensorboard logdir')
parser.add_argument('--loaddir', default='./runs/', help='Pretrained model loaddir')
parser.add_argument('--wandb_project', default=None, help='set wandb project default loads from wand login setting in environment variable')
parser.add_argument('--script_name', default=None, help='name and time stamp of the submit script')
parser.add_argument('--timestamp', default=None, help='time stamp of the submit script')
parser.add_argument('--organism_tag',type=str, default='human',choices=['human', 'mouse'])
parser.add_argument('--pretrain_tag',type=str, default='no_pretrain',choices=['no_pretrain', '6000', '7000', '3500'])
#parser.add_argument('--human_mouse', type=str, default='human', choices=['human', 'mouse'])
parser.add_argument('--model_type_tag',type=str, default='classic', help='model_type_tag')
parser.add_argument('--ss_n_encod', type-int, default=6, help='number of items in the encoding vocab')
parser.add_argument('--ss_n_layer', type=int, default=12, help='number of layers for statespace model')
parser.add_argument('--ss_k_size', type=int, default=5, help='kernel size for initial convolution in statespace model')
parser.add_argument('--ss_stride', type=int, default=3, help='kernel stride for initial convolution in statespace model')
parser.add_argument('--ss_n_embd', type=int, default=512, help='embedding dimension for statespace model')
parser.add_argument('--ss_n_state', type=int, default=1, help='number of states for statespace model (basically a matrix factorization dimension... consider deprecating)')
parser.add_argument('--ss_n_model', type=int, default=128, help='number of dimensions for statespace model')
parser.add_argument('--ss_pos_embed_length', type=int, default=65536, help='length of period position embeddings.')
parser.add_argument('--ss_real)init', type=float, default=0.01, help='initial value of model decay factor')
parser.add_argument('--ss_activation', type=str, default='gelu', help='activation function')

args = parser.parse_args()
################################################################


wandb.init(project=args.wandb_project)
# send all the arguments as wandb config so they are easily accessible from the web ui.
wandb.config.update(args)

print("Pretraining Bert with the following arguments:")
for arg in vars(args):
    print(arg, getattr(args, arg))


# GPU setting: Define the device
device = 'cpu'# if no GPU then it is cpu
if torch.cuda.is_available():
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    device = torch.cuda.current_device() # if there is GPU then use GPU

# Settings

#pickle_path = 'basenji_human_test2.pickle'

lr = args.learning_rate
lr_decay= False
if args.lr_decay==0:
    lr_decay=False
else:
    lr_decay = True
batch_size=args.batch_size
n_attention_layer = args.n_attention_layer
n_head=args.n_head
seq_len=args.seq_len
epochs=args.epochs
numlines=(args.numlines-(args.numlines%args.batch_size))
validation_numlines=args.validation_numlines
logdir=args.logdir
n_embd=args.n_embd
embd_pdrop=args.embd_pdrop
resid_pdrop=args.resid_pdrop
attn_pdrop=args.attn_pdrop
timestamp=args.timestamp
loaddir=args.loaddir
script_name=args.script_name
organism_tag=args.organism_tag
model_type_tag=args.model_type_tag
pretrain_tag=args.pretrain_tag



if organism_tag=='mouse':
    pickle_path= 'basenji_mouse_test.pickle'
    exp_num = 1643
elif organism_tag=='human':
    pickle_path= 'basenji_human_test2.pickle'
    exp_num = 5313
else:
    raise ValueError(f'unknown organism {organism_tag} (argparse should prevent this error from happening)')
#train_dataset = dataset.SeqDataset(numlines=numlines,type ='mouse')
train_dataset = dataset.SeqDataset(pickle_path,numlines=numlines,skip_numlines=validation_numlines)
validation_dataset = dataset.SeqDataset(pickle_path,numlines=validation_numlines,skip_numlines=0)

if args.model_tag == 'bert':
    # Model part
    # Extract class
    BERT = model.BERT
    BERTConfig = model.BERTConfig


    # Creat instantiation
    n_input_val = 1
    n_output_val = 1
    mconf = BERTConfig(n_input_val,n_output_val,seq_len=seq_len,n_attention_layer=n_attention_layer,n_head=n_head,n_embd=n_embd, attn_pdrop=attn_pdrop,resid_pdrop=resid_pdrop, embd_pdrop=embd_pdrop,exp_num=exp_num)
    model = BERT(mconf)
    if not pretrain_tag=="none":
        model =torch.nn.DataParallel(model)

        load_path = loaddir #'./runs_performer/classic_transformer_4embd_lr3e-4/lrdecay1/bs8/n_att_layer5/head4/n_embd3500/seq_len100000/epoch20/nlines100000/04-23-2022_13-33-43/model'
        loaded_model_dict = torch.load(load_path, map_location=torch.device('cpu')).state_dict()
        
        # initial model state
        model_dict = model.state_dict()
        #print(model.state_dict())
        unselected_layers = ['module.expand_layer.weight', 'module.expand_layer.bias','module.ablock.ln1.weight', 'module.ablock.ln1.bias', 'module.ablock.ln2.weight', 'module.ablock.ln2.bias', 'module.ablock.attn.key.weight', 'module.ablock.attn.key.bias', 'module.ablock.attn.query.weight', 'module.ablock.attn.query.bias', 'module.ablock.attn.value.weight', 'module.ablock.attn.value.bias', 'module.ablock.attn.proj.weight', 'module.ablock.attn.proj.bias']

        # update initial with loaded model dict
        pretrained_dict = {k: v for k, v in loaded_model_dict.items() if (k not in unselected_layers)}
        model_dict.update(pretrained_dict)

        # load the updated initial to model
        model.load_state_dict(model_dict)
elif args.model_tag == 'statespace':
    # get args that start with 'ss_'. Strip the 'ss_' from the front of the name.
    ss_prefix = 'ss_'
    ss_config_args = {argname[len(ss_prefix):]: argval for argname, argval in vars(args).iteritems() if argname.find(ss_prefix) == 0}
    ss_config_args['output_size'] = exp_num
    model_config = ss_model.SSModelConfig(**ss_config_args)
    model = ss_model.SSMOdel(model_config)


# Trainer part
# Extract class
Trainer = trainer.Trainer
TrainerConfig = trainer.TrainerConfig

# Creat instantiation
tconf = TrainerConfig(epochs=epochs, batch_size=batch_size,
                    learning_rate= lr,logdir= logdir,lr_decay = lr_decay,
                    model_name= logdir+'/model',
                    organism=organism_tag)


trainer = Trainer(model, train_dataset, validation_dataset, tconf,pretrain_tag=pretrain_tag)

# Train
trainer.train()






