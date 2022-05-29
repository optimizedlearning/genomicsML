import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys

import model.model_classic_basenji as model
import model.training_loop_for_basenji_dataset as trainer
import loader.basenji_data_class as dataset


################################################################
import argparse

parser = argparse.ArgumentParser(description='Pretrain a BERT model on genomic data.')

parser.add_argument('--learning_rate', '-lr', type=float, default= 3e-4)
parser.add_argument('--batch_size', '-b', type=int, default=16)
parser.add_argument('--epochs', '-e', type=int, default=992)

parser.set_defaults(lr_decay=False)
parser.add_argument('--n_attention_layer', type=int, default=12)
parser.add_argument('--n_head', type=int, default=12)
parser.add_argument('--n_embd', type=int, default=768)
parser.add_argument('--numlines', type=int, default=992, help='number of lines of training data to process')
parser.add_argument('--lr_decay', type=int, default=0)
parser.add_argument('--embd_pdrop', type=float, default=0.1)
parser.add_argument('--resid_pdrop', type=float, default=0.1)
parser.add_argument('--attn_pdrop', type=float, default=0.1)
parser.add_argument('--seq_len', type=int, default=100000, help='number of base pairs in one training sequences.')
parser.add_argument('--logdir', default='./runs/', help='Tensorboard logdir')
parser.add_argument('--type', type=int, default=1)
args = parser.parse_args()
################################################################




print("Pretraining Bert with the following arguments:")
for arg in vars(args):
    print(arg, getattr(args, arg))


# GPU setting: Define the device
device = 'cpu'# if no GPU then it is cpu 
if torch.cuda.is_available():
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    device = torch.cuda.current_device() # if there is GPU then use GPU 

# Settings 

pickle_path = '100k_line_100k_len_Mar_25.pickle'

lr = args.learning_rate
lr_decay= False
if args.lr_decay==0:
    lr_decay=False
else:
    lr_decay = True
batch_size=1
n_attention_layer = args.n_attention_layer
n_head=args.n_head
seq_len=args.seq_len
epochs=1
numlines=(args.numlines-(args.numlines%args.batch_size)) #992
logdir=args.logdir
n_embd=args.n_embd
embd_pdrop=args.embd_pdrop
resid_pdrop=args.resid_pdrop
attn_pdrop=args.attn_pdrop
type=args.type

if type == 1:
    numlines = 33521 
    train_dataset = dataset.SeqDataset(numlines=numlines,type ='mouse')
    print("This is mouse dataset")
    file_name= 'basenji_mouse_test.pickle'
    #file_name= 'basenji_mouse_1.pickle'
    
elif type ==2:
    numlines = 38171
    train_dataset = dataset.SeqDataset(numlines=numlines,type ='human')
    print("This is human dataset")
    file_name= 'basenji_human_fake.pickle'
    #file_name= 'basenji_human_1.pickle'
    
# Model part
# Extract class
BERT = model.BERT
BERTConfig = model.BERTConfig

# Creat instantiation
n_input_val = 1
n_output_val = 1
mconf = BERTConfig(n_input_val,n_output_val,seq_len=seq_len,n_attention_layer=n_attention_layer,n_head=n_head,n_embd=n_embd, attn_pdrop=attn_pdrop,resid_pdrop=resid_pdrop, embd_pdrop=embd_pdrop)
model = BERT(mconf)


# Trainer part
# Extract class
Trainer = trainer.Trainer
TrainerConfig = trainer.TrainerConfig

# Creat instantiation
tconf = TrainerConfig(epochs=epochs, batch_size=batch_size,
                    learning_rate= lr,logdir= logdir,lr_decay = lr_decay,
                    model_name= logdir+'/model',file_name=file_name)


trainer = Trainer(model, train_dataset, tconf)

# Train
trainer.train()





