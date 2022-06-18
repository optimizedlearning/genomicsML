import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys

#import model.model_classic_basenji as model
import model.training_loop_eval_enformer as trainer
import loader.pickledataset as dataset

import wandb

from loader.expanded_basenji import BasenjiDataset


################################################################
import argparse

parser = argparse.ArgumentParser(description='Pretrain a BERT model on genomic data.')

parser.add_argument('--learning_rate', '-lr', type=float, default= 3e-4)
parser.add_argument('--batch_size', '-b', type=int, default=16)
parser.add_argument('--epochs', '-e', type=int, default=992)
parser.add_argument('--human_mouse', default='human')
parser.set_defaults(lr_decay=False)
parser.add_argument('--n_attention_layer', type=int, default=12)
parser.add_argument('--n_head', type=int, default=12)
parser.add_argument('--n_embd', type=int, default=768)
parser.add_argument('--numlines', type=int, default=992, help='number of lines of training data to process')
parser.add_argument('--validation_numlines', type=int, default=992, help='number of lines of training data to process')
parser.add_argument('--lr_decay', type=int, default=0)
parser.add_argument('--embd_pdrop', type=float, default=0.1)
parser.add_argument('--resid_pdrop', type=float, default=0.1)
parser.add_argument('--attn_pdrop', type=float, default=0.1)
parser.add_argument('--seq_len', type=int, default=100000, help='number of base pairs in one training sequences.')
parser.add_argument('--logdir', default='./runs/', help='Tensorboard logdir')
parser.add_argument('--wandb_project', default=None, help='set wandb project default loads from wand login setting in environment variable')
parser.add_argument('--script_name', default=None, help='name and time stamp of the submit script')
parser.add_argument('--notes', default=None, help='any special thing that this trial has')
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
# r = torch.cuda.memory_reserved(0)
# print("53 reserved", r)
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
human_mouse=args.human_mouse

if human_mouse=='mouse':
    pickle_path= 'basenji_mouse_test.pickle'
    exp_num = 1643
    #type = 'mouse'

    # metrics_results = train_metric.result()
    # metric_CAGE_result = train_metric_CAGE.result()
    # metric_DNASE_result = train_metric_DNASE.result()
    # metric_ATAC_result = train_metric_ATAC.result()
    # metric_CHIP_result = train_metric_CHIP.result()
if human_mouse=='human':
    pickle_path= 'basenji_human_test2.pickle'
    exp_num = 5313
    #type = 'human'

# train_dataset = dataset.SeqDataset(pickle_path,numlines=numlines,skip_numlines=validation_numlines)
# validation_dataset = dataset.SeqDataset(pickle_path,numlines=validation_numlines,skip_numlines=0)

train_dataset = BasenjiDataset('human', 'train')  # -> returns a IterableDataset object
validation_dataset = BasenjiDataset('human', 'valid') 

# Model part
# Extract class





# Trainer part
# Extract class
Trainer = trainer.Trainer
TrainerConfig = trainer.TrainerConfig

# Creat instantiation
tconf = TrainerConfig(epochs=epochs, batch_size=batch_size,
                    learning_rate= lr,logdir= logdir,lr_decay = lr_decay,
                    model_name= logdir+'/model')


trainer = Trainer(train_dataset=train_dataset, validation_dataset=validation_dataset,config=tconf)

trainer.train()


