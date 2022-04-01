import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys


import model.model as model
import model.training_loop as trainer
import loader.pickledataset as dataset

################################################################
import argparse

parser = argparse.ArgumentParser(description='Pretrain a BERT model on genomic data.')
parser.add_argument('--genome_file', '-gf', default='../human_pretraining/hg38.1kb.seq.bed',
		    help='file containing genome data')
parser.add_argument('--checkpoint_path', '-cp', default='./runs/',
		    help='where to store model checkpoints')
parser.add_argument('--checkpoint_interval', '-cp-int', type=int, default=10000,
		    help='how often to store checkpoints')
parser.add_argument('--logdir', default='./runs/', help='Tensorboard logdir')
parser.add_argument('--learning_rate', '-lr', type=float, default=6e-4)
parser.add_argument('--batch_size', '-b', type=int, default=128)
parser.add_argument('--warmup_tokens', '-wt', type=int, default=512*200)
parser.add_argument('--final_tokens', '-ft', type=int, default=-1, help='final tokens for cosine decay. default (-1) sets final tokens to total number of tokens to train for.')
parser.add_argument('--weight_decay', '-wd', type=float, default=0.1)
parser.add_argument('--num_workers', '-nw', type=int, default=2)
parser.add_argument('--lr_decay', dest='lr_decay', action='store_true')
parser.add_argument('--no-lr_decay', dest='lr_decay', action='store_false')
parser.set_defaults(lr_decay=True)

parser.add_argument('--n_layer', type=int, default=12)
parser.add_argument('--n_head', type=int, default=12)
parser.add_argument('--n_embd', type=int, default=768)
parser.add_argument('--use_z_residuals', dest='use_z_residuals', action='store_true')
parser.add_argument('--no-use_z_residuals', dest='use_z_residuals', action='store_false')
parser.set_defaults(use_z_residuals=False)

parser.add_argument('--prob_blank', type=float, default=0.15, help='probability to blank out tokens in training data')
parser.add_argument('--prob_random', type=float, default=0.0, help='probability to replace token with random token in training data')
parser.add_argument('--numlines', type=int, default=100000000, help='number of lines of training data to process')
parser.add_argument('--seq_size', type=int, default=500, help='number of base pairs in one training sequences.')
parser.add_argument('--shift_size', type=int, default=3)


parser.add_argument('--random_control', dest='random_control', action='store_true')
parser.add_argument('--no-random_control', dest='random_control', action='store_false')
parser.set_defaults(random_control=False)
parser.add_argument('--token_size', type=int, default=5)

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
batch_size=16
seq_len= 100000
numlines=992
pickle_path = '100k_line_100k_len_Mar_25.pickle'
train_dataset = dataset.SeqDataset(pickle_path,numlines=numlines)


# Model part
# Extract class
BERT = model.BERT
BERTConfig = model.BERTConfig

# Creat instantiation
n_input_val = 1
n_output_val = 1
mconf = BERTConfig(n_input_val,n_output_val,seq_len=seq_len)
model = BERT(mconf)


# Trainer part
# Extract class
Trainer = trainer.Trainer
TrainerConfig = trainer.TrainerConfig

# Creat instantiation
tconf = TrainerConfig(batch_size=batch_size,logdir= './runs_test/test_parser_1', model_name= 'test_models/test.model')
#tconf = TrainerConfig(batch_size=batch_size,logdir= './runs/Mar31/fix_spike/1000lines', model_name= 'trained_model/Mar31/fix_spike.model')
trainer = Trainer(model, train_dataset, tconf)

# Train
trainer.train()




