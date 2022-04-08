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

#parser.add_argument('--logdir', default='./runs/', help='Tensorboard logdir')
parser.add_argument('--learning_rate', '-lr', type=float, default= 3e-4)
parser.add_argument('--batch_size', '-b', type=int, default=16)
parser.add_argument('--epochs', '-e', type=int, default=992)

parser.set_defaults(lr_decay=False)
parser.add_argument('--n_layer', type=int, default=12)
parser.add_argument('--n_head', type=int, default=12)
parser.add_argument('--n_embd', type=int, default=768)
parser.add_argument('--numlines', type=int, default=992, help='number of lines of training data to process')

parser.add_argument('--seq_size', type=int, default=100000, help='number of base pairs in one training sequences.')
parser.add_argument('--logdir', default='./runs/', help='Tensorboard logdir')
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
train_dataset = dataset.SeqDataset(pickle_path,numlines=(args.numlines-args.numlines%args.batch_size))


# Model part
# Extract class
BERT = model.BERT
BERTConfig = model.BERTConfig

# Creat instantiation
n_input_val = 1
n_output_val = 1
mconf = BERTConfig(n_input_val,n_output_val,seq_len=args.seq_size)
model = BERT(mconf)


# Trainer part
# Extract class
Trainer = trainer.Trainer
TrainerConfig = trainer.TrainerConfig

# Creat instantiation
tconf = TrainerConfig(epochs=args.epochs, batch_size=args.batch_size,
                    learning_rate= args.learning_rate,logdir= args.logdir, 
                    model_name= 'test_models/test.model')
#tconf = TrainerConfig(batch_size=batch_size,
#                     logdir= './runs/Mar31/fix_spike/1000lines', 
#                     model_name= 'trained_model/Mar31/fix_spike.model')
trainer = Trainer(model, train_dataset, tconf)

# Train
trainer.train()




