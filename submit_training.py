import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys

<<<<<<< HEAD
#from human_pretraining.seqdataset import SeqDataset #
#import model.model as model
import model.model as model
=======

import model.model_pretraining as model
>>>>>>> 899c4821f3c6d640e4d6e38b4e6970204c0d214b
import model.training_loop as trainer
import loader.pickledataset as dataset


# GPU setting: Define the device
device = 'cpu'# if no GPU then it is cpu 
if torch.cuda.is_available():
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    device = torch.cuda.current_device() # if there is GPU then use GPU 

batch_size=32
seq_len= 100000
numlines=100000



#bed_path2 = '20_line_100k_len.pickle'
#bed_path2 = '2000_line_100k_len_Mar_25.pickle'
bed_path2 = '100k_line_100k_len_Mar_25.pickle'

train_dataset = dataset.SeqDataset(bed_path2,numlines=numlines)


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
tconf = TrainerConfig(batch_size=batch_size,logdir= './runs/test/', model_name= 'trained_model/test.model')
#tconf = TrainerConfig(batch_size=batch_size,logdir= './runs/Mar25/parallel_model_v2/new_dataset/no_lrdecay/100klines/', model_name= 'trained_model/Mar25/parallel_model_v2/new_dataset/no_lrdecay/100klines.model')
trainer = Trainer(model, train_dataset, tconf)

# Train
trainer.train()






