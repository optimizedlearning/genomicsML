import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys

#from human_pretraining.seqdataset import SeqDataset #
#import model.model as model
import model.model_pretraining as model
import model.training_loop as trainer
#import loader.get_tensors_from_bed as bed_loader
#import loader.classdataset as bed_dataset
#import loader.dataset_generation as bed_dataset
import loader.pickledataset as dataset


# GPU setting: Define the device
device = 'cpu'# if no GPU then it is cpu 
if torch.cuda.is_available():
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    device = torch.cuda.current_device() # if there is GPU then use GPU 

batch_size=5
seq_len=100000
numlines=20


bed_path2 = '20_line_100k_len.pickle'
#bed_path3 = '100k_line_100k_len.pickle'

train_dataset = dataset.SeqDataset(bed_path2)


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
tconf = TrainerConfig(batch_size=batch_size)
trainer = Trainer(model, train_dataset, tconf)

# Train
trainer.train()




