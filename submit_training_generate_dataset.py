import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys

#from human_pretraining.seqdataset import SeqDataset #
#import model.model as model
import model.model_pretraining as model
import model.training_loop as trainer
import loader.get_tensors_from_bed as bed_loader
#import loader.classdataset as bed_dataset
import loader.dataset_generation as bed_dataset
#import loader.pickledataset as bed_dataset


# GPU setting: Define the device
device = 'cpu'# if no GPU then it is cpu 
if torch.cuda.is_available():
    print("Let's use", torch.cuda.device_count(), "GPUs!")
    device = torch.cuda.current_device() # if there is GPU then use GPU 

batch_size=1
seq_len=100000
numlines=100000

bed_path = 'data/small_test_data1.bed'
bed_path2 = 'hg38.100kline_len100k.1.seq.bed'
bed_path3 = 'mini_100_data.pickle'
'''
bed_df = bed_loader.read_bed_file(bed_path)
bed_list = bed_loader.bed_to_tensors(bed_df)
print("bed list len: ", len(bed_list))
print("bed list[0] len: ",len(bed_list[0]))
print("bed list[0][0] len: ",len(bed_list[0][0]))
print("bed list[0][1] len: ", len(bed_list[0][1]))'''
#train_dataset = bed_dataset.SeqDataset(bed_list)
train_dataset = bed_dataset.SeqDataset(bed_path2)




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

