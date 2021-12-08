import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import sys

#from human_pretraining.seqdataset import SeqDataset #
import model.model as model
import model.training_loop as trainer
import loader.get_tensors_from_bed as bed_loader
import loader.classdataset as bed_dataset

# Model part
# Extract class

bed_path = 'data/small_test_data1.bed'


bed_df = bed_loader.read_bed_file(bed_path)
bed_list = bed_loader.bed_to_tensors(bed_df)
print("bed list len: ", len(bed_list))
print("bed list[0] len: ",len(bed_list[0]))
print("bed list[0][0] len: ",len(bed_list[0][0]))
print("bed list[0][1] len: ", len(bed_list[0][1]))
train_dataset = bed_dataset.encodedDataset(bed_list)



# Creat instantiation
"""
train_dataset = SeqDataset(args.genome_file,
                           prob_blank=args.prob_blank,
                           prob_random=args.prob_random,
                           numlines=args.numlines,
                           random_control=args.random_control,
                           seq_size=args.seq_size,
                           shift_size=args.shift_size,
                           token_size=args.token_size)
"""

# Model part
# Extract class
BERT = model.BERT
BERTConfig = model.BERTConfig

# Creat instantiation
n_input_val = 4
n_output_val = 1
mconf = BERTConfig(n_input_val,n_output_val, block_size=393216, seq_len=393216)
model = BERT(mconf)


# Trainer part
# Extract class
Trainer = trainer.Trainer
TrainerConfig = trainer.TrainerConfig

# Creat instantiation
tconf = TrainerConfig(batch_size=1)
trainer = Trainer(model, train_dataset, tconf)

# Train
trainer.train()



