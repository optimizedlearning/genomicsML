import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


#from human_pretraining.seqdataset import SeqDataset #
import minBert.model
import minBert.trainer

# Model part 
# Extract class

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
BERT = minBert.model.BERT
BERTConfig = minBert.model.BERTConfig

# Creat instantiation
n_input_val = 5
n_output_val = 4
mconf = BERTConfig(n_input_val,n_output_val)
model = BERT(mconf)


# Trainer part 
# Extract class
Trainer = minBert.trainer.Trainer
TrainerConfig = minBert.trainer.TrainerConfig

# Creat instantiation
tconf = TrainerConfig()
trainer = Trainer(model, train_dataset, None, tconf)


# Train
trainer.train(progress_bar=True)



