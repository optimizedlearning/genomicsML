"""

I'm writing it line by line this time.

"""

import math
import logging
import sys
sys.path.append('path_to_venv/lib/python3.8/site-packages')

import torch
import torch.nn as nn
from torch.nn import functional as F
from minBert.clipreduction import clipreduction

# What is this?
logger = logging.getLogger(__name__)

# What is this?
STATE_DICT_KEY_DEFAULT="state_dict"
CONFIG_KEY_DEFAULT="config"


# First we define a configuration class. 
class BERTConfig:
    
    """Consider what variables to be added with value and what other to be chose by user"""
    n_embd= 768
    block_size =10000
    embd_pdrop = 0.1

    
    def __init__(self, n_val, **kwargs):
        #self.vocab_size = vocab_size
        #self.block_size = block_size
        self.n_val = n_val


class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pos_emb= nn.Parameter(torch.zeros(1, config.block_size, config.n_embd))
        self.tok_emb= nn.Linear(config.n_val, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)
    

    def forward(self, tensor):
        b, seq_len,n_val = tensor.size() # t must be sequence length  # I doubt b is the bs
        print("shape of tensor: ", tensor.size())
        print("shape of tensor: ", tensor)
        position_embeddings = self.pos_emb[:,:seq_len,:]
        print("shape of position embedding: ", position_embeddings.size())
        print("position embedding: ", position_embeddings)
        tensor= self.tok_emb(tensor)

        print("x: ", tensor.size())
        print("x:",tensor)
        tensor = self.drop(tensor + position_embeddings)
        #tensor = self.drop(tensor)
        return tensor

class Pre_Attention_CNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.cnn1 = nn.Conv1d(in_channels=config.n_embd, out_channels=100, kernel_size=3, stride=1, padding = 1) 
        self.cnn2 = nn.Conv1d(in_channels=100, out_channels=100, kernel_size=3, stride=1, padding = 1)
        self.cnn3 = nn.Conv1d(in_channels=100, out_channels=config.n_embd, kernel_size=3, stride=1, padding = 1)
        self.relu_act = nn.ReLU()

    def forward(self, x, layer_past=None):

        print("pre-transpose ", x.size() )
        x = x.transpose(1, 2)
        print("pre-cnn1 ", x.size() )
        x = self.cnn1(x)
        x = self.relu_act(x)
        print("pre-cnn2 ", x.size() )
        x = self.cnn2(x)
        x = self.relu_act(x)
        x = self.cnn2(x)
        x = self.relu_act(x)
        x = self.cnn3(x)
        x = self.relu_act(x)
        return x.transpose(1, 2)


class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
    def forward(self, x, layer_past=None):
        # these things are after position and token embedding
        B, T, C = x.size()
        

class Block(nn.Module):
    def __init__(self, config):
        pass
    def forward(self, x):
        pass

class pre_Attention_CNN(nn.Module):
    def __init__(self, config):
        pass
    def forward(self, x):
        pass


class BERT(nn.Module):
    
    def __init__(self, config):
        super().__init__()
    def get_features(self, idx):
        pass
    def forward(self, idx, targets=None, mask=None):
        pass

