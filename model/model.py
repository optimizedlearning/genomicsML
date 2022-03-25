import math
import logging
import sys
#sys.path.append('path_to_venv/lib/python3.8/site-packages')

import torch
import torch.nn as nn
from torch.nn import functional as F


# What is this?
logger = logging.getLogger(__name__)

# What is this?
STATE_DICT_KEY_DEFAULT="state_dict"
CONFIG_KEY_DEFAULT="config"


# First we define a configuration class.
class BERTConfig:

    """Consider what variables to be added with value and what other to be chose by user"""
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1

    n_embd= 1024#1024#512#256#128#64 #768
    block_size =100000
    n_head = 8
    n_attention_layer = 6#7#8#12
    n_channel_cnn = 64
    n_intermediate = None
    max_short_seq_len=2000
    seq_len=100000



    def __init__(self, n_input_val, n_output, seq_len,**kwargs):

        self.n_input_val = n_input_val
        self.n_output = n_output
        self.seq_len=seq_len
        for k,v in kwargs.items():
            setattr(self, k ,v)

class Conv_Embedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        n_channel_cnn = 64#config.n_channel_cnn
        seq_len=config.seq_len
        if seq_len<=1000:
            kernel_size=3
            stride=2
        
        else:

            gap=seq_len/1000
            stride= int(gap**(1/4))+1
            #print("stride", stride)
            kernel_size = stride+10+1
            #print("kernel_size", kernel_size)

        kernel_size = 10
        stride = 5
        self.cnn1 = nn.Conv1d(in_channels=config.n_input_val, out_channels=n_channel_cnn, kernel_size=8, stride=4, padding = 3)#int((kernel_size-1)/2))
        #self.pool1 = nn.MaxPool1d(kernel_size, stride=stride, padding = (kernel_size-1)//2)

        self.cnn2 = nn.Conv1d(in_channels=n_channel_cnn, out_channels=256, kernel_size=kernel_size, stride=stride, padding = 4)#int((kernel_size-1)/2))
        #self.pool2 = nn.MaxPool1d(kernel_size, stride=5, padding = (kernel_size-1)//2)

        self.cnn3 = nn.Conv1d(in_channels=256, out_channels=config.n_embd, kernel_size=kernel_size, stride=stride, padding = 4)#int((kernel_size-1)/2))
        #self.pool3 = nn.MaxPool1d(kernel_size, stride=5, padding = (kernel_size-1)//2)

        #self.cnn4 = nn.Conv1d(in_channels=64, out_channels=config.n_embd, kernel_size=kernel_size, stride=stride, padding = 4)#int((kernel_size-1)/2))
        #self.cnn4 = nn.Conv1d(in_channels=n_channel_cnn, out_channels=config.n_embd, kernel_size=kernel_size, stride=1, padding = int((kernel_size-1)/2))
        #self.pool4 = nn.MaxPool1d(8, stride=5, padding = (8-1)//2)

    def forward(self, x):
        
        ##print("before cnn1", x.size())
        x = self.cnn1(x)
        ##print("cnn1", x.size())
        x = F.relu(x)
        #x = self.pool1(x)
        #print("pool1", x.size())
        x = self.cnn2(x)
        ##print("cnn2", x.size())
        x = F.relu(x)
        #x = self.pool2(x)
        #print("pool2", x.size())
        x = self.cnn3(x)
        ##print("cnn3", x.size())
        x = F.relu(x)
        #x = self.pool3(x)
        #print("pool3", x.size())
        #x = self.cnn4(x)
        ##print("cnn4", x.size())
        #x = F.relu(x)
        #x = self.pool4(x)
        #print("pool4", x.size())
        x = x.transpose(1, 2)
        #print("transpose", x.size())
        return x # x.size[2] is useful


class Postion_Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pos_emb= nn.Parameter(torch.zeros(1, config.max_short_seq_len, config.n_embd))
        #self.tok_emb= nn.Linear(config.n_input_val, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)

    def forward(self, tensor):
        b, seq_len,n_input_val = tensor.size() # t must be sequence length  # I doubt b is the bs
        
        position_embeddings = self.pos_emb[:,:seq_len,:]
        #tensor= self.tok_emb(tensor)
        tensor = self.drop(tensor + position_embeddings)
        
        return tensor

class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(config.n_embd, config.n_embd)
        self.query = nn.Linear(config.n_embd, config.n_embd)
        self.value = nn.Linear(config.n_embd, config.n_embd)
        # regularization
        self.attn_drop = nn.Dropout(config.attn_pdrop)
        self.resid_drop = nn.Dropout(config.resid_pdrop)
        # output projection
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.n_head = config.n_head

    def forward(self, x,):
        B, T, C = x.size()
        #print("B,T,C", B, T, C)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(x).view(B, T, self.n_head, C //
                             self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = self.query(x).view(B, T, self.n_head, C //
                               self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # bi-directional self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        # re-assemble all head outputs side by side
        #y = att
 
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.resid_drop(self.proj(y))

        return y


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = SelfAttention(config)

        n_intermediate = config.n_intermediate
        if n_intermediate is None:
            n_intermediate = 4 *config.n_embd

        self.mlp = nn.Sequential(
            #nn.Linear(config.n_embd, n_intermediate),
            nn.GELU(),
            #nn.Linear(n_intermediate, config.n_embd),
            nn.Dropout(config.resid_pdrop),
        )

    def forward(self, x):
        # Not using residual at all
        #print("before each self attention ", x.size())
        x = x + self.attn(self.ln1(x))
        #print("after each self attention ")
        x = x + self.mlp(self.ln2(x))
        #print("after each attention mlp")
        return x


class BERT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.acnn = Conv_Embedding(config)
        self.aembd = Postion_Embeddings(config)
        self.ablock = Block(config)
        self.blocks = nn.Sequential(*[Block(config)
                      for _ in range(config.n_attention_layer)])
        self.norm = nn.LayerNorm(config.n_embd)

        self.seq_len=config.seq_len

        self.expand_layer = nn.Linear(config.n_embd, 4*100, bias=True)
        
    def get_features(self, idx):
        
        #print("####before everything",idx.size())
        x = self.acnn(idx)
        #print("####after cnn",x.size())
        x = self.aembd(x)
        #print("####after embd",x.size())
        x = self.blocks(x)
        #print("####after attention",x.size())
        x = self.norm(x)
        #print("####after norm",x.size())
        return x
    def forward(self, idx):
        features = self.get_features(idx)
        #print("####features shape", features.size())
        
        x = self.expand_layer(features)
        #print("####after expand", expand.size())
        b, small_seq_len, w = x.size()
        #unroll = x.view(b,100000,4)
        #print("####output", unroll.size())
        
        return x.view(b,100000,4)#unroll#.transpose(1, 2)


    def get_save_dict(self, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        return {
            config_key: self.config,
            state_dict_key: self.state_dict()
        }

    def save_to_checkpoint(self, checkpoint_path, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        torch.save(self.get_save_dict(config_key, state_dict_key), checkpoint_path)
