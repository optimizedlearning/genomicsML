import math
import logging
from re import X
import sys
from tkinter.tix import X_REGION
#sys.path.append('path_to_venv/lib/python3.8/site-packages')

import torch
from torch import nn, einsum
from torch.nn import functional as F
from model.helpers import cparam
from einops import rearrange, reduce
from einops.layers.torch import Rearrange
import model.utils as utils

# Enformer Import 
import math
from torch.utils.checkpoint import checkpoint_sequential
from enformer_pytorch.data import str_to_one_hot, seq_indices_to_one_hot
from enformer_pytorch.config_enformer import EnformerConfig
from transformers import PreTrainedModel





# # What is this?
# logger = logging.getLogger(__name__)

# What is this?
STATE_DICT_KEY_DEFAULT="state_dict"
CONFIG_KEY_DEFAULT="config"


# constants

SEQUENCE_LENGTH = 196_608
TARGET_LENGTH = 896

##################################
# helpers
##################################

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def map_values(fn, d):
    return {key: fn(values) for key, values in d.items()}

def exponential_linspace_int(start, end, num, divisible_by = 1):
    def _round(x):
        return int(round(x / divisible_by) * divisible_by)

    base = math.exp(math.log(end / start) / (num - 1))
    return [_round(start * base**i) for i in range(num)]

def log(t, eps = 1e-20):
    return torch.log(t.clamp(min = eps))

# losses and metrics

def poisson_loss(pred, target):
    return (pred - target * log(pred)).mean()

def pearson_corr_coef(x, y, dim = 1, reduce_dims = (-1,)):
    x_centered = x - x.mean(dim = dim, keepdim = True)
    y_centered = y - y.mean(dim = dim, keepdim = True)
    return F.cosine_similarity(x_centered, y_centered, dim = dim).mean(dim = reduce_dims)

# relative positional encoding functions

def get_positional_features_exponential(positions, features, seq_len, min_half_life = 3.):
    max_range = math.log(seq_len) / math.log(2.)
    half_life = 2 ** torch.linspace(min_half_life, max_range, features, device = positions.device)
    half_life = half_life[None, ...]
    positions = positions.abs()[..., None]
    return torch.exp(-math.log(2.) / half_life * positions)

def get_positional_features_central_mask(positions, features, seq_len):
    center_widths = 2 ** torch.arange(1, features + 1, device = positions.device).float()
    center_widths = center_widths - 1
    return (center_widths[None, ...] > positions.abs()[..., None]).float()

def gamma_pdf(x, concentration, rate):
    log_unnormalized_prob = torch.xlogy(concentration - 1., x) - rate * x
    log_normalization = (torch.lgamma(concentration) - concentration * torch.log(rate))
    return torch.exp(log_unnormalized_prob - log_normalization)

def get_positional_features_gamma(positions, features, seq_len, stddev = None, start_mean = None, eps = 1e-8):
    if not exists(stddev):
        stddev = seq_len / (2 * features)

    if not exists(start_mean):
        start_mean = seq_len / features

    mean = torch.linspace(start_mean, seq_len, features, device = positions.device)
    mean = mean[None, ...]
    concentration = (mean / stddev) ** 2
    rate = mean / stddev ** 2
    probabilities = gamma_pdf(positions.float().abs()[..., None], concentration, rate)
    probabilities = probabilities + eps
    outputs = probabilities / torch.amax(probabilities, dim = -1, keepdim = True)
    return outputs

def get_positional_embed(seq_len, feature_size, device):
    distances = torch.arange(-seq_len + 1, seq_len, device = device)

    feature_functions = [
        get_positional_features_exponential,
        get_positional_features_central_mask,
        get_positional_features_gamma
    ]

    num_components = len(feature_functions) * 2

    if (feature_size % num_components) != 0:
        raise ValueError(f'feature size is not divisible by number of components ({num_components})')

    num_basis_per_class = feature_size // num_components

    embeddings = []
    for fn in feature_functions:
        embeddings.append(fn(distances, num_basis_per_class, seq_len))

    embeddings = torch.cat(embeddings, dim = -1)
    embeddings = torch.cat((embeddings, torch.sign(distances)[..., None] * embeddings), dim = -1)
    return embeddings

def relative_shift(x):
    to_pad = torch.zeros_like(x[..., :1])
    x = torch.cat((to_pad, x), dim = -1)
    _, h, t1, t2 = x.shape
    x = x.reshape(-1, h, t2, t1)
    x = x[:, :, 1:, :]
    x = x.reshape(-1, h, t1, t2 - 1)
    return x[..., :((t2 + 1) // 2)]


class BERTConfig:

    """Consider what variables to be added with value and what other to be chose by user"""
    embd_pdrop = 0
    resid_pdrop = 0
    attn_pdrop = 0

    n_embd= 1024
    block_size =100000
    n_head = 8
    n_attention_layer = 6
    n_channel_cnn = 64
    n_intermediate = None
    max_short_seq_len=2000
    seq_len=100000
    n_encod = 5
    exp_num = 1643
    target_len = 896
    conv_norm_type = 'batch_norm' # 'layer_norm'
     


    def __init__(self, n_input_val, n_output, seq_len,**kwargs):

        self.n_input_val = n_input_val
        self.n_output = n_output
        self.seq_len=seq_len
        for k,v in kwargs.items():
            setattr(self, k ,v)


##################################
# Enformer classes
##################################

class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x

class GELU(nn.Module):
    def forward(self, x):
        return torch.sigmoid(1.702 * x) * x

class AttentionPool(nn.Module):
    def __init__(self, dim, pool_size = 2):
        super().__init__()
        self.pool_size = pool_size
        self.pool_fn = Rearrange('b d (n p) -> b d n p', p = 2)
        self.to_attn_logits = nn.Conv2d(dim, dim, 1, bias = False)

    def forward(self, x):
        b, _, n = x.shape
        remainder = n % self.pool_size
        needs_padding = remainder > 0

        if needs_padding:
            x = F.pad(x, (0, remainder), value = 0)
            mask = torch.zeros((b, 1, n), dtype = torch.bool, device = x.device)
            mask = F.pad(mask, (0, remainder), value = True)

        x = self.pool_fn(x)
        logits = self.to_attn_logits(x)

        if needs_padding:
            mask_value = -torch.finfo(logits.dtype).max
            logits = logits.masked_fill(self.pool_fn(mask), mask_value)

        attn = logits.softmax(dim = -1)

        return (x * attn).sum(dim = -1)

class TargetLengthCrop(nn.Module):
    def __init__(self, target_length):
        super().__init__()
        self.target_length = target_length

    def forward(self, x):
        seq_len, target_len = x.shape[-2], self.target_length

        if target_len == -1:
            return x

        if seq_len < target_len:
            raise ValueError(f'sequence length {seq_len} is less than target length {target_len}')

        trim = (target_len - seq_len) // 2

        if trim == 0:
            return x

        return x[:, -trim:trim]

def ConvBlock(dim, dim_out = None, kernel_size = 1):
    return nn.Sequential(
        nn.BatchNorm1d(dim),
        GELU(),
        nn.Conv1d(dim, default(dim_out, dim), kernel_size, padding = kernel_size // 2)
    )

   

class Attention(nn.Module):
    def __init__(
        self,
        dim,
        *,
        num_rel_pos_features,
        heads = 8,
        dim_key = 64,
        dim_value = 64,
        dropout = 0.,
        pos_dropout = 0.
    ):
        super().__init__()
        self.scale = dim_key ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(dim, dim_key * heads, bias = False)
        self.to_k = nn.Linear(dim, dim_key * heads, bias = False)
        self.to_v = nn.Linear(dim, dim_value * heads, bias = False)

        self.to_out = nn.Linear(dim_value * heads, dim)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

        # relative positional encoding

        self.num_rel_pos_features = num_rel_pos_features

        self.to_rel_k = nn.Linear(num_rel_pos_features, dim_key * heads, bias = False)
        self.rel_content_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))
        self.rel_pos_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))

        # dropouts

        self.pos_dropout = nn.Dropout(pos_dropout)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x):
        n, h, device = x.shape[-2], self.heads, x.device

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), (q, k, v))

        q = q * self.scale

        content_logits = einsum('b h i d, b h j d -> b h i j', q + self.rel_content_bias, k)

        positions = get_positional_embed(n, self.num_rel_pos_features, device)
        positions = self.pos_dropout(positions)
        rel_k = self.to_rel_k(positions)

        rel_k = rearrange(rel_k, 'n (h d) -> h n d', h = h)
        rel_logits = einsum('b h i d, h j d -> b h i j', q + self.rel_pos_bias, rel_k)
        rel_logits = relative_shift(rel_logits)

        logits = content_logits + rel_logits
        attn = logits.softmax(dim = -1)
        attn = self.attn_dropout(attn)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)





##################################
# Our classes 
##################################

class Token_Embedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        self.encod = nn.Embedding(config.n_encod,config.n_encod)
        
    def forward(self, x):
        x = self.encod(x)
        return x

class ConvBlock_class(nn.Module):
    def __init__(self, config, dim, dim_out=None, kernel_size=1, stride = 1):
        super().__init__()
        self.config=config
        
        if config.conv_norm_type=='batch_norm':
            self.norm = nn.BatchNorm1d(dim)
        elif config.conv_norm_type=='layer_norm':
            self.norm = nn.LayerNorm1d(dim)
        
        self.conv =  nn.Conv1d(dim, default(dim_out, dim), kernel_size, padding = kernel_size // 2, stride = stride)
    
    def forward(self, x):
        if not self.config.conv_norm_type=='none':
            x = self.norm(x)
        x = GELU(x)
        x = self.conv(x)
        return x
    

class Conv_Embedding(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.encod = nn.Embedding(config.n_encod,config.n_encod)
        # The first parameter is num_embeddings (int) – size of the dictionary of embeddings
        # The second parameter is embedding_dim (int) – the size of each embedding vector
        # The n_encod is 5.
        # Our volcab size is 5(4+1). So the first dimension is 5 = n_encod.
        # For each number, we want a (5,1) vector to represent it. So the second dimension is n_encod.
        self.batch_norm1=nn.BatchNorm1d(config.n_encod)
        self.cnn1 = nn.Conv1d(in_channels=config.n_encod, out_channels=64, kernel_size=8, stride=4, padding = 3)
        
        self.batch_norm2=nn.BatchNorm1d(64)
        self.cnn2 = nn.Conv1d(in_channels=64, out_channels=256, kernel_size=10, stride=5, padding = 4)
        
        self.batch_norm3=nn.BatchNorm1d(256)
        self.cnn3 = nn.Conv1d(in_channels=256, out_channels=config.n_embd, kernel_size=10, stride=5, padding = 4)
        
        
    def forward(self, x):

        x = self.encod(x)#.view(b,small_seq_len,w) # [B, L, H]
        x = utils.extract_center(x, self.config.seq_len) # [B, S=seq_len, H]
        # print("after encod", x.size())

        
        #b, small_seq_len, w = x.size()
        x = x.transpose(1, 2)
        
        # x = self.batch_norm1(x)
        # x = F.relu(x)
        x = self.cnn1(x)
        # print("after conv1", x.size())

        x = self.batch_norm2(x)
        x = F.relu(x)
        x = self.cnn2(x)
        # print("after conv2", x.size())

        x = self.batch_norm3(x)
        x = F.relu(x)
        x = self.cnn3(x)
        # print("after conv3", x.size())
        #x = F.relu(x)
        x = x.transpose(1, 2)
        return x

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
            n_intermediate = config.n_embd#4 *config.n_embd

        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, n_intermediate),
            nn.GELU(),
            nn.Linear(n_intermediate, config.n_embd),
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



##########################
# config
##########################


class BERTConfig:

    """Consider what variables to be added with value and what other to be chose by user"""
    embd_pdrop = 0
    resid_pdrop = 0
    attn_pdrop = 0

    n_embd= 1024
    block_size =100000
    n_head = 8
    n_attention_layer = 6
    n_channel_cnn = 64
    n_intermediate = None
    max_short_seq_len=2000
    seq_len=100000
    n_encod = 5
    exp_num = 1643
    target_len = 896
    dim = n_embd
     


    def __init__(self, n_input_val, n_output, seq_len,**kwargs):

        self.n_input_val = n_input_val
        self.n_output = n_output
        self.seq_len=seq_len
        for k,v in kwargs.items():
            setattr(self, k ,v)
        
        self.dim = 1536
        self.depth = 11
        self.heads = 8
        self.output_heads = dict(human = 5313)
        self.target_length = 896
        self.attn_dim_key = 64
        self.dropout_rate = 0.4
        self.attn_dropout = 0.05
        self.pos_dropout = 0.01
        self.use_checkpointing = False
        self.use_convnext = False
        self.num_downsamples = 7    # genetic sequence is downsampled 2 ** 7 == 128x in default Enformer - can be changed for higher resolution
        self.dim_divisible_by = 128




class BERT_rewrite(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config
        # self.acnn = Conv_Embedding(config)
        self.aembd = Postion_Embeddings(config)

        # self.blocks = nn.Sequential(*[Block(config)
        #                for _ in range(config.n_attention_layer)])
        self.norm = nn.LayerNorm(config.n_embd)
        self.seq_len=config.seq_len
        self.dimension = config.exp_num
        self.exp_num = config.exp_num
        # self.basenji_last_layer = nn.Linear(config.n_embd, self.exp_num, bias=True)
        

        self.dim = config.dim
        half_dim = config.dim // 2
        twice_dim = config.dim * 2
        # create stem
        self.stem = nn.Sequential(
            nn.Conv1d(4, half_dim, 15, padding = 7),
            Residual(ConvBlock(half_dim)),
            AttentionPool(half_dim, pool_size = 2)
        )
        # create conv tower
        self.filter_list = exponential_linspace_int(half_dim, config.dim, num = (config.num_downsamples - 1), divisible_by = config.dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]
        print("self.filter_list",self.filter_list)
        conv_layers = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in, dim_out",dim_in, dim_out)
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size = 5),
                Residual(ConvBlock(dim_out, dim_out, 1)),
                AttentionPool(dim_out, pool_size = 2)
            ))
        self.conv_tower = nn.Sequential(*conv_layers)

        transformer = []
        for _ in range(config.n_attention_layer):
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(config.dim),
                    Attention(
                        config.dim,
                        heads = config.heads,
                        dim_key = config.attn_dim_key,
                        dim_value = config.dim // config.heads,
                        dropout = config.attn_dropout,
                        pos_dropout = config.pos_dropout,
                        num_rel_pos_features = config.dim // config.heads
                    ),
                    nn.Dropout(config.dropout_rate)
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(config.dim),
                    nn.Linear(config.dim, config.dim * 2),
                    nn.Dropout(config.dropout_rate),
                    nn.ReLU(),
                    nn.Linear(config.dim * 2, config.dim),
                    nn.Dropout(config.dropout_rate)
                ))
            ))

        self.transformer = nn.Sequential(*transformer)
        self.final_pointwise = nn.Sequential(
            Rearrange('b n d -> b d n'),
            ConvBlock(self.filter_list[-1], twice_dim, 1),
            Rearrange('b d n -> b n d'),
            nn.Dropout(config.dropout_rate / 8),
            GELU()
        )
        self.basenji_last_layer=nn.Linear(self.dim * 2, self.exp_num)
        self.softplus = nn.Softplus()
        self.rearrange1= Rearrange('b n d -> b d n')
        self.rearrange2= Rearrange('b d n -> b n d')


    def get_features(self, x):

        # x = idx[:,15536:115536]
        # print(" in model x size ",idx.size())
        # x = self.acnn(idx)
        # print("before everthing ", x.size())
        if isinstance(x, list):
            # print("convert one hot str")
            x = str_to_one_hot(x)

        elif x.dtype == torch.long:
            # print("convert one hot seq")
            x = seq_indices_to_one_hot(x)
        
        
        # print("after one hot", x.size())
        # x = seq_indices_to_one_hot(idx)
        # x = x.transpose(1, 2)
        x = self.rearrange1(x)
        # print("before stem ", x.size())
        x = self.stem(x)
        # print("before conv tower ", x.size())
        x = self.conv_tower(x)
        # x = x.transpose(1, 2)
        x = self.rearrange2(x)
        # print("before conv", x.size())
        
        # print("before embd", x.size())
        x = self.aembd(x) # This is the position embeding layer
        # print("before transformer", x.size())
        x = self.transformer(x)
        # x = self.blocks(x)
        # x = self.norm(x)

        

        return x
    def forward(self, x):
        features = self.get_features(x)
        # print("before extract", x.size())
        x = utils.extract_center(features, self.config.target_len)
        # x = features[:,52:948,:]
        
       
        
        b, small_seq_len, w = x.size()
        # print("before final pointwise ", x.size())
        x = self.final_pointwise(x)
        # unroll = x.view(b,self.config.target_len,self.exp_num)
        # print("unroll 1 ", unroll)
        # print("before final basenji ", x.size())
        x = self.basenji_last_layer(x)
        # print("before softplus ", x.size())
        x = self.softplus(x)
        # print("unroll 2 ", unroll)
        return x#.transpose(1, 2)


    def get_save_dict(self, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        return {
            config_key: self.config,
            state_dict_key: self.state_dict()
        }

    def save_to_checkpoint(self, checkpoint_path, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        torch.save(self.get_save_dict(config_key, state_dict_key), checkpoint_path)





class Enformer_ori(PreTrainedModel):
    config_class = EnformerConfig
    base_model_prefix = "enformer"

    @staticmethod
    def from_hparams(**kwargs):
        return Enformer_ori(EnformerConfig(**kwargs))

    def __init__(self, config):
        super().__init__(config)
        
        self.dim = config.dim
        half_dim = config.dim // 2
        twice_dim = config.dim * 2

        # create stem

        self.stem = nn.Sequential(
            nn.Conv1d(4, half_dim, 15, padding = 7),
            Residual(ConvBlock(half_dim)),
            AttentionPool(half_dim, pool_size = 2)
        )

        # create conv tower

        self.filter_list = exponential_linspace_int(half_dim, config.dim, num = (config.num_downsamples - 1), divisible_by = config.dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]

        
        print("self.filter_list",self.filter_list)
        
        conv_layers = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in, dim_out",dim_in, dim_out)
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size = 5),
                Residual(ConvBlock(dim_out, dim_out, 1)),
                AttentionPool(dim_out, pool_size = 2)
            ))

        self.conv_tower = nn.Sequential(*conv_layers)

        # transformer

        transformer = []
        for _ in range(config.depth):
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(config.dim),
                    Attention(
                        config.dim,
                        heads = config.heads,
                        dim_key = config.attn_dim_key,
                        dim_value = config.dim // config.heads,
                        dropout = config.attn_dropout,
                        pos_dropout = config.pos_dropout,
                        num_rel_pos_features = config.dim // config.heads
                    ),
                    nn.Dropout(config.dropout_rate)
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(config.dim),
                    nn.Linear(config.dim, config.dim * 2),
                    nn.Dropout(config.dropout_rate),
                    nn.ReLU(),
                    nn.Linear(config.dim * 2, config.dim),
                    nn.Dropout(config.dropout_rate)
                ))
            ))

        self.transformer = nn.Sequential(*transformer)

        # target cropping

        self.target_length = config.target_length
        self.crop_final = TargetLengthCrop(config.target_length)

        # final pointwise

        self.final_pointwise = nn.Sequential(
            Rearrange('b n d -> b d n'),
            ConvBlock(self.filter_list[-1], twice_dim, 1),
            Rearrange('b d n -> b n d'),
            nn.Dropout(config.dropout_rate / 8),
            GELU()
        )

        # create trunk sequential module

        self._trunk = nn.Sequential(
            Rearrange('b n d -> b d n'),
            self.stem,
            self.conv_tower,
            Rearrange('b d n -> b n d'),
            self.transformer,
            self.crop_final,
            self.final_pointwise
        )

        # create final heads for human and mouse

        self.add_heads(**config.output_heads)

        # use checkpointing on transformer trunk

        self.use_checkpointing = config.use_checkpointing

    def add_heads(self, **kwargs):
        self.output_heads = kwargs

        self._heads = nn.ModuleDict(map_values(lambda features: nn.Sequential(
            nn.Linear(self.dim * 2, features),
            nn.Softplus()
        ), kwargs))

    def set_target_length(self, target_length):
        crop_module = self._trunk[-2]
        crop_module.target_length = target_length

    @property
    def trunk(self):
        return self._trunk

    @property
    def heads(self):
        return self._heads

    def trunk_checkpointed(self, x):
        x = rearrange(x, 'b n d -> b d n')
        x = self.stem(x)
        x = self.conv_tower(x)
        x = rearrange(x, 'b d n -> b n d')
        x = checkpoint_sequential(self.transformer, len(self.transformer), x)
        x = self.crop_final(x)
        x = self.final_pointwise(x)
        return x

    def forward(
        self,
        x,
        target = None,
        return_corr_coef = False,
        return_embeddings = False,
        return_only_embeddings = False,
        head = None
    ):
        if isinstance(x, list):
            x = str_to_one_hot(x)

        elif x.dtype == torch.long:
            x = seq_indices_to_one_hot(x)

        no_batch = x.ndim == 2

        if no_batch:
            x = rearrange(x, '... -> () ...')

        trunk_fn = self.trunk_checkpointed if self.use_checkpointing else self._trunk
        x = trunk_fn(x)

        if no_batch:
            x = rearrange(x, '() ... -> ...')

        if return_only_embeddings:
            return x

        out = map_values(lambda fn: fn(x), self._heads)

        if exists(head):
            assert head in self._heads, f'head {head} not found'
            out = out[head]

        if exists(target):
            assert exists(head), 'head must be passed in if one were to calculate loss directly with targets'

            if return_corr_coef:
                return pearson_corr_coef(out, target)

            return poisson_loss(out, target)

        if return_embeddings:
            return out, x
        # print("filter_list",self.filter_list)
        return out

