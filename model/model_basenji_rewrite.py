import math
import logging
from re import X
import sys
from tkinter.tix import X_REGION
from xml.etree.ElementInclude import include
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

# from enformer_pytorch import Enformer


# from performer_pytorch.performer_pytorch import PerformerLM, Performer, FastAttention, CrossAttention, ProjectionUpdater
# from performer_pytorch.performer_pytorch import SelfAttention as Performer_SelfAttention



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
        B, L, H = x.size()
        # print("enformer B, L, H ", B, L, H )

        seq_len, target_len = x.shape[-2], self.target_length

        if target_len == -1:
            return x

        if seq_len < target_len:
            raise ValueError(f'sequence length {seq_len} is less than target length {target_len}')

        trim = (target_len - seq_len) // 2
        # print("trim",-trim,trim)
        
        if trim == 0:
            return x
        # print("enformer crop ",(x[:, -trim:trim]).size())
        return x[:, -trim:trim]

def ConvBlock(dim, dim_out = None, kernel_size = 1, padding=None):
    # print("hello enformer conv")
    if padding==None:
        if kernel_size%2==0:
            padding = (kernel_size+1) // 2
        else:
            padding = (kernel_size) // 2
    return nn.Sequential(
        nn.BatchNorm1d(dim),
        GELU(),
        nn.Conv1d(dim, default(dim_out, dim), kernel_size, padding = padding)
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

class Attention_no_posisiton_embd(nn.Module):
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

        # self.to_rel_k = nn.Linear(num_rel_pos_features, dim_key * heads, bias = False)
        # self.rel_content_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))
        # self.rel_pos_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))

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

        # content_logits = einsum('b h i d, b h j d -> b h i j', q + self.rel_content_bias, k)
        content_logits = einsum('b h i d, b h j d -> b h i j', q, k)


        # positions = get_positional_embed(n, self.num_rel_pos_features, device)
        # positions = self.pos_dropout(positions)
        # rel_k = self.to_rel_k(positions)

        # rel_k = rearrange(rel_k, 'n (h d) -> h n d', h = h)
        # rel_logits = einsum('b h i d, h j d -> b h i j', q + self.rel_pos_bias, rel_k)
        # rel_logits = relative_shift(rel_logits)

        logits = content_logits #+ rel_logits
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

class Conv_Embedding_100k(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config=config
        self.encod = nn.Embedding(config.n_encod,config.n_encod)
        # The first parameter is num_embeddings (int) – size of the dictionary of embeddings
        # The second parameter is embedding_dim (int) – the size of each embedding vector
        # The n_encod is 5. 
        # Our volcab size is 5(4+1). So the first dimension is 5 = n_encod. 
        # For each number, we want a (5,1) vector to represent it. So the second dimension is n_encod. 
        
        self.cnn1 = nn.Conv1d(in_channels=config.n_encod, out_channels=64, kernel_size=8, stride=4, padding = 3)
        self.cnn2 = nn.Conv1d(in_channels=64, out_channels=256, kernel_size=10, stride=5, padding = 4)
        self.cnn3 = nn.Conv1d(in_channels=256, out_channels=config.n_embd, kernel_size=10, stride=5, padding = 4)
        
    def forward(self, x):
        # print("before encod", x.size())
        # print("before encoding", x)
        x = x.long()
        # print("before encoding", x)
        # x = x.transpose(1, 2)
        
        x = self.encod(x)#.view(b,small_seq_len,w)
        # print("after encod", x.size())
        # b, c, seq_len, w = x.size()
        # # print("b, seq_len, c, w ", b, seq_len, c, w )
        # x = x.view(b,seq_len,w)
        x = x.transpose(1, 2)
        # print("before cnn1", x.size())
        x = self.cnn1(x)
        # print("after conv1", x.size())
        x = F.relu(x)
        x = self.cnn2(x)
        # print("after conv2", x.size())
        x = F.relu(x)
        x = self.cnn3(x)
        # print("after conv3", x.size())
        x = F.relu(x)
        x = x.transpose(1, 2)
        return x 

class Conv_Embedding(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.cnn1 = nn.Conv1d(in_channels=config.n_encod, out_channels=64, kernel_size=8, stride=4, padding = 3)
        
        self.batch_norm1=nn.BatchNorm1d(64)
        self.cnn2 = nn.Conv1d(in_channels=64, out_channels=256, kernel_size=10, stride=4, padding = 4)
        
        self.batch_norm2=nn.BatchNorm1d(256)
        #self.cnn3 = nn.Conv1d(in_channels=256, out_channels=600, kernel_size=10, stride=5, padding = 4)
        self.cnn3 = nn.Conv1d(in_channels=256, out_channels=600, kernel_size=9, stride=4, padding = 4)
        self.batch_norm3=nn.BatchNorm1d(600)
        self.cnn4 = nn.Conv1d(in_channels=600, out_channels=config.n_embd, kernel_size=5, stride=2, padding = 2)
        
        
    def forward(self, x):
        # print("before cnn", x.size())
        x = self.cnn1(x)

        x = self.batch_norm1(x)
        x = F.relu(x)
        x = self.cnn2(x)

        x = self.batch_norm2(x)
        x = F.relu(x)
        x = self.cnn3(x)
        
        x = self.batch_norm3(x)
        x = F.relu(x)
        x = self.cnn4(x)
        # print("after cnn", x.size())
        return x

class Conv_Embedding_residual_pointwise(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.cnn1 = nn.Conv1d(in_channels=config.n_encod, out_channels=64, kernel_size=8, stride=4, padding = 3)
        self.residual_conv1= Residual(ConvBlock(64, 64, 1))

        self.batch_norm1=nn.BatchNorm1d(64)
        self.cnn2 = nn.Conv1d(in_channels=64, out_channels=256, kernel_size=10, stride=4, padding = 4)
        self.residual_conv2= Residual(ConvBlock(256, 256, 1))

        self.batch_norm2=nn.BatchNorm1d(256)
        self.cnn3 = nn.Conv1d(in_channels=256, out_channels=600, kernel_size=9, stride=4, padding = 4)
        self.residual_conv3= Residual(ConvBlock(600, 600, 1))

        self.batch_norm3=nn.BatchNorm1d(600)
        self.cnn4 = nn.Conv1d(in_channels=600, out_channels=config.n_embd, kernel_size=5, stride=2, padding = 2)
        self.residual_conv4= Residual(ConvBlock(config.n_embd, config.n_embd, 1))

    def forward(self, x):
        # print("hello enformer residual")
        # print("before conv", x.size())
        x = self.cnn1(x)
        x = self.residual_conv1(x)

        x = self.batch_norm1(x)
        x = F.relu(x)
        x = self.cnn2(x)
        x = self.residual_conv2(x)

        x = self.batch_norm2(x)
        x = F.relu(x)
        x = self.cnn3(x)
        x = self.residual_conv3(x)
        
        x = self.batch_norm3(x)
        x = F.relu(x)
        x = self.cnn4(x)
        x = self.residual_conv4(x)
        # print("after conv", x.size())
        return x

class Conv_Embedding_max_pool(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.conv1 = ConvBlock(config.n_encod, 64, kernel_size = 5)
        self.pool1 = torch.nn.MaxPool1d(2, stride=None, padding=0)

        self.batch_norm1=nn.BatchNorm1d(64)
        self.conv2= ConvBlock(64, 256, kernel_size = 5)
        self.pool2 = torch.nn.MaxPool1d(4, stride=None, padding=0)

        self.batch_norm2=nn.BatchNorm1d(256)
        self.conv3= ConvBlock(256, 600, kernel_size = 5)
        self.pool3 = torch.nn.MaxPool1d(4, stride=None, padding=0)

        self.batch_norm3=nn.BatchNorm1d(600)
        self.conv4= ConvBlock(600, config.n_embd, kernel_size = 5)
        self.pool4 = torch.nn.MaxPool1d(4, stride=None, padding=0)

    def forward(self, x):

        # print("hello enformer max pool")
        # print("before conv", x.size())
        x = self.conv1(x)
        
        x = self.pool1(x)
        # print("after pool", x.size())

        x = self.batch_norm1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.pool2(x)

        x = self.batch_norm2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.batch_norm3(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = self.pool4(x)
        
        # print("after conv", x.size())
        return x

class Conv_Embedding_atten_pool(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.conv1 = ConvBlock(config.n_encod, 64, kernel_size = 5)
        self.pool1 = AttentionPool(64, pool_size = 2)
        
        self.batch_norm1=nn.BatchNorm1d(64)
        self.conv2 = ConvBlock(64, 256, kernel_size = 5)
        self.pool2 = AttentionPool(256, pool_size = 2)

        self.batch_norm2=nn.BatchNorm1d(256)
        self.conv3 = ConvBlock(256, 600, kernel_size = 5)
        self.pool3 = AttentionPool(600, pool_size = 2)

        self.batch_norm3=nn.BatchNorm1d(600)
        self.conv4= ConvBlock(600, 800, kernel_size = 5)
        self.pool4 = AttentionPool(800, pool_size = 2)

        self.batch_norm4=nn.BatchNorm1d(800)
        self.conv5= ConvBlock(800, 1000, kernel_size = 5)
        self.pool5 = AttentionPool(1000, pool_size = 2)

        self.batch_norm5=nn.BatchNorm1d(1000)
        self.conv6= ConvBlock(1000, 1200, kernel_size = 5)
        self.pool6 = AttentionPool(1200, pool_size = 2)

        self.batch_norm6=nn.BatchNorm1d(1200)
        self.conv7= ConvBlock(1200, config.n_embd, kernel_size = 5)
        self.pool7 = AttentionPool(config.n_embd, pool_size = 2)

    def forward(self, x):

        # print("hello enformer attention pool")
        # print("before conv", x.size())
        x = self.conv1(x)
        # print("before pool", x.size())
        x = self.pool1(x)
        # print("after pool", x.size())
        

        x = self.batch_norm1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.pool2(x)

        x = self.batch_norm2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = self.pool3(x)
        
        x = self.batch_norm3(x)
        x = F.relu(x)
        x = self.conv4(x)
        x = self.pool4(x)

        x = self.batch_norm4(x)
        x = F.relu(x)
        x = self.conv5(x)
        x = self.pool5(x)

        x = self.batch_norm5(x)
        x = F.relu(x)
        x = self.conv6(x)
        x = self.pool6(x)

        x = self.batch_norm6(x)
        x = F.relu(x)
        x = self.conv7(x)
        x = self.pool7(x)
        
        # print("after conv", x.size())

        return x

class Conv_Embedding_enformer_residual_change_pointwise_to_kernel(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("enter cnn residual pointwise+kernel ")
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2

        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]
        
        self.stem = nn.Sequential(
                nn.Conv1d(4, half_dim, 15, padding = 7),
                Residual(ConvBlock(half_dim)),
                AttentionPool(half_dim, pool_size = 2)
            )
            # create conv tower
            
        conv_layers = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in dim_out",dim_in, dim_out)
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size = 5),
                Residual(
                    nn.Sequential(
                        ConvBlock(dim_out, dim_out, 3)
                        )
                    ),
                    AttentionPool(dim_out, pool_size = 2)
                ))
        self.conv_tower = nn.Sequential(*conv_layers)

    def forward(self, x):
        x = self.stem(x)
        # print("pre sonv_tower", x.size())
        x = self.conv_tower(x)
        # print("post sonv_tower", x.size())
        return x

class Conv_Embedding_enformer_residual_for_pointwise(nn.Module):
    def __init__(self, config):
        super().__init__()
        # print("enter cnn residual pointwise ")
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2
        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]

        self.stem = nn.Sequential(
                nn.Conv1d(4, half_dim, 15, padding = 7),
                Residual(ConvBlock(half_dim)),
                AttentionPool(half_dim, pool_size = 2)
            )
            # create conv tower
            
        conv_layers = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            # print("dim_in dim_out",dim_in, dim_out)
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size = 5),
                Residual(ConvBlock(dim_out, dim_out, 1)),
                AttentionPool(dim_out, pool_size = 2)
            ))
        self.conv_tower = nn.Sequential(*conv_layers)


    def forward(self, x):
        x = self.stem(x)
        x = self.conv_tower(x)
        return x

class Conv_Embedding_enformer_residual_resnet_kernel(nn.Module):
    def __init__(self, config):
        super().__init__()
        # print("enter cnn residual pointwise ")
        # r = torch.cuda.memory_reserved(0)
        # print("751 reserved", r)
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2
        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]
        print("self.filter_list", self.filter_list)

        self.stem = nn.Sequential(
                nn.Conv1d(4, half_dim, 15, padding = 7),
                Residual(ConvBlock(half_dim)),
                AttentionPool(half_dim, pool_size = 2),
                # AttentionPool(half_dim, pool_size = 2)
            )
            # create conv tower
            
        # conv_layers = []
        self.conv_tower = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in dim_out",dim_in, dim_out)
            self.conv_tower.append(nn.Sequential(
                Residual_downsample(ConvBlock(dim_in, dim_out, kernel_size = 5), input_channel=dim_in, output_channel=dim_out),
                ConvBlock(dim_out, dim_out, 1),
                AttentionPool(dim_out, pool_size = 2),
                # AttentionPool(dim_out, pool_size = 2)
            ))
        self.conv_tower = nn.Sequential(*self.conv_tower)


    def forward(self, x):
        # r = torch.cuda.memory_reserved(0)
        # print("783 reserved", r)
        x = self.stem(x)
        x = self.conv_tower(x)
        # r = torch.cuda.memory_reserved(0)
        # print("787 reserved", r)
        # print("after cnn size", x.size())
        return x

class Conv_Embedding_enformer_residual_resnet_kernel_pointwise(nn.Module):
    def __init__(self, config):
        super().__init__()
        print("enter cnn residual kernal pointwise ")
        
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2
        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]

        print("num ", num)

        self.stem = nn.Sequential(
                nn.Conv1d(4, half_dim, 15, padding = 7),
                Residual(ConvBlock(half_dim)),
                AttentionPool(half_dim, pool_size = 2)
            )
            # create conv tower
            
        # conv_layers = []
        self.conv_tower = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in dim_out",dim_in, dim_out)
            self.conv_tower.append(nn.Sequential(
                Residual_downsample(nn.Sequential(ConvBlock(dim_in, dim_out, kernel_size = 5), ConvBlock(dim_out, dim_out, 1)), input_channel=dim_in, output_channel=dim_out),
                
                AttentionPool(dim_out, pool_size = 2))
            )
        self.conv_tower = nn.Sequential(*self.conv_tower)


    def forward(self, x):
        # r = torch.cuda.memory_reserved(0)
        # print("783 reserved", r)
        x = self.stem(x)
        x = self.conv_tower(x)
        # r = torch.cuda.memory_reserved(0)
        # print("787 reserved", r)
        return x

class Conv_Embedding_enformer_max_pool(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2
        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]

        self.stem = nn.Sequential(
                nn.Conv1d(4, half_dim, 15, padding = 7),
                Residual(ConvBlock(half_dim)),
                torch.nn.MaxPool1d(2, stride=None, padding=0)
                
            )
            # create conv tower
            
        conv_layers = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in dim_out",dim_in, dim_out)
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size = 5),
                Residual(ConvBlock(dim_out, dim_out, 1)),
                torch.nn.MaxPool1d(2, stride=None, padding=0)
            ))
        self.conv_tower = nn.Sequential(*conv_layers)


    def forward(self, x):
        x = self.stem(x)
        x = self.conv_tower(x)
        return x

class Conv_Embedding_enformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config=config
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2
        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]
        
        if ((config.pretrain_length == 100 or self.config.both_middle_100k) and config.task_type=='pretraining'):
            self.stem = nn.Sequential(
                    nn.Conv1d(4, half_dim, 15, padding = 7),
                    Residual(ConvBlock(half_dim)),
                    # AttentionPool(half_dim, pool_size = 2)
                    # here the commented out
                )
        else:
            self.stem = nn.Sequential(
                    nn.Conv1d(4, half_dim, 15, padding = 7),
                    Residual(ConvBlock(half_dim)),
                    AttentionPool(half_dim, pool_size = 2)
                )
            # create conv tower
            
        conv_layers = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in dim_out",dim_in, dim_out)
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size = 5),
                Residual(ConvBlock(dim_out, dim_out, 1)),
                AttentionPool(dim_out, pool_size = 2)
            ))
        self.conv_tower = nn.Sequential(*conv_layers)

    def forward(self, x):
        # if self.config.pretrain_length ==100:
        #     a,b,c,d = x.size()
        #     x= x.view(a,c,d)
        #     x=x.transpose(1,2)
        x = self.stem(x)
        x = self.conv_tower(x)
        return x


class Conv_Embedding_enformer_no_cut(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config=config
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2
        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]
        
        if ((config.pretrain_length == 100 or self.config.both_middle_100k) and config.task_type=='pretraining'):
            self.stem = nn.Sequential(
                    nn.Conv1d(4, half_dim, 15, padding = 7),
                    Residual(ConvBlock(half_dim)),
                    # AttentionPool(half_dim, pool_size = 2)
                    # here the commented out
                )
        else:
            self.stem = nn.Sequential(
                    nn.Conv1d(4, half_dim, 15, padding = 7),
                    Residual(ConvBlock(half_dim)),
                    AttentionPool(half_dim, pool_size = 2)
                )
            # create conv tower
            
        conv_layers = []
        for dim_in, dim_out in zip(self.filter_list[:-1], self.filter_list[1:]):
            print("dim_in dim_out",dim_in, dim_out)
            conv_layers.append(nn.Sequential(
                ConvBlock(dim_in, dim_out, kernel_size = 5, padding=18),
                Residual(ConvBlock(dim_out, dim_out, 1)),
                AttentionPool(dim_out, pool_size = 2)
            ))
        self.conv_tower = nn.Sequential(*conv_layers)

    def forward(self, x):
        # if self.config.pretrain_length ==100:
        #     a,b,c,d = x.size()
        #     x= x.view(a,c,d)
        #     x=x.transpose(1,2)
        x = self.stem(x)
        x = self.conv_tower(x)
        return x


##########################
# Attention modules 
##########################

class Attention_no_out(nn.Module):
# class Attention_no_out(nn.Sequential):
    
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

        # self.to_out = nn.Linear(dim_value * heads, dim)
        # nn.init.zeros_(self.to_out.weight)
        # nn.init.zeros_(self.to_out.bias)

        # relative positional encoding

        self.num_rel_pos_features = num_rel_pos_features

        self.to_rel_k = nn.Linear(num_rel_pos_features, dim_key * heads, bias = False)
        self.rel_content_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))
        self.rel_pos_bias = nn.Parameter(torch.randn(1, heads, 1, dim_key))

        # dropouts
        
        # print("pos_dropout", pos_dropout)
        # print("dropout", dropout)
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
        return out#self.to_out(out)

# class Attention_Embedding_enformer(nn.Module):
class Attention_Embedding_enformer(nn.Sequential):
    def __init__(self, config):
        super().__init__()
        self.dim= config.enformer_dim
        self.len= 0
        transformer = []
        for _ in range(config.enformer_depth):
            self.len= self.len+1
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    Attention(
                        self.dim,
                        heads = config.enformer_heads,
                        dim_key = config.enformer_attn_dim_key,
                        dim_value = self.dim // config.enformer_heads,
                        dropout = config.enformer_attn_dropout,
                        pos_dropout = config.enformer_pos_dropout,
                        num_rel_pos_features = self.dim // config.enformer_heads
                    ),
                    nn.Dropout(config.enformer_dropout_rate)
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    nn.Linear(self.dim, self.dim * 2),
                    nn.Dropout(config.enformer_dropout_rate),
                    nn.ReLU(),
                    nn.Linear(self.dim * 2, self.dim),
                    nn.Dropout(config.enformer_dropout_rate)
                ))
            ))

        self.transformer = nn.Sequential(*transformer)
    def forward(self, x):
        x = self.transformer(x)
        return x
    # def len(self):
    #     return self.len

# class Attention_Embedding_enformer_no_out(nn.Module):
class Attention_Embedding_enformer_no_out(nn.Sequential):
    
    def __init__(self, config):
        super().__init__()
        self.dim= config.enformer_dim
        transformer = []
        for _ in range(config.enformer_depth):
            
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    Attention_no_out(
                        self.dim,
                        heads = config.enformer_heads,
                        dim_key = config.enformer_attn_dim_key,
                        dim_value = self.dim // config.enformer_heads,
                        dropout = config.enformer_attn_dropout,
                        pos_dropout = config.enformer_pos_dropout,
                        num_rel_pos_features = self.dim // config.enformer_heads
                    ),
                    nn.Dropout(config.enformer_dropout_rate)
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    nn.Linear(self.dim, self.dim * 2),
                    nn.Dropout(config.enformer_dropout_rate),
                    nn.ReLU(),
                    nn.Linear(self.dim * 2, self.dim),
                    nn.Dropout(config.enformer_dropout_rate)
                ))
            ))

        self.transformer = nn.Sequential(*transformer)
    def forward(self, x):
        x = self.transformer(x)
        return x

class Attention_embd_enformer_with_performer_attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim= config.enformer_dim
        transformer = []
        for _ in range(config.enformer_depth):
            
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    Performer_SelfAttention(
                        dim = config.performer_dim,
                        heads = config.performer_heads,
                        causal = False,
                        feature_redraw_interval = config.performer_feature_redraw_interval,
                        dim_head = config.performer_dim//config.performer_heads,
                        nb_features = config.performer_nb_features,
                        dropout = 0,
                        
                    ),
                    nn.Dropout(config.enformer_dropout_rate)
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    nn.Linear(self.dim, self.dim * 2),
                    nn.Dropout(config.enformer_dropout_rate),
                    nn.ReLU(),
                    nn.Linear(self.dim * 2, self.dim),
                    nn.Dropout(config.enformer_dropout_rate)
                ))
            ))

        self.transformer = nn.Sequential(*transformer)
    def forward(self, x):
        x = self.transformer(x)
        return x

class Attention_Embedding_enformer_no_positon_embd(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim= config.enformer_dim
        transformer = []
        for _ in range(config.enformer_depth):
            
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    Attention_no_posisiton_embd(
                        self.dim,
                        heads = config.enformer_heads,
                        dim_key = config.enformer_attn_dim_key,
                        dim_value = self.dim // config.enformer_heads,
                        dropout = config.enformer_attn_dropout,
                        pos_dropout = config.enformer_pos_dropout,
                        num_rel_pos_features = self.dim // config.enformer_heads
                    ),
                    nn.Dropout(config.enformer_dropout_rate)
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    nn.Linear(self.dim, self.dim * 2),
                    nn.Dropout(config.enformer_dropout_rate),
                    nn.ReLU(),
                    nn.Linear(self.dim * 2, self.dim),
                    nn.Dropout(config.enformer_dropout_rate)
                ))
            ))

        self.transformer = nn.Sequential(*transformer)
    def forward(self, x):
        x = self.transformer(x)
        return x

class Position_Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        self.pos_emb= nn.Parameter(torch.zeros(1, config.max_short_seq_len, config.n_embd))
            # print("config.n_embd",config.n_embd)
        #self.tok_emb= nn.Linear(config.n_input_val, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)

    def forward(self, tensor):
        b, seq_len,n_input_val = tensor.size() # t must be sequence length  # I doubt b is the bs

        position_embeddings = self.pos_emb[:,:seq_len,:]
        #tensor= self.tok_emb(tensor)
        # print("tensor.size()", tensor.size())
        # print("position_embeddings.size()", position_embeddings.size())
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
        # print("config.n_embd",config.n_embd)

        # n_intermediate = config.n_intermediate
        n_intermediate = None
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
        # print("before each self attention ", x.size())
        x = x + self.attn(self.ln1(x))
        # print("after each self attention ", x.size())
        x = x + self.mlp(self.ln2(x))
        # print("after each attention mlp", x.size())
        return x

class Attention_Embedding_enformer_no_out_less_linear1(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim= config.enformer_dim
        transformer = []
        for _ in range(config.enformer_depth):
            
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    Attention_no_out(
                        self.dim,
                        heads = config.enformer_heads,
                        dim_key = config.enformer_attn_dim_key,
                        dim_value = self.dim // config.enformer_heads,
                        dropout = config.enformer_attn_dropout,
                        pos_dropout = config.enformer_pos_dropout,
                        num_rel_pos_features = self.dim // config.enformer_heads
                    ),
                    nn.Dropout(config.enformer_dropout_rate)
                )),
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    nn.Linear(self.dim, self.dim),
                    nn.Dropout(config.enformer_dropout_rate),
                    nn.ReLU(),
                    # nn.Linear(self.dim * 2, self.dim),
                    # nn.Dropout(config.enformer_dropout_rate)
                ))
            ))

        self.transformer = nn.Sequential(*transformer)
    def forward(self, x):
        x = self.transformer(x)
        return x

class Attention_Embedding_enformer_no_out_less_linear2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim= config.enformer_dim
        transformer = []
        for _ in range(config.enformer_depth):
            
            transformer.append(nn.Sequential(
                Residual(nn.Sequential(
                    nn.LayerNorm(self.dim),
                    Attention_no_out(
                        self.dim,
                        heads = config.enformer_heads,
                        dim_key = config.enformer_attn_dim_key,
                        dim_value = self.dim // config.enformer_heads,
                        dropout = config.enformer_attn_dropout,
                        pos_dropout = config.enformer_pos_dropout,
                        num_rel_pos_features = self.dim // config.enformer_heads
                    ),
                    nn.Dropout(config.enformer_dropout_rate)
                )),
                # Residual(nn.Sequential(
                #     nn.LayerNorm(self.dim),
                #     nn.Linear(self.dim, self.dim),
                #     nn.Dropout(config.enformer_dropout_rate),
                #     nn.ReLU(),
                #     # nn.Linear(self.dim * 2, self.dim),
                #     # nn.Dropout(config.enformer_dropout_rate)
                # ))
            ))

        self.transformer = nn.Sequential(*transformer)
    def forward(self, x):
        x = self.transformer(x)
        return x


##########################
# Tag modules 
##########################

# class tag(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         self.description_embd = 
        
#     def forward(self, x):
#         return x

##########################
# Resnet modules 
##########################

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv1d:
    """1d convolution"""
    return nn.Conv1d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Residual_downsample(nn.Module):
    def __init__(self, fn, input_channel, output_channel, stride=1):
        super().__init__()
        self.fn = fn
        print("input_channel", input_channel)
        print("output_channel", output_channel)
        # if stride != 1 or input_channel != output_channel:
        # print("hey not the same")
        self.downsample = nn.Sequential(
            conv1x1(input_channel,output_channel, stride),
            # norm_layer(planes * block.expansion)
            nn.BatchNorm1d(output_channel)
        )
        # print("hey not the same")

    def forward(self, x, **kwargs):
        # print("x ",x.size())
        # identity = x
        # identity = 
        # print("identity ", identity.size())

        return self.fn(x, **kwargs) + self.downsample(x)


##########################
# add head
##########################

def add_heads(self, **kwargs):
        self.output_heads = kwargs
        self._heads = nn.ModuleDict(map_values(lambda features: nn.Sequential(
            nn.Linear(self.dim * 2, features),
            nn.Softplus()
        ), kwargs))

##########################
# config
##########################


class BERTConfig:

    def __init__(self, n_input, n_output, seq_len,**kwargs):

        self.n_input = n_input
        self.n_output = n_output
        self.seq_len=seq_len
        for k,v in kwargs.items():
            setattr(self, k ,v)
        self.max_short_seq_len = 2000

        if self.include_mouse==True:
            self.output_heads = dict(human = 5313, mouse= 1643)
        elif self.include_mouse==False:
            self.output_heads = dict(human = 5313) #, mouse= 1643)


class BERT_rewrite(nn.Module):

    def __init__(self, config):
        super().__init__()

        ##########################
        # numbers
        ##########################
        self.config = config
        self.seq_len = config.seq_len
        self.dimension = config.exp_num
        self.exp_num = config.exp_num
        
        
        ##########################
        # conv
        ##########################
        self.dim = config.enformer_dim
        half_dim = self.dim // 2
        twice_dim = self.dim * 2
        num = (config.enformer_num_downsamples - config.enformer_n_cnn_layer_coefficient)
        
        self.filter_list = exponential_linspace_int(half_dim, self.dim, num = num, divisible_by = config.enformer_dim_divisible_by)
        self.filter_list = [half_dim, *self.filter_list]
        # print("self.filter_list",self.filter_list)

        if config.conv_type =='bert': 
            self.acnn = Conv_Embedding(config)
        if config.conv_type =='bert_100k': 
            self.acnn = Conv_Embedding_100k(config)
        elif config.conv_type =='bert_residual_pointwise': 
            self.acnn = Conv_Embedding_residual_pointwise(config)
        elif config.conv_type =='bert_max_pool': 
            self.acnn = Conv_Embedding_max_pool(config)
        elif config.conv_type =='bert_atten_pool': 
            self.acnn = Conv_Embedding_atten_pool(config)
        
        elif config.conv_type =='enformer': 
            self.acnn = Conv_Embedding_enformer(config)
        elif config.conv_type =='enformer_max_pool': 
            self.acnn = Conv_Embedding_enformer_max_pool(config)
        elif config.conv_type =='enformer_residual_change_pointwise_to_kernel': 
            self.acnn = Conv_Embedding_enformer_residual_change_pointwise_to_kernel(config)
        elif config.conv_type =='enformer_residual_for_pointwise': 
            self.acnn = Conv_Embedding_enformer_residual_for_pointwise(config)
        elif config.conv_type =='enformer_residual_resnet_kernel': 
            self.acnn = Conv_Embedding_enformer_residual_resnet_kernel(config)
        elif config.conv_type =='enformer_residual_resnet_kernel_pointwise': 
            self.acnn = Conv_Embedding_enformer_residual_resnet_kernel_pointwise(config)
        elif config.conv_type =='enformer_no_cut': 
            self.acnn = Conv_Embedding_enformer_no_cut(config)
            
        ##########################
        # attention
        ##########################
        if config.attention_type == 'bert':
            print("initialize bert attention")
            self.attention = nn.Sequential(*[Block(config)
                       for _ in range(config.n_attention_layer)])

        elif config.attention_type =='enformer':
            print("initialize enformer attention")
            self.attention = Attention_Embedding_enformer(config)

        elif config.attention_type =='enformer_no_out':
            print("initialize enformer attention no out")
            self.attention = Attention_Embedding_enformer_no_out(config)

        elif config.attention_type =='enformer_performer_attention':
            print("initialize enformer_performer_attention")
            self.attention = Attention_embd_enformer_with_performer_attention(config)

        elif config.attention_type =='enformer_no_position_embd':
            print("initialize enformer_no_position_embd")
            self.attention = Attention_Embedding_enformer_no_positon_embd(config)
        
        elif config.attention_type =='enformer_no_out_less_linear1':
            print("initialize enformer_no_out_less_linear1")
            self.attention = Attention_Embedding_enformer_no_out_less_linear1(config)

        elif config.attention_type =='enformer_no_out_less_linear2':
            print("initialize enformer_no_out_less_linear2")
            self.attention = Attention_Embedding_enformer_no_out_less_linear2(config)


        elif config.attention_type =='performer':
            print("initialize performer attention")
            self.attention = Performer(
                                dim = config.performer_dim,
                                depth = config.performer_depth,
                                heads = config.performer_heads,
                                causal = False,
                                feature_redraw_interval = config.performer_feature_redraw_interval,
                                dim_head = config.performer_dim//config.performer_heads,
                                nb_features = config.performer_nb_features,
                                attn_dropout = 0,
                                ff_mult = config.performer_ff_mult
                                )
        

        self.target_length = config.enformer_target_length
        self.crop_final = TargetLengthCrop(config.enformer_target_length)


        ##########################
        # final pointwise 
        ##########################
        # this only works when the self.enformer_dim = self. n_embd
        print("self.config.final_pointwise",self.config.final_pointwise)
        if self.config.final_pointwise:
            print("final pointwise init")
            self.final_pointwise = nn.Sequential(
                Rearrange('b n d -> b d n'),
                ConvBlock(self.filter_list[-1], twice_dim, 1),
                Rearrange('b d n -> b n d'),
                nn.Dropout(config.enformer_dropout_rate / 8),
                GELU()
            )
            
        
        if self.config.task_type=='basenji': 
            print("basenji")
            if self.config.final_pointwise:
                if self.config.include_mouse==False:
                    if self.config.only_human:
                        if self.config.conv_type=='bert_100k':
                            self.last_layer=nn.Linear(self.dim*2, 2688) # i doubt these two lines are correct, i think this should be 5313 not 2688
                        elif self.config.conv_type=='enformer_no_cut': 
                            self.last_layer=nn.Linear(self.dim*2, 3036) # i doubt these two lines are correct, i think this should be 5313 not 3036
                        elif self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim*2, 5313)
                        print("basenji mouse false")
                    elif self.config.only_mouse:
                        self.last_layer=nn.Linear(self.dim*2, 1643)
                    elif self.config.only_rhesus:
                        self.last_layer=nn.Linear(self.dim*2, 1643)
                elif self.config.include_mouse==True:
                    if self.config.crop_7:
                        self.last_layer = nn.ModuleDict({
                        'human': nn.Linear(self.dim*2, 680064),
                        'mouse': nn.Linear(self.dim*2, 210304)
                        })
                        print("basenji mouse crop 7")
                    else:
                        self.last_layer = nn.ModuleDict({
                        'human': nn.Linear(self.dim*2, 5313),
                        'mouse': nn.Linear(self.dim*2, 1643)
                        })
                        print("basenji mouse true")

            else:
                if self.config.include_mouse==False:
                    if self.config.only_human:
                        if self.config.conv_type=='bert_100k':
                            self.last_layer=nn.Linear(self.config.n_embd, 2688)
                        elif self.config.conv_type=='enformer_no_cut' :
                            self.last_layer=nn.Linear(self.dim, 3036)
                        elif self.config.conv_type=='enformer' :
                            self.last_layer=nn.Linear(self.dim, 5313)
                        # print("basenji mouse false")
                        # self.last_layer=nn.Linear(self.dim, self.exp_num)
                        # print("basenji mouse false")
                    elif self.config.only_mouse:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 1643)
                    elif self.config.only_mouse_new:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 13)
                    elif self.config.only_mouse_12:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 11)
                    elif self.config.only_rhesus:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 12)
                    elif self.config.only_mole_rat:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 1)
                    elif self.config.only_cattle:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 13)
                    elif self.config.only_pig:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 13)
                    elif self.config.only_chicken:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 31)
                    elif self.config.only_dog:
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 30)
                    elif self.config.only_mouse_h3k27ac or self.config.only_mouse_h3k27me3 or self.config.only_rhesus_h3k27ac or self.config.only_rhesus_h3k27me3 or self.config.only_chicken_h3k27ac or self.config.only_chicken_h3k27me3 :
                        if self.config.conv_type=='enformer':
                            self.last_layer=nn.Linear(self.dim, 1)
                    
                elif self.config.include_mouse==True:
                    if self.config.conv_type=='bert_100k':
                        self.last_layer = nn.ModuleDict({
                        'human': nn.Linear(self.dim, 5313),
                        'mouse': nn.Linear(self.dim, 1643)
                        })
                        print("basenji mouse true no final pointwise")
                    elif self.config.conv_type=='enformer_no_cut':
                        
                        self.last_layer = nn.ModuleDict({
                        'human': nn.Linear(self.dim, 3036),
                        'mouse':  nn.Sequential(
                            TargetLengthCrop(1484),
                            nn.Linear(self.dim, 992))
                        })
                    elif self.config.conv_type=='enformer':

                        if self.config.crop_7:
                            self.last_layer = nn.ModuleDict({
                            'human': nn.Linear(self.dim*2, 680064),
                            'mouse': nn.Linear(self.dim*2, 210304)
                            })
                            print("basenji mouse crop 7")
                        else: 
                            print("enter two module ")
                            self.last_layer = nn.ModuleDict({
                            'human': nn.Linear(self.dim, 5313),
                            'mouse':  nn.Sequential(
                                # TargetLengthCrop(1484),
                                nn.Linear(self.dim, 1643))
                            })
                    

        elif self.config.task_type=='pretraining':
            if self.config.pretrain_length==100 or self.config.both_middle_100k:
                if self.config.final_pointwise:
                    self.last_layer=nn.Linear(self.dim*2, 4*219)
                else:
                    if self.config.conv_type=='bert' or self.config.conv_type=='bert_100k':
                        self.last_layer=nn.Linear(self.config.n_embd, 4*100)
                        # print("didn;t i define it here?")
                    elif self.config.conv_type=='enformer' or self.config.conv_type=='enformer_no_out':
                        # print("self.dim", self.dim)
                        self.last_layer=nn.Linear(self.dim,260)
            
            elif self.config.pretrain_length==196:
                if self.config.final_pointwise:
                    self.last_layer=nn.Linear(self.dim*2, 4*219)
                else:
                    if self.config.conv_type=='bert' or self.config.conv_type=='bert_100k':
                        # self.last_layer=nn.Linear(self.config.n_embd, 4*219)
                        self.last_layer=nn.Linear(self.config.n_embd, 512)
                        if self.config.pretrain_middle_896 and self.config.task_type=='pretraining':
                            print("intended linear layer init")
                            self.last_layer=nn.Linear(self.config.n_embd, 4)
                        if self.config.pretrain_middle_1536 and self.config.task_type=='pretraining':
                            print("intended linear layer init")
                            self.last_layer=nn.Linear(self.config.n_embd, 4)
                        if self.crop_7:
                            self.last_layer=nn.Linear(self.config.n_embd, 512)
                    elif self.config.conv_type=='enformer' or self.config.conv_type=='enformer_no_out':
                        # self.last_layer=nn.Linear(self.dim, 4*219)
                        self.last_layer=nn.Linear(self.dim, 512)
                        if self.config.pretrain_middle_1536 and self.config.task_type=='pretraining':
                            self.last_layer=nn.Linear(self.dim, 4)
                        if self.config.crop_7:
                            self.last_layer=nn.Linear(self.dim, 512)
        
        elif self.config.task_type=='rhesus_caudate_nucleus':
            if self.config.conv_type=='bert' or self.config.conv_type=='bert_100k':
                # self.last_layer=nn.Linear(self.config.n_embd, 4*219)
                self.last_layer=nn.Linear(self.config.n_embd, 1)
            elif self.config.conv_type=='enformer' or self.config.conv_type=='enformer_no_out':
                self.last_layer=nn.Linear(self.dim, 1)
        elif self.config.task_type=='rhesus_12':
            if self.config.conv_type=='bert' or self.config.conv_type=='bert_100k':
                # self.last_layer=nn.Linear(self.config.n_embd, 4*219)
                self.last_layer=nn.Linear(self.config.n_embd, 12)
            elif self.config.conv_type=='enformer' or self.config.conv_type=='enformer_no_out':
                self.last_layer=nn.Linear(self.dim, 12)

        ##########################
        # others
        ##########################
        if self.config.softplus: 
            self.softplus = nn.Softplus()
        
        if self.config.token_embd: 
            self.encod = nn.Embedding(config.n_encod,config.n_encod)
        
        if self.config.posi_embd: 
            self.aembd = Position_Embeddings(config)

        if self.config.mid_norm:
            self.norm = nn.LayerNorm(config.n_embd)
        

        print("")
        print("Parameter Report")
        
        conv_params = cparam(self.acnn)
        attention_params = cparam(self.attention)

        
        print("Conv params:", conv_params)
        print("Attention params:", attention_params)
        # print("Positional Embedding params:", posemb_params)
        print("Total Params:", conv_params+attention_params)
        

    def get_features(self, x):
        
        # print("pre-view", x.size())
        if self.config.task_type =='pretraining':
            b,_,d = x.size()
            x= x.view(b,d)
        # print("post-view", x.size())

        ##########################
        # one hot 
        ##########################
        if self.config.conv_type=='enformer' or self.config.conv_type=='enformer_no_cut':
            if isinstance(x, list):
                # print("before everything ", x.size())
                x = str_to_one_hot(x)
                # print("str x.requires_grad",x.requires_grad)
                # print("after one hot ", x.size())

            elif x.dtype == torch.long:
                x = seq_indices_to_one_hot(x)
                # print("indice x.requires_grad",x.requires_grad)
        
        
        ##########################
        # token embd
        ##########################
        if self.config.token_embd:
            # print("before encod", x.size())
            x = self.encod(x)
            # print("after encod", x.size())
            
        ##########################
        # conv 
        ##########################
        # x = x.transpose(1, 2)
        # print("pre cnn", x.size())
        if self.config.conv_type =='enformer' or self.config.conv_type=='enformer_no_cut':
            x = rearrange(x, 'b n d -> b d n')
        
        x = self.acnn(x)
        # if x.requires_grad: 
        #     x.requires_grad=False
        # print("after cnn x.requires_grad",x.requires_grad)
        # print("middle post cnn", x.size())
        if self.config.conv_type =='enformer' or self.config.conv_type=='enformer_no_cut':
            x = rearrange(x, 'b d n -> b n d')

        # print("post cnn", x.size())
        _, l, _ = x.size()
        # print("pre extract", x.size())
        if l>1771:
            x = utils.extract_center(x, 1771)

        if self.config.conv_type=='enformer' and l>1536:
            x = utils.extract_center(x, 1536)
        # print("post extract", x.size())

        ##########################
        # position embd
        ##########################
        if self.config.posi_embd and (not self.config.attention_type=='enformer'):
            # print("before position embd", x.size())
            x = self.aembd(x)
            # print("after position embd", x.size())


        ##########################
        # attention
        ##########################
        # print("before attention", x.size())
        if self.config.use_checkpointing:
            # x = checkpoint_sequential(self.attention, self.config.enformer_depth, x)
            # print("use check pointing")
            x = checkpoint_sequential(self.attention, len(self.attention), x)
            
        else:
            
            x = self.attention(x)
            # print("after attention x.requires_grad",x.requires_grad)
            # if x.requires_grad:
            #     x.requires_grad=False
            # print("after attention x.requires_grad",x.requires_grad)
        # print("after attention", x.size())
        
        ##########################
        # norm
        ##########################
        if self.config.mid_norm:
            # print("before mid norm", x.size())
            x = self.norm(x)
            # print("after mid norm", x.size())
            
        
        ##########################
        # extract center
        ##########################
        # x = utils.extract_center(x, self.config.target_len)
        # print("before crop final", x.size())

        # if not ((self.config.pretrain_length==100 and self.config.task_type=='pretraining') or self.config.both_middle_100k):
        #     x = self.crop_final(x)
        # print("before crop final", x.size())
        

        if (self.config.task_type=='basenji' or self.config.task_type=='rhesus_caudate_nucleus'or self.config.task_type=='rhesus_12')and (not self.config.no_cut):
            x = self.crop_final(x)
        
        
        
        # print("after crop final", x.size())
        ##########################
        # final pointwise
        ##########################
        if self.config.final_pointwise:
            x = self.final_pointwise(x)
        
        return x

    def forward(self, x, organism, target=None):
        x = self.get_features(x)
        if self.config.task_type=='basenji':
            if self.config.include_mouse:
                if self.config.crop_7:
                    x = utils.extract_center(x, 7)
                x = self.last_layer[organism](x)
                
                if self.config.crop_7:
                    b,_,_ = x.size()
                    if organism =='human':
                        x = x.view(b, 896, 5313)
                    elif organism =='mouse':
                        x = x.view(b, 896, 1643)
                    
            elif not self.config.include_mouse:
                x = self.last_layer(x)
        
        if self.config.task_type=='pretraining':
            if self.config.pretrain_length==196 and not self.config.both_middle_100k:
                
                if self.config.pretrain_middle_896 and self.config.task_type=='pretraining':
                    
                    if self.config.crop_7:
                        x = utils.extract_center(x, 7)
                        
                    else:
                        x = utils.extract_center(x, 896)
                    
                    x = self.last_layer(x)
                    
                    b, len, k = x.size()
                    x = x.view(b,896,4)
                    
                elif self.config.pretrain_middle_1536 and self.config.task_type=='pretraining':                   
                    x = self.last_layer(x)
                    
                else: 
                    x = self.last_layer(x)
                    b, len, k = x.size()
                    
                    x = x.view(b,196608,4)

                # print("after view",x.size())
            elif self.config.pretrain_length==100 or self.config.both_middle_100k:
                x = self.last_layer(x)
                b, len, k = x.size()
                if self.config.conv_type=='enformer':
                    x=x.view(b,99840,4)
                else:
                    x=x.view(b,100000,4)
                
        if self.config.task_type=='rhesus_caudate_nucleus' or self.config.task_type=='rhesus_12':
            
            x = self.last_layer(x)
            
        if self.config.task_type=='basenji' and self.config.conv_type=='bert_100k':
            b, _, _ = x.size()
            
            x=x.view(b,896,5313)
            
        if self.config.task_type=='basenji' and self.config.conv_type=='enformer_no_cut' and not self.config.include_mouse:
            b, _, _ = x.size()
            x=x.view(b,896,5313)
            
        if self.config.task_type=='basenji' and self.config.conv_type=='enformer_no_cut' and self.config.include_mouse:
            b, _, _ = x.size()
            
            if organism =='human':
                x= x.view(b,896,5313)# NEED DIFFERENT LINEAR LAYER AS WELL 
            elif organism =='mouse':
                x= x.view(b,896,1643)
            
        if self.config.softplus and (self.config.task_type=='basenji' or self.config.task_type=='rhesus_caudate_nucleus' or self.config.task_type=='rhesus_12'): 
            
            # y = self.softplus(x)
            # print("before softplus", x)
            # print("equal",torch.equal(y, x))
            x = self.softplus(x)
            # print("after softplus", x)
        
        # if exists(target):
        #     assert exists(organism), 'head must be passed in if one were to calculate loss directly with targets'
        #     return_corr_coef=False
        #     if return_corr_coef:
        #         return pearson_corr_coef(x, target)

        #     return poisson_loss(x, target)
        if exists(target):
            returndict = {}
            
            returndict['correlation_coefficient'] = pearson_corr_coef(x,target)
            returndict['poisson_loss'] = poisson_loss(x,target)
            # print("returndict",returndict)
            return returndict

        # print("final ", x.size())
        return x


    def get_save_dict(self, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        return {
            config_key: self.config,
            state_dict_key: self.state_dict()
        }

    def save_to_checkpoint(self, checkpoint_path, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        torch.save(self.get_save_dict(config_key, state_dict_key), checkpoint_path)




