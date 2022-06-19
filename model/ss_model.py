import math
import logging
import sys
import torch
import torch.nn as nn
import numpy as np
from torch.nn import functional as F
from model.helpers import cparam
import model.fftconv as fftconv
from model.residual import alternating_residual
from einops import repeat, rearrange


class SSModelConfig:
    n_encode = 5
    k_size = 4
    stride = 3
    n_conv = 1
    n_embed = 1024
    n_model = 1024    # this and n_state may need some refactoring (possibly in tandem with SimpleState in fftconv.py eventually).
                      # given that we initialize frequencies using random distribution rather than the deterministic hippo initialization,
                      # it's not so obvious that n_state > 1 (or 2 for bidirectional) is particularly useful.
                      # This is basically just making a factorized linear map from to n_embed to a n_model * n_state dimensional vector by factorizing
                      # through n_model dimensional vector first.
    n_state = 256
    n_layer = 6
    activation = 'gelu'
    ss_real_init = 0.01

    pos_embed_length = 65536

    target_len = 896

    head_init = 'kaimeng'

    output_size = None # should eventually be either 5313 for human of 1643 for mouse

    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k, v)

def activation(config):
    if config.activation == 'gelu':
        return F.gelu
    if config.activation == 'relu':
        return F.relu
    if config.activation == 'softmax':
        return lambda x: F.softmax(x, dim=-1)

    raise ValueError(f'unrecognized activation: {config.activation}')

def activation_layer(config):
    if config.activation == 'gelu':
        return nn.GELU()
    if config.activation == 'relu':
        return nn.ReLU()
    if config.activation == 'softmax':
        return nn.Softmax(dim=-1)

    raise ValueError(f'unrecognized activation: {config.activation}')



class Block(nn.Module):

    def __init__(self, config, direction):
        super().__init__()

        self.config = config

        self.norm1 = nn.LayerNorm(config.n_embed)
        self.fc1 = nn.Linear(config.n_embed, config.n_model)
        self.activation = activation(config)

        self.ss = fftconv.SimpleState(config.n_model,
                                      config.n_state,
                                      real_init=-np.abs(config.ss_real_init),
                                      transposed=False,
                                      do_output_state=False,
                                      direction=direction)

        self.fc2 = nn.Linear(config.n_model, config.n_embed)

    def forward(self, x):
        '''
        args:
            x: [B L H] tensor
        output another [B L H] tensor
        '''
        x = self.norm1(x)       # [B L H]
        x = self.fc1(x)         # [B L S]
        x = self.activation(x)  # [B L S]
        x, _ = self.ss(x)       # [B L S], ignore final state

        x = self.fc2(x)         # [B L H]

        return x   


def extract_center(x, target_len):
    '''
    extracts the middle seq_len of a sequence.
    '''

    B, L, H = x.size()

    excess_size = target_len - L
    start = max(0, excess_size // 2)
    end = start + target_len

    answer = x[:, start:end, :]

    assert answer.size()[1] == target_len, f"error in extract center, target_len: {target_len}, input shape: {x.size()}, but returned shape {answer.size()}"

    return answer

class PositionEmbed(nn.Module):
    '''
    implements position embedding using learnable sinusoidals.
    This is similar to the original BERT fixed position embeddings, but allows for learnability.
    The advantage over non-sinusoidal based is that we can generate position embeddings for
    arbitary input lengths.
    Of course, the positions will be periodic, but the sinusoidal embedding makes the periodicity somewhat natural seeming.
    '''


    def __init__(self, config):
        super().__init__()
        self.config = config

        # should we try a smarter initialization here?
        frequencies = torch.randn(config.n_embed, config.pos_embed_length, 2)

        self.frequencies = nn.Parameter(frequencies)

    def forward(self, x):
        B, L, H = x.size()

        embeddings = torch.fft.irfft(torch.view_as_complex(self.frequencies)) # [2H K]
        embeddings = embeddings.transpose(0, 1) # [K, H]

        K, _ = embeddings.size()

        num_repeat = 1+ (L-1) // K  # ceiling (L/K)
        embeddings = repeat(embeddings, 'k h ->(repeat k) h', repeat = num_repeat) # [>=L, H]

        return x + embeddings[:L, :]




class SSModel(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        assert self.config.n_embed % 2 == 0


        first_conv = nn.Conv1d(in_channels=config.n_encode, out_channels=config.n_embed, kernel_size=config.k_size, stride=config.stride)
        conv_tower = [first_conv]
        for _ in range(config.n_conv - 1):
            conv_tower.append(activation_layer(config))
            conv_tower.append(nn.Conv1d(in_channels=config.n_embed, out_channels=config.n_embed, kernel_size=config.k_size, stride=config.stride))

        self.cnn_embed = nn.Sequential(*conv_tower)

        self.residual_input_1 = nn.Linear(config.n_embed, config.n_embed)
        self.residual_input_2 = nn.Linear(config.n_embed, config.n_embed)

        # unclear if position embeddings are really needed - unlike transformers, state-space models are not permutation invariant.
        if config.pos_embed_length <= 0:
            self.pos_embed = lambda x: x
        else:
            self.pos_embed = PositionEmbed(config)

        self.layers = []
        for layer_num in range(config.n_layer):
            if layer_num % 2 == 0:
                direction = 'forward'
            else:
                direction = 'backward'
            layer = Block(config=config, direction=direction)
            self.register_module(f'layer_{layer_num}', layer)
            self.layers.append(layer)


        # self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_blocks)])

        self.pre_mlp_norm = nn.LayerNorm(2 * config.n_embed)

        self.final_mlp = nn.Sequential(
                nn.Linear(2*config.n_embed, config.n_embed),
                activation_layer(config),
                nn.Linear(config.n_embed, config.n_embed)
                )
        self.final_norm = nn.LayerNorm(config.n_embed)

        final_linear = nn.Linear(config.n_embed, config.output_size)
        if config.head_init == 'zero':
            nn.init.constant_(final_linear.weight, 0.0)
            nn.init.constant_(final_linear.bias, 0.0)

        self.head = nn.Sequential(final_linear, nn.Softplus())


    def get_features(self, idx):

        x = F.one_hot(idx, self.config.n_encode).float() # [B L] (long) -> [B L C] (float)

        x = x.transpose(-2, -1) # [B L C] -> [B C L]

        B, C, L = x.size()

        x = self.cnn_embed(x)  # [B C L] -> [B H L]

        x = x.transpose(-2, -1) # [B H L] -> [B L H]

        # let's try position after cnn - maybe the cnn is extacting some sequence motifs or something that would get messed up otherwise idk.

        x = self.pos_embed(x)  # [B L H]

        # TODO: maybe make these splits directly in the alternating_residual and avoid
        # explicit rearrangements? Might allow for better memory locality in large batch scenarios.
        x1 = self.residual_input_1(x) # [B L H]
        x2 = self.residual_input_2(x) # [B L H]

        # a sequence of "reversible" residual layers that have a kind of alternating butter-fly like structure.
        # These are a variant of the residual connection that have some fascinating properties.
        # Among them: the total derivative of the output with respect to the input always has
        # determinant exactly 1! This seems like a really cool fact, although tbh I'm not sure
        # if it actually means anything.
        # As implemented in residual.py, they are also more memory efficient
        # because they do not require storing all the layer outputs during the forward pass
        # in order to compute the backward pass. Instead, some tricky algebra allows us to do the
        # backward pass using only the last layer output. This reduces space by a factor of O(n_layer)
        # which could be significant. The catch is that the backward pass is a constant factor
        # slower (factor may be e.g. maybe 2, I'm not sure. In theory Im pretty sure it's no more than 3, but
        # theory and practice for this sort of thing can diverge).
        x1, x2 = alternating_residual(x1, x2, self.layers) # [B L H], [B L H]

        x = rearrange([x1, x2], 'two B L H -> B L (two H)')

        x = self.pre_mlp_norm(x) # [B L 2H]

        x = self.final_mlp(x) # [B L 2H] -> [B L H]

        x = self.final_norm(x) # [B L H]

        return x



    def forward(self, idx):

        x = self.get_features(idx)

        x = extract_center(x, self.config.target_len)

        logits = self.head(x)

        return logits








