from torch.nn import functional as F
from torch import nn
import torch
from einops import rearrange


def extract_center(x, target_len):
    '''
    extracts the middle seq_len of a sequence.
    '''

    B, L, H = x.size()
    # print("util B, L, H ", B, L, H )

    excess_size =  L - target_len # target_len - L

    start = max(0, excess_size // 2)
    end = start + target_len

    answer = x[:, start:end, :]

    assert answer.size()[1] == target_len, f"error in extract center, target_len: {target_len}, input shape: {x.size()}, but returned shape {answer.size()}"
    
    return answer


def calculate_norm(parameters, norm_type: float = 2.0):
                        
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    # max_norm = float(max_norm)
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    
    total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]), norm_type)
    return total_norm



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


class TileSelfAttention(nn.Module):
    def __init__(self, tile_size, embed_dim, num_heads, padding_constant=0, padding_mode='right', *attn_args, **attn_kwargs):
        
        self.attention = nn.MultiHeadAttention(embed_dim, num_heads, *attn_args, **attn_kwargs)

        self.tile_size = tile_size
        self.padding_constant = padding_constant
        self.padding_mode = padding_mode


    def forward(self, x):
        '''
        x is [B L C]
        we break x along the L dimension into L/tile_size [B tile_size, C] 
        chunks, do attention on each chunk, then reassemble.
        '''

        B, L, C = x.size()

        f = lambda x: self.attention(x, x, x)

        x, left, right  = tile1d(x, f, tile_size=self.tile_size, dim=1,
            padding_constant=self.padding_constant, padding_mode=self.padding_mode)

        # remove padding
        x = x[:, left:left+L, :]

        return x




class AttentionPool(nn.Module):
    def __init__(self, tile_size, embed_dim, dim=-1, padding_constant=0, padding_mode='truncate-center'):
        '''
        attention pooling along dimension dim

        if the input is shaped for a conv layer: [B C L], then dim should be -1 or 2
        if the input is shaped for an attention layer: [B L C], then dim should be -2 or 1
        '''
        self.tile_size = tile_size
        self.embed_dim = embed_dim
        self.padding_constant = padding_constant
        self.padding_mode = padding_mode
        self.dim = dim
        
        self.get_scores = nn.Linear(embed_dim, 1)

    def forward(self, x):
        '''
        x is [B L C] if dim=1 or -2 and [B C L] if dim=-1 or 2
        '''

        x = x.transpose(self.dim, 1) 

        # x is now [B L C]
        
        def f(x):
            '''
            x is B L C
            '''
            scores = self.get_scores(x) # [B L 1]
            scores = F.softmax(scores, dim=2) # [B L 1]

            return x * scores # [B L C] * [B L 1] -> [B L C]

        pool, *_ = tile1d(x, f, self.tile_size, dim=1, padding_constant=self.padding_constant, padding_mode=self.padding_mode)
        return pool



def tile1d(x, f, tile_size, dim=-1, padding_constant=0, padding_mode='center'):
    '''
    given an input x of shape [B, ..., L] and a function f that takes inputs of
    shape [B, ..., tile_size], we break x into L/tile_size inputs of shape
    [B, ..., tile_size], apply f to each of them, and then concatenate the output
    along the last dimension. We also assume that f treats the first dimension
    as a batch dimension. Note that the shape of the output may not
    be the same as the shape of the input if f does not return an output
    of the same shape as the input. This property is useful for making pooling layers.

    Note that the "dim" argument allows the "L" dimension to not be at the end:
    the input can have shape [B,... L, ...] instead.

    If tile_size does not divide L, then x will be padded or truncated to be divisible.
    padding_mode can be set to 'center', 'left', 'right', 'truncate-center', 'truncate-left' or 'truncate-right'.
    Depending on the value of padding_mode, the input x will either be padded or truncated
    at the left or right positions, or padded or truncated equally at both ends.
    If we are padding x, then x will be padded with padding_constant.

    Examples:
    
    to implement a max_pooling operation:
    def f(x):
        # x is [..., K] in shape
        m,_ = torch.max(x, dim=-1, keepdim=True) # shape is [..., 1]
        return m

    p, *_ = tilde1d(x, f, 10), p is now is now a 1d max-pool of size 10 (*_ stores padding info - see return type below)

    to implement a tiled self-attention:

    attention_layer = Attention() # some kind of attention module.
    tilde1d(x, attention_layer, 10) will now apply attention_layer to every consecutive group of 10 tokens.


    arguments:
    x: Tensor of shape [B, ..., L]
    f: function (or nn.Module etc) such that f(x) returns a Tensor.
    dim: which dimension to treat as the "L" dimension to break and reassemble along.
    padding_constant: number or Tensor
    padding_mode: string, whether to pad or how to pattern the padding. Must be one of
        'truncate', 'center', 'left', 'right'

    
    returns
        the output of the operation, and left, right
        where left and right are the amount of padding/truncation applied to each side.

    '''

    assert padding_mode in [
        'truncate-center',
        'truncate-left',
        'truncate-right',
        'center',
        'left',
        'right'], f"unrecognized padding mode: {padding_mode}"

    x = x.transpose(dim, -1) # put the tiling dimension last.

    *_, L = x.size()

    remainder = L % tile_size

    left = right = 0
    if 'truncate' in padding_mode:
        if 'center' in padding_mode:
            left = remainder // 2
        if 'left' in padding_mode:
            left = remainder
        if 'right' in padding_mode:
            left = 0
        
        right = L - left
        x = x[..., left:right]
    else:
        to_pad = (tile_size - remainder) % tile_size
        if 'center' in padding_mode:
            left = to_pad // 2
        if 'left' in padding_mode:
            left = to_pad
        if 'right' in padding_mode:
            left = 0

        right = to_pad - left
        x = F.pad(x, (left, right), 'constant', padding_constant)

    *_, L = x.size()
    assert L % tile_size == 0

    num_tiles = L // tile_size

    # break into tiles, fold tile index dimension (n) into the batch dimension
    # we assume that the function f acts independently for each batch.
    x = rearrange(x, 'b ... (n t) -> (b n) ... t', n=num_tiles)

    # put the tiling dimension back where it was initially before applying
    # the function f
    x = x.transpose(dim, -1)
    x = f(x)
    # go back to the end to reassemble
    x = x.transpose(dim, -1)

    # reassemble the tiles
    x = rearrange(x, '(b n) ... t -> b ... (n t)', n=num_tiles)

    x = x.transpose(dim, -1)

    return x, left, right




            

def test_tile():

    B = 3
    C = 2
    L = 4

    tile_size = 2

    x = torch.randn((B, L, C))

    def f(x):
        return torch.max(x, dim=1, keepdim=True)[0]

    x_maxpool = F.max_pool1d(x.transpose(1,2), tile_size).transpose(1,2)
    x_tile = tile1d(x, f, tile_size, dim=-2)

    assert torch.allclose(x_maxpool, x_tile)



if __name__ == '__main__':
    test_tile()
    print("all good!")