from torch.nn import functional as F
from torch import nn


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
