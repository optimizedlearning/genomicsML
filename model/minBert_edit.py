"""
BERT model.
Based on https://github.com/karpathy/minGPT, modified with reference to https://github.com/google-research/bert

- the initial stem consists of a combination of token encoding and a positional encoding
- the meat of it is a uniform sequence of Transformer blocks
    - each Transformer is a sequential combination of a 1-hidden-layer MLP block and a self-attention block
    - all blocks feed into a central residual pathway similar to resnets
- the final decoder is a linear projection into a vanilla Softmax classifier
"""

import math
import logging
import sys
sys.path.append('path_to_venv/lib/python3.8/site-packages')

import torch
import torch.nn as nn
from torch.nn import functional as F
from minBert.clipreduction import clipreduction

logger = logging.getLogger(__name__)


STATE_DICT_KEY_DEFAULT="state_dict"
CONFIG_KEY_DEFAULT="config"


class BERTConfig:
    """ base GPT config, params common to all GPT versions """
    embd_pdrop = 0.1
    resid_pdrop = 0.1
    attn_pdrop = 0.1
    use_z_residuals = False

    
    n_attention_layer = 12
    n_cnn_layer = 5
    n_head = 8 #12

    n_embd_prev = 728 #768 
    n_embd = 688
   
    n_intermediate = None # will default to 4*n_embd
    initializer_range = 0.02

    def __init__(self, vocab_size, block_size, **kwargs):
        self.vocab_size = vocab_size
        self.block_size = block_size
        for k, v in kwargs.items():
            setattr(self, k, v)


class BERTsmallConfig(BERTConfig):
    """ small BERT like network roughly 125M params """
    pass


class SelfAttention(nn.Module):
    """
    A vanilla multi-head masked self-attention layer with a projection at the end.
    I believe I could have just used torch.nn.MultiheadAttention but their documentation
    is all but absent and code ugly so I don't trust it, rolling my own here.
    """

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

    def forward(self, x, layer_past=None):
        B, T, C = x.size()

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(x).view(B, T, self.n_head, C //
                             self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = self.query(x).view(B, T, self.n_head, C //
                               self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = self.value(x).view(B, T, self.n_head, C //
                               self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        # bi-directional self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        # re-assemble all head outputs side by side
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.resid_drop(self.proj(y))
        return y


class Block(nn.Module):
    """ an unassuming Transformer block """

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = SelfAttention(config)
        
        n_intermediate = config.n_intermediate
        if n_intermediate is None:
            n_intermediate = 4 *config.n_embd

        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, n_intermediate),
            nn.GELU(),
            nn.Linear(n_intermediate, config.n_embd),
            nn.Dropout(config.resid_pdrop),
        )

        self.use_z_residuals = config.use_z_residuals

        if config.use_z_residuals:
            self.z_attn = nn.Parameter(torch.zeros(1))
            self.z_mlp = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        if self.use_z_residuals:
            x = x + self.attn(self.ln1(x)) - clipreduction(self.z_attn, 0.0, 1.0) * x.detach()
            x = x + self.mlp(self.ln2(x)) - clipreduction(self.z_mlp, 0.0, 1.0) * x.detach()
        else:
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
        return x


class pre_Attention_CNN(nn.Module):
    """ an unassuming CNN block """

    def __init__(self, config):
        super().__init__()
        
        self.cnn1 = nn.Conv1d(in_channels=100, out_channels=32, kernel_size=3, stride=1) # ???
        self.cnn2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        self.cnn3 = nn.Conv1d(in_channels=64, out_channels=32, kernel_size=3, stride=1)
        self.cnn4 = nn.Conv1d(in_channels=32, out_channels=100, kernel_size=3, stride=1)


        
    def forward(self, x):
        
        print("pre-cnn1 ", x.size() )
        x = self.cnn1(x)
        print("pre-cnn2 ", x.size() )
        x = self.cnn2(x)
        x = self.cnn3(x)
        x = self.cnn4(x)
        return x

class BERT(nn.Module):
    """ a BERT language model, with a context size of block_size """


    def restore(self, checkpoint_path, key=STATE_DICT_KEY_DEFAULT):
        checkpoint = torch.load(checkpoint_path)
        if key is not None:
            checkpoint = checkpoint[key]
        self.load_state_dict(checkpoint)

    def restore_config_from_loaded_checkpoint(checkpoint, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        config = checkpoint[config_key]
        state_dict = checkpoint[state_dict_key]
        model = BERT(config)
        model.load_state_dict(state_dict)
        return model


    def restore_config_from_checkpoint(checkpoint_path, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        checkpoint = torch.load(checkpoint_path)
        return BERT.restore_config_from_loaded_checkpoint(checkpoint, config_key, state_dict_key)

    def recover_config(self):
        config = self.config
        config.vocab_size = self.tok_emb.vocab_size
        config.n_embd = self.tok_emb.embedding_dim
        config.block_size = self.block_size
        config.embd_pdrop = self.drop.p
        config.n_attention_layer = len(self.blocks)
        # no obvious way to recover config.initializer_range, but this is not important
        # because we do need to initialize anything anymore.

        return config

    def get_save_dict(self, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        return {
            config_key: self.config,
            state_dict_key: self.state_dict()
        }

    def save_to_checkpoint(self, checkpoint_path, config_key=CONFIG_KEY_DEFAULT, state_dict_key=STATE_DICT_KEY_DEFAULT):
        torch.save(self.get_save_dict(config_key, state_dict_key), checkpoint_path)


    def __init__(self, config):
        super().__init__()

        # be careful some models may not load properly without the correct config
        self.config = config

        # input embedding stem
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd_prev)

        self.pos_emb = nn.Parameter(torch.zeros(
            1, config.block_size, config.n_embd_prev))
        self.drop = nn.Dropout(config.embd_pdrop)
        # transformer
        self.blocks = nn.Sequential(*[Block(config)
                                      for _ in range(config.n_attention_layer)])


        self.pre_Attention_CNN = nn.Sequential(*[pre_Attention_CNN(config)
                                      for _ in range(config.n_cnn_layer)])
        # decoder head
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size-1, bias=True)

        self.block_size = config.block_size
        self.apply(self._get_init_weights_fn(config))

        logger.info("number of parameters: %e", sum(p.numel()
                                                    for p in self.parameters()))

    def _get_init_weights_fn(self, config):
        def _init_weights(module):
            if isinstance(module, (nn.Linear, nn.Embedding)):
                module.weight.data.normal_(mean=0.0, std=config.initializer_range)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
        return _init_weights

    def get_block_size(self):
        return self.block_size

    def get_features(self, idx):
        _, t = idx.size()
        assert t <= self.block_size, "Cannot forward, model block size is exhausted: {}, of {}".format(t, self.block_size)

        # forward the BERT model
        # each index maps to a (learnable) vector
        token_embeddings = self.tok_emb(idx)
        # each position maps to a (learnable) vector
        position_embeddings = self.pos_emb[:, :t, :]
        x = self.drop(token_embeddings + position_embeddings)
        print("size after pos embedding ", x.size())
        x = self.pre_Attention_CNN(x)
        print("size after CNN ", x.size())
        x = self.blocks(x)
        print("size after attention blocks ", x.size())
        x = self.ln_f(x)
        print("final feature size ", x.size())
        return x
    
    def forward(self, idx, targets=None, mask=None):
        x = self.get_features(idx)
        logits = self.head(x)

        # if we are given some desired targets also calculate the loss
        loss = None
        accuracy = None
        if targets is not None:
            _, predictions = torch.max(logits.view(-1, logits.size(-1)), 1)
            total = torch.sum(targets.view(-1) != -100)
            correct = (predictions == targets.view(-1)).sum()
            accuracy = correct/(total+0.0000001)

            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1))
            loss = (loss * mask).mean()

        return logits, loss, accuracy

    def configure_optimizers(self, train_config):
        """
        This long function is unfortunately doing something very simple and is being very defensive:
        We are separating out all parameters of the model into two buckets: those that will experience
        weight decay for regularization and those that won't (biases, and layernorm/embedding weights).
        We are then returning the PyTorch optimizer object.
        """

        # separate out all parameters to those that will and won't experience regularizing weight decay
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, )
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn # full param name

                if pn.endswith('bias'):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    no_decay.add(fpn)
                    # print("ok....",m)
                elif not pn.endswith('weight'):
                    no_decay.add(fpn)
                # :
                    # print('wtf is this: ', fpn)
                    # if pn.endswith('z_attn'):
                    #     print(m)
                    # print(isinstance(m, torch.nn.LayerNorm))
                    # print(isinstance(m, torch.nn.Linear))
                    # print(m)

        # special case the position embedding parameter in the root GPT module as not decayed
        no_decay.add('pos_emb')

        # print("decay: ", str(decay))
        # print("no decay: ", str(no_decay))

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters()}

        
        # print("named params: ", str(param_dict.keys()))

        inter_params = decay & no_decay
        union_params = decay | no_decay
        # print(param_dict.keys())
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params), )
        assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                    % (str(param_dict.keys() - union_params), )

        # create the pytorch optimizer object
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": train_config.weight_decay},
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        optimizer = torch.optim.AdamW(optim_groups, lr=train_config.learning_rate, betas=train_config.betas)
        return optimizer
