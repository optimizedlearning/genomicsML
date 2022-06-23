from transformers import PretrainedConfig

class EnformerConfig_adjust(PretrainedConfig):
    model_type = "enformer"

    def __init__(
        self,
        dim = 1536,
        depth = 11,
        heads = 8,
        output_heads = dict(human = 5313, mouse= 1643),
        target_length = 896,
        attn_dim_key = 64,
        dropout_rate = 0.4,
        attn_dropout = 0.05,
        pos_dropout = 0.01,
        use_checkpointing = False,
        use_convnext = False,
        num_downsamples = 7,    # genetic sequence is downsampled 2 ** 7 == 128x in default Enformer - can be changed for higher resolution
        dim_divisible_by = 128,

        no_batch_norm=False,
        no_residual=False,
        change_attention_pool_to_max_pool = False, 
        change_relative_positional_encod_to_normal = False,
        

        **kwargs,
    ):
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.output_heads = output_heads
        self.target_length = target_length
        self.attn_dim_key = attn_dim_key
        self.dropout_rate = dropout_rate
        self.attn_dropout = attn_dropout
        self.pos_dropout = pos_dropout
        self.use_checkpointing = use_checkpointing
        self.num_downsamples = num_downsamples
        self.dim_divisible_by = dim_divisible_by



        self.no_batch_norm= no_batch_norm
        self.no_residual = no_residual
        self.change_attention_pool_to_max_pool = change_attention_pool_to_max_pool
        self.change_relative_positional_encod_to_normal = change_relative_positional_encod_to_normal
        
        
        super().__init__(**kwargs)