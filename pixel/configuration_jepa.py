from transformers import PretrainedConfig


class PixelJEPAConfig(PretrainedConfig):
    """Configuration for tokenizer-free JEPA pretraining over RGB byte triplets."""

    model_type = "pixel_jepa"

    def __init__(
        self,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=1024,
        predictor_layers=2,
        max_position_embeddings=1024,
        mask_ratio=0.5,
        ema_decay=0.996,
        dropout=0.0,
        layer_norm_eps=1e-5,
        initializer_range=0.02,
        **kwargs,
    ):
        if hidden_size <= 0 or hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be positive and divisible by num_attention_heads")
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be between 0 and 1")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if num_hidden_layers < 1 or predictor_layers < 1:
            raise ValueError("encoder and predictor must each have at least one layer")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.predictor_layers = predictor_layers
        self.max_position_embeddings = max_position_embeddings
        self.mask_ratio = mask_ratio
        self.ema_decay = ema_decay
        self.dropout = dropout
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        super().__init__(**kwargs)
