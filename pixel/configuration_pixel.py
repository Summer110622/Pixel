import math
from numbers import Integral, Real

import torch

from transformers import PretrainedConfig


class PixelConfig(PretrainedConfig):
    model_type = "pixel"

    def __init__(
        self,
        hidden_size=384,
        num_hidden_layers=6,
        num_attention_heads=6,
        intermediate_size=1536,
        max_position_embeddings=1024,
        channels=3,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        initializer_range=0.02,
        layer_norm_eps=1e-5,
        use_cache=False,
        attention_bias=False,
        **kwargs,
    ):
        def integer(value, name):
            # Only real integral scalar objects (including NumPy integer scalars).
            # Tensor scalars and bool-like objects are not configuration dimensions.
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer, not bool or a tensor")
            return int(value)

        def finite_real(value, name, lower):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a real number")
            try:
                value = float(value)
            except (OverflowError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite real number") from exc
            if not math.isfinite(value) or not lower <= value <= torch.finfo(torch.float32).max:
                raise ValueError(f"{name} must be finite and in [{lower}, float32 max]")
            return value

        hidden_size = integer(hidden_size, "hidden_size")
        num_hidden_layers = integer(num_hidden_layers, "num_hidden_layers")
        num_attention_heads = integer(num_attention_heads, "num_attention_heads")
        intermediate_size = integer(intermediate_size, "intermediate_size")
        max_position_embeddings = integer(max_position_embeddings, "max_position_embeddings")
        channels = integer(channels, "channels")
        layer_norm_eps = finite_real(layer_norm_eps, "layer_norm_eps", torch.finfo(torch.float32).tiny)
        # A zero initializer std is a valid deliberate constant initialization.
        initializer_range = finite_real(initializer_range, "initializer_range", 0.0)
        if channels != 3:
            raise ValueError("Pixel uses exactly three RGB channels")
        if hidden_size <= 0 or num_hidden_layers <= 0 or num_attention_heads <= 0:
            raise ValueError("Model dimensions must be positive")
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if intermediate_size <= 0 or max_position_embeddings <= 0:
            raise ValueError("intermediate_size and max_position_embeddings must be positive")
        hidden_dropout = finite_real(hidden_dropout, "hidden_dropout", 0.0)
        attention_dropout = finite_real(attention_dropout, "attention_dropout", 0.0)
        if hidden_dropout >= 1.0:
            raise ValueError("hidden_dropout must be in [0, 1)")
        if attention_dropout >= 1.0:
            raise ValueError("attention_dropout must be in [0, 1)")
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.channels = channels
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.use_cache = use_cache
        # Pre-SDPA MultiheadAttention checkpoints have trained QKV/output biases.
        self.attention_bias = attention_bias
        super().__init__(**kwargs)
