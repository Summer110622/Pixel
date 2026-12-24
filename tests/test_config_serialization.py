"""Regression checks for configuration scalar normalization and serialization."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM


def small_config(**overrides):
    options = dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                   intermediate_size=32, max_position_embeddings=8)
    options.update(overrides)
    return PixelConfig(**options)


def test_integral_config_round_trip(tmp_path):
    cfg = small_config(hidden_size=np.int64(16), num_hidden_layers=np.uint32(1),
                       num_attention_heads=np.int32(2), intermediate_size=np.uint64(32),
                       max_position_embeddings=np.int64(8), channels=np.int32(3))
    cfg.save_pretrained(tmp_path)
    loaded = PixelConfig.from_pretrained(tmp_path)
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                "intermediate_size", "max_position_embeddings", "channels"):
        assert type(getattr(cfg, key)) is int
        assert type(getattr(loaded, key)) is int
        assert getattr(loaded, key) == getattr(cfg, key)


def test_real_config_round_trip(tmp_path):
    cfg = small_config(layer_norm_eps=Fraction(1, 100000),
                       initializer_range=np.float32(0.02))
    cfg.save_pretrained(tmp_path)
    loaded = PixelConfig.from_pretrained(tmp_path)
    for key in ("layer_norm_eps", "initializer_range"):
        assert type(getattr(cfg, key)) is float
        assert type(getattr(loaded, key)) is float
        assert getattr(loaded, key) == getattr(cfg, key)


@pytest.mark.parametrize("field", ["hidden_dropout", "attention_dropout"])
@pytest.mark.parametrize("value", [0, 0.0, 0.5, np.float32(0.1),
                                  np.float64(0.2), Fraction(1, 5),
                                  np.nextafter(1.0, 0.0)])
def test_dropout_valid_scalar_round_trip(tmp_path, field, value):
    cfg = small_config(**{field: value})
    assert type(getattr(cfg, field)) is float
    cfg.save_pretrained(tmp_path)
    loaded = PixelConfig.from_pretrained(tmp_path)
    assert type(getattr(loaded, field)) is float
    assert getattr(loaded, field) == float(value)


@pytest.mark.parametrize("field", ["hidden_dropout", "attention_dropout"])
@pytest.mark.parametrize("value", [False, True, np.bool_(False), np.bool_(True),
                                  torch.tensor(0.1), torch.tensor(False), "0.1", None,
                                  -0.01, 1.0, 1.01, float("nan"), float("inf"),
                                  float("-inf"), 1+0j])
def test_dropout_rejects_invalid_scalars(field, value):
    with pytest.raises(ValueError, match=field):
        small_config(**{field: value})


def test_model_save_load_with_normalized_config(tmp_path):
    cfg = small_config(hidden_size=np.int64(16),
                       layer_norm_eps=Fraction(1, 100000),
                       initializer_range=np.float32(0.02),
                       hidden_dropout=np.float32(0.1),
                       attention_dropout=Fraction(1, 5))
    torch.manual_seed(7)
    model = PixelForCausalLM(cfg).eval()
    pixels = torch.randint(0, 256, (1, 4, 3))
    with torch.no_grad():
        before = model(pixel_values=pixels).logits
    model.save_pretrained(tmp_path)
    reloaded = PixelForCausalLM.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        after = reloaded(pixel_values=pixels).logits
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    assert type(reloaded.config.hidden_size) is int
    for key in ("layer_norm_eps", "initializer_range", "hidden_dropout", "attention_dropout"):
        assert type(getattr(reloaded.config, key)) is float
        assert getattr(reloaded.config, key) == getattr(cfg, key)
