from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.benchmark_conditional_rgb import evaluate, generator_nll


class KnownRGB(nn.Module):
    """Binary-valued context and targets in a 256-value channel vocabulary."""
    def __init__(self):
        super().__init__()
        self.condition_r = nn.Embedding(256, 1)
        self.condition_g = nn.Embedding(256, 1)
        self.channel_heads = nn.ModuleList(nn.Linear(1, 256, bias=False) for _ in range(3))
        with torch.no_grad():
            for emb in (self.condition_r, self.condition_g):
                emb.weight.copy_(torch.arange(256).view(-1, 1))
            for head in self.channel_heads:
                head.weight.zero_()
                head.weight[1] = 1.

    def _hidden(self, x):
        return x[..., :1].float() * 0


def test_reference_gathers_observed_conditional_channels():
    import math
    model = KnownRGB()
    context = torch.zeros((1, 1, 3))
    target = torch.tensor([[[1, 1, 1]]])
    expected = sum(math.log(255 + math.exp(v)) - v for v in (0, 1, 2))
    assert generator_nll(model, context, target) == pytest.approx(expected, abs=1e-10)


def test_benchmark_rejects_unaligned_model():
    model = KnownRGB()
    model.forward = lambda **kw: SimpleNamespace(loss=torch.tensor(0.0))
    with pytest.raises(RuntimeError, match="Loss/chain-rule mismatch"):
        evaluate(model, torch.ones((2, 4, 3), dtype=torch.uint8))
