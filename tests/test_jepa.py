import torch

from pixel import PixelJEPAConfig, PixelJEPAForPreTraining


def make_model():
    config = PixelJEPAConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
        intermediate_size=64, predictor_layers=1, max_position_embeddings=8,
        mask_ratio=0.5,
    )
    return PixelJEPAForPreTraining(config)


def test_jepa_forward_and_backward():
    model = make_model()
    pixels = torch.randint(0, 256, (2, 8, 3)).float()
    out = model(pixel_values=pixels)
    assert out.loss.ndim == 0
    assert out.predictions.shape == (2, 8, 32)
    assert out.targets.shape == (2, 8, 32)
    assert out.mask.shape == (2, 8)
    out.loss.backward()
    assert model.input_projection.weight.grad is not None
    assert all(p.grad is None for p in model.target_encoder.parameters())


def test_target_encoder_ema_update():
    model = make_model()
    before = next(model.target_encoder.parameters()).detach().clone()
    with torch.no_grad():
        next(model.context_encoder.parameters()).add_(1.0)
    model.update_target_encoder(decay=0.5)
    after = next(model.target_encoder.parameters()).detach()
    assert torch.allclose(after, before + 0.5)


def test_mask_validation():
    model = make_model()
    pixels = torch.zeros(2, 8, 3)
    bad_mask = torch.ones(2, 8, dtype=torch.bool)
    try:
        model(pixel_values=pixels, mask=bad_mask)
    except ValueError:
        pass
    else:
        raise AssertionError("all-masked rows must be rejected")
