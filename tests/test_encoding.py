import pytest
import torch

from pixel.encoding import decode_pixels, encode_text


@pytest.mark.parametrize("text", ["", "Pixel", "こんにちは", "🌈", "Pixel: こんにちは 🌈"])
def test_utf8_roundtrip(text):
    pixels = encode_text(text)
    assert pixels.dtype == torch.uint8
    assert pixels.ndim == 2 and pixels.shape[-1] == 3
    assert decode_pixels(pixels, trim_padding=True) == text


def test_invalid_shape_is_rejected():
    with pytest.raises(ValueError):
        decode_pixels(torch.zeros(2, 4))


def test_out_of_range_is_rejected():
    with pytest.raises(ValueError):
        decode_pixels(torch.tensor([[0, 256, 0]]))
