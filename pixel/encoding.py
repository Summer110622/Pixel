import torch


class Text2PixelColor:
    """Losslessly pack UTF-8 bytes into RGB triplets with explicit zero padding."""

    def __call__(self, text: str):
        if not isinstance(text, str):
            raise TypeError("text must be str")
        raw = text.encode("utf-8")
        raw += b"\x00" * ((-len(raw)) % 3)
        if not raw:
            return torch.empty((0, 3), dtype=torch.uint8)
        return torch.tensor(list(raw), dtype=torch.uint8).view(-1, 3)


class PixelColor2Text:
    def __call__(self, pixels, trim_padding=False, errors="strict"):
        x = torch.as_tensor(pixels).detach().cpu()
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError("Decode one sample at a time")
            x = x[0]
        if x.ndim != 2 or x.shape[-1] != 3:
            raise ValueError("Expected [sequence, 3]")
        if x.numel() and (torch.any(x < 0) or torch.any(x > 255)):
            raise ValueError("Pixel channels must be in [0, 255]")
        raw = bytes(x.round().to(torch.uint8).reshape(-1).tolist())
        if trim_padding:
            raw = raw.rstrip(b"\x00")
        return raw.decode("utf-8", errors=errors)


encode_text = Text2PixelColor()
decode_pixels = PixelColor2Text()
