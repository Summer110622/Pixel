from pathlib import Path

import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """Non-overlapping fixed-length RGB windows over a UTF-8 byte stream."""

    def __init__(self, source, block_size=256, stride=None, pad_final=True):
        if block_size < 2:
            raise ValueError("block_size must be >= 2 to form next-pixel targets")
        if stride is None:
            stride = block_size
        if stride < 1 or stride > block_size:
            raise ValueError("stride must be in [1, block_size]")
        if isinstance(source, (str, Path)):
            path = Path(source)
            text = path.read_text(encoding="utf-8") if path.is_file() else str(source)
        elif hasattr(source, "read"):
            text = source.read()
        else:
            text = str(source)
        raw = text.encode("utf-8")
        if len(raw) < 6:
            raise ValueError("Need at least six UTF-8 bytes")
        raw += b"\x00" * ((-len(raw)) % 3)
        self.data = torch.tensor(list(raw), dtype=torch.uint8)
        self.block_size = int(block_size)
        self.stride = int(stride)
        self.pad_final = bool(pad_final)
        total_pixels = len(raw) // 3
        if self.pad_final:
            # Include one final partially-filled window, but never windows
            # containing only padding.
            self.count = max(1, (max(total_pixels - block_size, 0) + stride - 1) // stride + 1)
        else:
            self.count = max(0, (total_pixels - block_size) // stride + 1)
        if self.count == 0:
            raise ValueError("Corpus is shorter than block_size and pad_final=False")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if index < 0 or index >= self.count:
            raise IndexError(index)
        start = index * self.stride * 3
        length = self.block_size * 3
        chunk = self.data[start:start + length]
        if len(chunk) < length:
            if not self.pad_final:
                raise IndexError(index)
            chunk = torch.cat((chunk, torch.zeros(length - len(chunk), dtype=torch.uint8)))
        pixels = chunk.view(self.block_size, 3)
        return {"pixel_values": pixels.float(), "labels": pixels.float().clone()}


class PixelDataCollator:
    def __call__(self, rows):
        if not rows:
            raise ValueError("Cannot collate an empty batch")
        keys = rows[0].keys()
        if any(row.keys() != rows[0].keys() for row in rows):
            raise ValueError("All dataset rows must have identical keys")
        return {key: torch.stack([row[key] for row in rows]) for key in keys}
