import errno
import os
from operator import index as as_index
from pathlib import Path

import torch
from torch.utils.data import Dataset


def _utf8_bytes(source):
    """A PathLike always names a file. A string may also be literal text."""
    if isinstance(source, str):
        path = Path(source)
        try:
            is_file = path.is_file()
        except OSError as exc:
            if exc.errno not in (errno.ENAMETOOLONG, errno.EINVAL, errno.ENOTDIR):
                raise
            is_file = False
        if not is_file:
            return bytearray(source, "utf-8")
        source = path
    if isinstance(source, os.PathLike):
        raw = bytearray()
        # Disable newline translation to preserve the original UTF-8 bytes.
        with Path(source).open(encoding="utf-8", newline="") as stream:
            for text in iter(lambda: stream.read(1024 * 1024), ""):
                raw.extend(text.encode("utf-8"))
        return raw
    if hasattr(source, "read"):
        text = source.read()
        if isinstance(text, str):
            return bytearray(text, "utf-8")
    raise TypeError("source must be UTF-8 text, a file path, or a text stream")


class TextDataset(Dataset):
    """RGB windows. The default one-pixel overlap scores each target byte once.

    Shorter strides intentionally score some targets more than once. With
    pad_final=False, only complete windows of block_size * 3 bytes are used.
    """

    def __init__(self, source, block_size=256, stride=None, pad_final=True):
        self.block_size = as_index(block_size)
        if self.block_size < 2:
            raise ValueError("block_size must be >= 2 to form next-pixel targets")
        self.stride = self.block_size - 1 if stride is None else as_index(stride)
        if not 1 <= self.stride < self.block_size:
            raise ValueError("stride must be in [1, block_size - 1] to preserve boundary targets")
        self.pad_final = bool(pad_final)

        raw = _utf8_bytes(source)
        if len(raw) < 4:
            raise ValueError("Need at least four UTF-8 bytes (one context pixel and a target byte)")
        self.data = torch.frombuffer(raw, dtype=torch.uint8)
        if self.pad_final:
            pixels = (len(raw) + 2) // 3
            extra = max(0, pixels - self.block_size)
            self.count = 1 + (extra + self.stride - 1) // self.stride
        else:
            self.count = 1 + (len(raw) // 3 - self.block_size) // self.stride
            if self.count < 1:
                raise ValueError("Corpus is shorter than a complete window and pad_final=False")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if index < 0 or index >= self.count:
            raise IndexError(index)
        start = index * self.stride * 3
        length = self.block_size * 3
        chunk = self.data[start:start + length]
        size = chunk.numel()
        if size == length:
            pixels = chunk.float()
            labels = chunk.long()
        else:
            # Keep genuine NULs; validity is determined by byte position.
            pixels = torch.zeros(length, dtype=torch.float32)
            labels = torch.full((length,), -100, dtype=torch.long)
            pixels[:size] = chunk
            labels[:size] = chunk
        return {"pixel_values": pixels.view(-1, 3), "labels": labels.view(-1, 3)}


class PixelDataCollator:
    def __call__(self, rows):
        if not rows:
            raise ValueError("Cannot collate an empty batch")
        keys = rows[0].keys()
        if "pixel_values" not in keys or any(row.keys() != keys for row in rows):
            raise ValueError("All rows must have pixel_values and the same keys")
        shape = rows[0]["pixel_values"].shape
        if len(shape) != 2 or shape[-1] != 3:
            raise ValueError("pixel_values must have shape [sequence, 3]")
        for row in rows:
            if row["pixel_values"].shape != shape or ("labels" in keys and row["labels"].shape != shape):
                raise ValueError("All pixel and label tensors must have the same shape")
        return {key: torch.stack([row[key] for row in rows]) for key in keys}
