import io

import pytest
import torch

from pixel.data import PixelDataCollator, TextDataset


def test_dataset_windows_and_padding():
    dataset = TextDataset(io.StringIO("A" * 100), block_size=8, stride=4)
    assert len(dataset) > 0
    row = dataset[0]
    assert row["pixel_values"].shape == (8, 3)
    assert torch.equal(row["pixel_values"], row["labels"])


def test_dataset_rejects_too_short_input():
    with pytest.raises(ValueError):
        TextDataset("abc", block_size=8)


def test_collator():
    dataset = TextDataset("abcdef" * 10, block_size=4)
    batch = PixelDataCollator()([dataset[0], dataset[1]])
    assert batch["pixel_values"].shape == (2, 4, 3)
