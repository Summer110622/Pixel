import io

import pytest
import torch

from pixel.data import PixelDataCollator, TextDataset


@pytest.mark.parametrize("size", [4, 5, 6, 7, 11, 12, 13, 14, 15, 21, 22, 33, 34, 129])
def test_default_windows_score_every_target_byte_exactly_once(size):
    # The real NUL is a valid byte, including when it falls at the end.
    raw = bytes(i % 80 for i in range(size - 1)) + b"\x00"
    ds = TextDataset(io.StringIO(raw.decode()), block_size=4)
    observed = []
    for row in ds:
        x, labels = row["pixel_values"], row["labels"]
        assert x.shape == labels.shape == (4, 3)
        assert labels.dtype == torch.long
        assert torch.equal(labels[labels != -100], x[labels != -100].long())
        assert torch.all(x[labels == -100] == 0)
        targets = labels[1:].flatten()
        targets = targets[targets != -100].tolist()
        assert targets, "A window may never have zero shifted targets"
        observed.extend(targets)
    assert bytes(observed) == raw[3:]


def test_padding_and_exact_nll_denominator_for_short_corpus():
    labels = TextDataset("abcdef", block_size=256)[0]["labels"][1:]
    assert labels.numel() == 765
    assert labels[labels != -100].tolist() == list(b"def")


def test_stride_and_drop_partial_window():
    raw = io.StringIO("abcdefghijklmnopqrstuvwxy")  # 25 bytes
    ds = TextDataset(raw, block_size=4, stride=2)
    assert len(ds) == 4
    assert ds[len(ds) - 1]["labels"][1:].flatten().tolist() == [118, 119, 120, 121, -100, -100, -100, -100, -100]
    ds = TextDataset(io.StringIO(raw.getvalue()), block_size=4, stride=2, pad_final=False)
    assert len(ds) == 3
    with pytest.raises(IndexError):
        ds[3]
    with pytest.raises(ValueError, match="complete window"):
        TextDataset("abcde", block_size=2, pad_final=False)
    with pytest.raises(ValueError, match="boundary targets"):
        TextDataset("abcdef", block_size=2, stride=2)


def test_file_source_and_long_literal(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_bytes(b"AB\r\nCD")
    assert TextDataset(path, block_size=2)[0]["labels"].flatten().tolist() == list(b"AB\r\nCD")
    assert len(TextDataset("A" * 4096, block_size=4)) > 1
    with pytest.raises(FileNotFoundError):
        TextDataset(tmp_path / "missing.txt")


def test_dataset_rejects_too_short_input():
    with pytest.raises(ValueError, match="four UTF-8 bytes"):
        TextDataset("abc", block_size=8)


def test_collator_preserves_masks_and_checks_shapes():
    dataset = TextDataset("abcdefghijklm", block_size=4)
    rows = [dataset[0], dataset[1]]
    collate = PixelDataCollator()
    batch = collate(rows)
    assert batch["pixel_values"].shape == batch["labels"].shape == (2, 4, 3)
    assert batch["labels"][1, 1:].flatten().tolist() == [109] + [-100] * 8
    with pytest.raises(ValueError, match="same keys"):
        collate([rows[0], {"pixel_values": rows[1]["pixel_values"]}])
    with pytest.raises(ValueError, match="same shape"):
        collate([rows[0], dict(rows[1], labels=torch.zeros(2, 3))])


def test_multibyte_text_crosses_windows_without_changing_utf8():
    text = "猫です。🍓から。" + chr(0)
    ds = TextDataset(text, block_size=3)
    observed = []
    for row in ds:
        y = row["labels"][1:].flatten()
        observed.extend(y[y != -100].tolist())
    assert bytes(observed) == text.encode("utf-8")[3:]
