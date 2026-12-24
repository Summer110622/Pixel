"""Regression cases for the 2026-12-24 adversarial audit."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset, register_auto_classes
from pixel.data import PixelDataCollator
from pixel.legacy import _is_local_legacy
from pixel.trainer import training_args


def tiny(**kwargs):
    config = dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                  intermediate_size=32, max_position_embeddings=8)
    config.update(kwargs)
    return PixelForCausalLM(PixelConfig(**config))


def test_literal_never_opens_existing_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("corpus.txt").write_text("unrelated synthetic secret", encoding="utf-8")
    assert bytes(TextDataset("corpus.txt").data.tolist()) == b"corpus.txt"
    assert bytes(TextDataset(Path("corpus.txt")).data.tolist()) == b"unrelated synthetic secret"
    assert bytes(TextDataset.from_file("corpus.txt").data.tolist()) == b"unrelated synthetic secret"


@pytest.mark.parametrize("kwargs", [
    {"hidden_size": True}, {"num_hidden_layers": True}, {"num_attention_heads": True},
    {"intermediate_size": False}, {"max_position_embeddings": True},
    {"hidden_size": 0}, {"num_hidden_layers": -1}, {"num_attention_heads": 0},
    {"hidden_size": 17, "num_attention_heads": 2}, {"intermediate_size": 0},
    {"max_position_embeddings": -1}, {"channels": 4}, {"hidden_dropout": 1.0},
    {"attention_dropout": -0.1}, {"layer_norm_eps": -1}, {"layer_norm_eps": float("nan")},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        PixelConfig(**kwargs)


@pytest.mark.parametrize("options", [
    (-1, .8, 2), (1, .8, -1), (True, .8, 2), (1, .8, True),
    (1, 0., 2), (1, float("inf"), 2), (1, float("nan"), 2), (1, 5e-324, 2),
])
@pytest.mark.parametrize("text_mode", [False, True])
def test_bad_generation_options(options, text_mode):
    model = tiny()
    settings = dict(zip(("max_new_pixels", "temperature", "top_k"), options))
    with pytest.raises(ValueError):
        if text_mode:
            model.generate_text("abc", **settings)
        else:
            model.generate_pixels(torch.zeros(1, 3, 3), **settings)


def test_sampling_temperature_and_top_k_original_ids():
    # Top indices are deliberately not 0/1. Use vectorized independent rows,
    # fixed seeds, wide non-flaky statistical tolerance for 8192 draws.
    logits = torch.full((8192, 256), -20.)
    logits[:, 197] = 2.
    logits[:, 73] = 1.
    logits[:, 99] = .8
    torch.manual_seed(71)
    a = PixelForCausalLM._sample(logits, 1., 2, True)
    torch.manual_seed(71)
    b = PixelForCausalLM._sample(logits, .25, 2, True)
    assert set(a.tolist()) == {197, 73}
    assert set(b.tolist()) == {197, 73}
    for values, temp in ((a, 1.), (b, .25)):
        expected = 1 / (1 + math.exp(-1 / temp))
        assert abs((values == 197).float().mean().item() - expected) < .025
    assert PixelForCausalLM._sample(logits[:4], 1., 1, True).tolist() == [197] * 4


def test_sampling_without_top_k():
    logits = torch.tensor([[0., 1., 2.]]).expand(8192, -1)
    torch.manual_seed(81)
    draws = PixelForCausalLM._sample(logits, .75, 0, True)
    actual = torch.bincount(draws, minlength=3).float() / len(draws)
    torch.testing.assert_close(actual, (logits[0] / .75).softmax(0), atol=.025, rtol=0)


def test_generation_long_context_and_dropout():
    torch.manual_seed(103)
    model = tiny(max_position_embeddings=4, hidden_dropout=.5, attention_dropout=.5).train()
    # Deliberately preserve a mixed train/eval state.
    model.blocks[0].norm1.eval()
    modes = [m.training for m in model.modules()]
    x = torch.randint(0, 256, (1, 6, 3))
    a = model.generate_pixels(x, max_new_pixels=20, do_sample=False)
    b = model.generate_pixels(x, max_new_pixels=20, do_sample=False)
    assert a.shape == (1, 26, 3)
    assert torch.equal(a[:, :6], x)
    assert torch.equal(a, b)
    assert [m.training for m in model.modules()] == modes
    model.eval()
    with torch.no_grad():
        # Direct attention dropout guard: test logits, not only argmax outputs.
        p = model(x[:, -4:]).logits
        q = model(x[:, -4:]).logits
    torch.testing.assert_close(p, q, rtol=0, atol=0)


@pytest.mark.parametrize("contents", ["{", "{}", "[]", '{"weight_map":[]}', '{"weight_map":{}}',
                                      '{"weight_map":{"x":42}}'])
def test_invalid_checkpoint_index(tmp_path, contents):
    (tmp_path / "model.safetensors.index.json").write_text(contents)
    with pytest.raises(ValueError, match="checkpoint index"):
        _is_local_legacy(tmp_path, {})


def test_empty_collator():
    with pytest.raises(ValueError, match="empty"):
        PixelDataCollator()([])


def test_registered_remote_code(tmp_path):
    import json
    register_auto_classes()
    tiny().save_pretrained(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["auto_map"]["AutoConfig"].endswith("PixelConfig")
    assert config["auto_map"]["AutoModelForCausalLM"].endswith("PixelForCausalLM")
    for name in ("configuration_pixel.py", "modeling_pixel.py", "legacy.py"):
        assert (tmp_path / name).is_file()


def _cli(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "examples" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generate_cli_greedy_flag(monkeypatch):
    mod = _cli("generate")
    calls = []
    class FakeModel:
        def to(self, device): return self
        def generate_text(self, prompt, **kwargs):
            calls.append(kwargs)
            return prompt
    monkeypatch.setattr(mod.PixelForCausalLM, "from_pretrained", lambda *a: FakeModel())
    for flags in ([], ["--greedy"]):
        monkeypatch.setattr(sys, "argv", ["generate", "--model", "unused", *flags])
        mod.main()
    assert [c["do_sample"] for c in calls] == [True, False]


def test_train_cli_stride_flag(monkeypatch, tmp_path):
    mod = _cli("train")
    path = tmp_path / "data.txt"
    path.write_text("abcdefghijklmnopqrstuvwxyz" * 2)
    rows = []
    class FakeTrainer:
        def __init__(self, **kwargs):
            rows.append(len(kwargs["train_dataset"]))
            self.state = type("State", (), {"global_step": 0})()
        def train(self): pass
        def save_model(self, path): pass
    monkeypatch.setattr(mod, "PixelTrainer", FakeTrainer)
    for stride in (1, 3):
        monkeypatch.setattr(sys, "argv", ["train", "--cpu", "--text", str(path), "--output_dir",
                            str(tmp_path / "out"), "--block_size", "4", "--stride", str(stride),
                            "--hidden_size", "16", "--layers", "1", "--heads", "2"])
        mod.main()
    assert rows == [15, 6]


def test_exact_byte_metric_independent_of_batch_size(tmp_path):
    from pixel import score_bytes
    torch.manual_seed(37)
    model = tiny().train()
    # A high-contrast tail ensures that unequal scored counts matter.
    ds = TextDataset("a" * 45 + "z" * 13, block_size=8)
    with torch.no_grad():
        for h in model.channel_heads:
            h.weight.zero_()
            h.bias.zero_()
            h.bias[ord("a")] = 5.
    model.eval()
    nll = 0.
    total = 0
    with torch.no_grad():
        for row in ds:
            x, y = row["pixel_values"][None], row["labels"][None]
            logits = model(x, labels=y).logits[:, :-1].double()
            nll += F.cross_entropy(logits.reshape(-1, 256), y[:, 1:].reshape(-1),
                                   ignore_index=-100, reduction="sum").item()
            total += int((y[:, 1:] != -100).sum())
    model.train()
    assert total == 55
    for batch in (1, 2, 3, 4):
        loader = torch.utils.data.DataLoader(ds, batch_size=batch, collate_fn=PixelDataCollator())
        result = score_bytes(model, loader)
        assert result["scored_bytes"] == total
        assert result["byte_nll"] == pytest.approx(nll/total, abs=1e-6)
        assert result["bits_per_byte"] == pytest.approx(nll/total/math.log(2), abs=1e-6)
        assert model.training
    with pytest.raises(ValueError, match="scored"):
        score_bytes(model, [])
    pytest.importorskip("accelerate")
    trainer = PixelTrainer(model=model, args=training_args(str(tmp_path / "out"), use_cpu=True,
        per_device_eval_batch_size=2, dataloader_pin_memory=False), eval_dataset=ds)
    exact = trainer.evaluate_bytes()
    assert exact["scored_bytes"] == total
    assert exact["byte_nll"] == pytest.approx(nll/total, abs=1e-6)
