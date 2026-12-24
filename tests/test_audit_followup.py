"""Adversarial follow-up: fail visibly on ambiguous input and guard eval contracts."""
import io
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset, score_bytes
from pixel.data import PixelDataCollator
from pixel.legacy import _is_local_legacy
from pixel.trainer import training_args


def model(**kwargs):
    options = dict(hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
                   intermediate_size=32, max_position_embeddings=8)
    options.update(kwargs)
    return PixelForCausalLM(PixelConfig(**options))


def test_implicit_string_warns_and_never_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("data.txt").write_text("private synthetic sentinel", encoding="utf-8")
    # Existing file names must not be silently trained or read.
    with pytest.warns(FutureWarning, match="from_file"):
        implicit = TextDataset("data.txt", block_size=2)
    assert bytes(implicit.data.tolist()) == b"data.txt"
    assert bytes(TextDataset.from_file("data.txt", block_size=2).data.tolist()) == b"private synthetic sentinel"


def test_explicit_text_no_file_probe_or_warning(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected filesystem probe")
    import os
    text = "data.txt\r\n猫\0"
    with monkeypatch.context() as scoped:
        scoped.setattr(Path, "is_file", forbidden)
        scoped.setattr(Path, "exists", forbidden)
        scoped.setattr(os.path, "exists", forbidden)
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            ds = TextDataset.from_text(text, block_size=4)
        with pytest.warns(FutureWarning, match="from_text"):
            implicit = TextDataset("data.txt", block_size=2)
    assert not records
    assert bytes(ds.data.tolist()) == text.encode("utf-8")
    assert bytes(implicit.data.tolist()) == b"data.txt"


@pytest.mark.parametrize("value", [16.0, 16.5, "16", torch.tensor(True), torch.tensor(16)])
def test_config_rejects_nonintegral_dimensions(value):
    with pytest.raises(ValueError, match="integer"):
        PixelConfig(hidden_size=value, num_attention_heads=1)


def test_config_numpy_integer_and_bool():
    np = pytest.importorskip("numpy")
    assert PixelConfig(hidden_size=np.int64(16), num_attention_heads=np.int32(2)).hidden_size == 16
    with pytest.raises(ValueError, match="integer"):
        PixelConfig(hidden_size=np.bool_(True), num_attention_heads=1)


@pytest.mark.parametrize("eps", [5e-324, "1e-5", True, -1., float("inf"), float("nan"), 1e300])
def test_config_eps_representable(eps):
    with pytest.raises(ValueError, match="layer_norm_eps"):
        PixelConfig(layer_norm_eps=eps)


@pytest.mark.parametrize("std", [float("nan"), float("inf"), -1., True, "0.02", 1e300])
def test_config_initializer_range(std):
    with pytest.raises(ValueError, match="initializer_range"):
        PixelConfig(initializer_range=std)


def test_valid_config_boundaries():
    cfg = PixelConfig(initializer_range=0, layer_norm_eps=torch.finfo(torch.float32).tiny)
    assert cfg.initializer_range == 0
    assert cfg.layer_norm_eps == torch.finfo(torch.float32).tiny


@pytest.mark.parametrize("parameter", ["top_k", "max_new_pixels"])
@pytest.mark.parametrize("kind", ["tensor_bool", "np_bool", "float", "tensor_int"])
def test_generation_rejects_nonintegral_counts(parameter, kind):
    if kind == "np_bool":
        value = pytest.importorskip("numpy").bool_(True)
    else:
        value = dict(tensor_bool=torch.tensor(True), float=1., tensor_int=torch.tensor(1))[kind]
    m = model()
    for method, prompt in ((m.generate_pixels, torch.zeros(1, 2, 3)), (m.generate_text, "abc")):
        with pytest.raises(ValueError, match="integer"):
            method(prompt, **{parameter: value})


def test_numpy_integer_generation():
    np = pytest.importorskip("numpy")
    m = model()
    assert m.generate_pixels(torch.zeros(1, 2, 3), max_new_pixels=np.int64(1),
                             top_k=np.int64(1)).shape == (1, 3, 3)


@pytest.mark.parametrize("wrapped", [False, True])
def test_deep_index_fails_clearly(tmp_path, wrapped):
    depth = max(20000, sys.getrecursionlimit() + 100)
    nested = "[" * depth + "0" + "]" * depth
    content = '{"weight_map":' + nested + "}" if wrapped else nested
    (tmp_path / "model.safetensors.index.json").write_text(content)
    with pytest.raises(ValueError, match="checkpoint index"):
        _is_local_legacy(tmp_path, {})


def loader(text="abcdefghijklmnopqrstuvwxyz"):
    return torch.utils.data.DataLoader(TextDataset(io.StringIO(text), block_size=4),
                                      batch_size=2, collate_fn=PixelDataCollator())


def test_score_dropout_uses_eval_and_restores_mixed_modes():
    torch.manual_seed(83)
    m = model(hidden_dropout=.5, attention_dropout=.5)
    # Amplify dropout effects without training or changing the actual code.
    with torch.no_grad():
        for head in m.channel_heads:
            head.weight.mul_(10)
    m.eval()
    reference = score_bytes(m, loader())
    m.train()
    m.blocks[0].norm1.eval()
    modes = [module.training for module in m.modules()]
    a = score_bytes(m, loader())
    b = score_bytes(m, loader())
    assert a == b == reference
    assert [module.training for module in m.modules()] == modes


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_score_nonfinite_rejected_and_mode_restored(bad):
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
        def forward(self, **kwargs):
            assert not self.training
            return SimpleNamespace(loss=torch.tensor(bad))
    m = Fake().train()
    with pytest.raises(ValueError, match="Nonfinite"):
        score_bytes(m, loader())
    assert m.training


@pytest.mark.parametrize("world_size,device_map", [(2, None), (1, {"": "cpu"})])
def test_evaluate_rejects_unsupported_placement(world_size, device_map):
    # No actual process group or external resource is needed.
    fake = SimpleNamespace(args=SimpleNamespace(world_size=world_size, per_device_eval_batch_size=2),
                           model=SimpleNamespace(hf_device_map=device_map),
                           eval_dataset=TextDataset(io.StringIO("abcdefgh")),
                           data_collator=PixelDataCollator())
    with pytest.raises(ValueError, match="single-device"):
        PixelTrainer.evaluate_bytes(fake)


def test_eval_override_uses_other_dataset(tmp_path):
    pytest.importorskip("accelerate")
    m = model()
    trainer = PixelTrainer(model=m, args=training_args(str(tmp_path / "out"), use_cpu=True,
        per_device_eval_batch_size=2, dataloader_pin_memory=False),
        eval_dataset=TextDataset(io.StringIO("abcdefg"), block_size=4))
    assert trainer.evaluate_bytes()["scored_bytes"] == 4
    assert trainer.evaluate_bytes(TextDataset(io.StringIO("abcdefghijklmnop"), block_size=4))["scored_bytes"] == 13


def test_python_bool_dimensions():
    with pytest.raises(ValueError, match="integer"):
        PixelConfig(hidden_size=True, num_attention_heads=1, num_hidden_layers=1)


def test_index_parser_recursion_error_normalized(tmp_path, monkeypatch):
    # JSON implementations differ in their depth limits. Inject the documented
    # parser failure as well as exercising deeply nested real JSON above.
    import pixel.legacy as legacy
    (tmp_path / "model.safetensors.index.json").write_text("{}")

    def too_deep(*args, **kwargs):
        raise RecursionError("synthetic parser depth limit")

    with monkeypatch.context() as scoped:
        scoped.setattr(legacy.json, "loads", too_deep)
        with pytest.raises(ValueError, match="checkpoint index"):
            legacy._is_local_legacy(tmp_path, {})
