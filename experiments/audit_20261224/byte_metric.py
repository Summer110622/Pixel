"""Reproduce window-weighted vs byte-weighted loss on synthetic 58-byte text."""
import json
import math
import tempfile

import torch
import torch.nn.functional as F
from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset
from pixel.data import PixelDataCollator
from pixel.trainer import training_args


def main():
    torch.set_num_threads(2)
    torch.manual_seed(37)
    model = PixelForCausalLM(PixelConfig(hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=8)).eval()
    with torch.no_grad():
        for h in model.channel_heads:
            h.weight.zero_()
            h.bias.zero_()
            h.bias[ord("a")] = 5.
    ds = TextDataset("a" * 45 + "z" * 13, block_size=8)
    total_nll, counts = 0., []
    with torch.no_grad():
        for row in ds:
            x, y = row["pixel_values"][None], row["labels"][None]
            logits = model(x, labels=y).logits[:, :-1].double()
            total_nll += F.cross_entropy(logits.reshape(-1, 256), y[:, 1:].reshape(-1),
                                         ignore_index=-100, reduction="sum").item()
            counts.append(int((y[:, 1:] != -100).sum()))
    result = dict(counts=counts, reference_byte_nll=total_nll/sum(counts), runs=[])
    with tempfile.TemporaryDirectory() as out:
        for batch in (1, 2, 3, 4):
            trainer = PixelTrainer(model=model, args=training_args(out, use_cpu=True,
                per_device_eval_batch_size=batch, dataloader_pin_memory=False,
                disable_tqdm=True), eval_dataset=ds, data_collator=PixelDataCollator())
            old = trainer.evaluate()["eval_loss"]
            row = dict(batch=batch, trainer_eval_loss=old)
            if hasattr(trainer, "evaluate_bytes"):
                row.update(trainer.evaluate_bytes())
            result["runs"].append(row)
    print("RESULT=" + json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
