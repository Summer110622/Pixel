"""Single-device, byte-weighted evaluation for labeled RGB windows."""
import math

import torch


@torch.no_grad()
def score_bytes(model, batches):
    """Aggregate NLL over shifted, non-ignored bytes, not over windows.

    Batches must contain pixel_values and labels. Repeated targets from overlapping
    windows count as repeated observations. This helper does not alter Trainer's
    optimization objective or its conventional eval_loss. It is intended for
    single-device evaluation with a fully resident model, not sharded/distributed
    models, and restores all original module modes. It uses the model's native
    forward precision; it does not enable Trainer mixed-precision autocast.
    """
    device = next(model.parameters()).device
    modes = [(module, module.training) for module in model.modules()]
    sums, count = [], 0
    model.eval()
    try:
        for batch in batches:
            labels = batch["labels"].to(device)
            values = batch["pixel_values"].to(device)
            output = model(pixel_values=values, labels=labels)
            n = int((labels[:, 1:] != -100).sum().item())
            if n:
                sums.append(output.loss.item() * n)
                count += n
        if not count:
            raise ValueError("No scored target bytes in evaluation")
        nll = math.fsum(sums)
        if not math.isfinite(nll):
            raise ValueError("Nonfinite byte NLL")
        return {"scored_bytes": count, "total_nll": nll, "byte_nll": nll / count,
                "bits_per_byte": nll / (count * math.log(2))}
    finally:
        for module, mode in modes:
            module.training = mode
