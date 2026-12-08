"""Pretrain Pixel-JEPA on UTF-8 text without a tokenizer or pixel decoder."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pixel import PixelJEPAConfig, PixelJEPAForPreTraining, TextDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--output_dir", default="./pixel-jepa-checkpoint")
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mask_ratio", type=float, default=0.5)
    parser.add_argument("--ema_decay", type=float, default=0.996)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = PixelJEPAConfig(
        hidden_size=args.hidden_size, num_hidden_layers=args.layers,
        num_attention_heads=args.heads, intermediate_size=4 * args.hidden_size,
        max_position_embeddings=args.block_size, mask_ratio=args.mask_ratio,
        ema_decay=args.ema_decay,
    )
    model = PixelJEPAForPreTraining(config).to(device)
    dataset = TextDataset(args.text, block_size=args.block_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, drop_last=False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr,
        betas=(0.9, 0.95), weight_decay=0.05,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for step, batch in enumerate(loader, 1):
            pixels = batch["pixel_values"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,
                                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss = model(pixel_values=pixels).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scaler.step(optimizer)
            scaler.update()
            model.update_target_encoder()
            total += loss.detach().float().item()
            if step % 25 == 0 or step == len(loader):
                print(f"epoch={epoch + 1} step={step}/{len(loader)} "
                      f"loss={total / step:.5f}")
        history.append({"epoch": epoch + 1, "mean_loss": total / max(1, len(loader))})

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    (output / "training_metrics.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Saved Pixel-JEPA checkpoint to {output}")


if __name__ == "__main__":
    main()
