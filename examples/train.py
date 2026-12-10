import argparse
from pathlib import Path

import torch
from transformers import set_seed

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset, register_auto_classes
from pixel.trainer import training_args


def _native_bf16():
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # Older PyTorch has no emulation flag.
        return torch.cuda.is_bf16_supported()


def main():
    parser = argparse.ArgumentParser(description="Train a tokenizer-free RGB Pixel causal LM")
    parser.add_argument("--text", required=True, type=Path, help="UTF-8 text file")
    parser.add_argument("--output_dir", default="./pixel-checkpoint")
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=None, help="Window stride in pixels (default: block_size - 1)")
    parser.add_argument("--hidden_size", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    register_auto_classes()
    config = PixelConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        intermediate_size=4 * args.hidden_size,
        max_position_embeddings=args.block_size,
    )
    dataset = TextDataset(args.text, args.block_size, stride=args.stride)
    model = PixelForCausalLM(config)
    use_cuda = not args.cpu and torch.cuda.is_available()
    bf16 = use_cuda and _native_bf16()
    fp16 = use_cuda and not bf16
    args_train = training_args(
        args.output_dir,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
        use_cpu=args.cpu,
        dataloader_pin_memory=use_cuda,
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    trainer = PixelTrainer(model=model, args=args_train, train_dataset=dataset)
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Saved checkpoint to {args.output_dir} (optimizer steps: {trainer.state.global_step})")


if __name__ == "__main__":
    main()
