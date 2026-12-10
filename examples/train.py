import argparse

import torch

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset, register_auto_classes
from pixel.trainer import training_args


def main():
    parser = argparse.ArgumentParser(description="Train a tokenizer-free RGB Pixel causal LM")
    parser.add_argument("--text", required=True, help="UTF-8 text file")
    parser.add_argument("--output_dir", default="./pixel-checkpoint")
    parser.add_argument("--block_size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--hidden_size", type=int, default=384)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    register_auto_classes()
    config = PixelConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        intermediate_size=4 * args.hidden_size,
        max_position_embeddings=args.block_size,
    )
    model = PixelForCausalLM(config)
    dataset = TextDataset(args.text, args.block_size, stride=args.stride)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16
    args_train = training_args(
        args.output_dir,
        per_device_train_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    trainer = PixelTrainer(model=model, args=args_train, train_dataset=dataset)
    trainer.train()
    trainer.save_model(args.output_dir)
    print(f"Saved checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
