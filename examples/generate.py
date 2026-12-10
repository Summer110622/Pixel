import argparse

import torch

from pixel import PixelForCausalLM, register_auto_classes


def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained Pixel checkpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max_new_pixels", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--trim_padding", action="store_true")
    args = parser.parse_args()

    register_auto_classes()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PixelForCausalLM.from_pretrained(args.model).to(device)
    text = model.generate_text(
        args.prompt,
        max_new_pixels=args.max_new_pixels,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=not args.greedy,
        trim_padding=args.trim_padding,
    )
    print(text)


if __name__ == "__main__":
    main()
