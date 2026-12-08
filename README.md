# Pixel

**Tokenizer-free RGB pixel-color language-model research framework.**

Pixel packs UTF-8 bytes into RGB triplets and trains a causal neural network directly on `pixel_values` tensors. No learned BPE/WordPiece vocabulary is used.

## Install
```bash
pip install -e .
```

## Train
```bash
pip install -e ".[train]"
python examples/train.py --text data.txt --output_dir ./pixel-checkpoint
```

## Generate
```bash
python examples/generate.py --model ./pixel-checkpoint --prompt "Hello"
```

## Hugging Face compatibility
`PixelConfig` and `PixelForCausalLM` implement the Transformers configuration/model interfaces, including `save_pretrained()` and `from_pretrained()`. Inputs are `pixel_values` with shape `[batch, sequence, 3]`; a tokenizer and `input_ids` are intentionally not required. Use `pixel.register_auto_classes()` to register Auto classes in the active Python process.

## Mathematical result
An 8-bit RGB pixel has (256^3=2^{24}) possible states. A sequence of (N) pixels has (2^{24N}) possible states, i.e. a finite representational capacity of (24N) bits. This is a cardinality result, **not** proof of semantic compression, improved learning, or performance scaling.

- Paper: [paper/pixel.tex](paper/pixel.tex)
- Lean proof: [formal/Pixel.lean](formal/Pixel.lean)
- Tests: [tests](tests)

## Research caveat
RGB byte packing is exactly a reversible grouping of three UTF-8 bytes. It removes subword tokenization but does not reduce the underlying byte information. Learned color encoders and claims of improved expressivity require separate experiments and formal arguments.
