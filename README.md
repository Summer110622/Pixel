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

## Transformer experiment

Can a small Pixel Transformer predict the next RGB triplet on unseen combinations of familiar words? We trained the repository's `PixelForCausalLM` from scratch on 448 synthetic sentences and reserved 64 distinct sentences for evaluation. All sentences use the same template, for example `the blue wolf saw a coin. the wolf hid the coin.` Each sentence occupies exactly 16 RGB pixels.

![Training and held-out bits per byte decline over 300 steps; exact suffix matches fluctuate late in training](experiments/heldout_transformer.png)

| Model | Held-out bits per predicted byte ↓ | Exact six-byte suffixes ↑ |
| --- | ---: | ---: |
| Untrained Pixel | 8.036 | 0 / 64 |
| Position-only baseline | 1.154 | 0 / 64 |
| Pixel after 300 steps | **0.772** | **10 / 64** |

The loss scores all 45 bytes after the first pixel using the true preceding pixels. The suffix test gives the model 14 pixels and asks it to generate the final two greedily, including the repeated object name. The baseline learns a separate byte distribution at each position from the training split. At step 275, Pixel reproduced 39 suffixes, dropping to 10 at the final step. This single-seed run shows lower average prediction loss on the template, with inconsistent exact recall.

**Reproduce on CPU.** The model has 118,272 parameters, two layers, four attention heads, and a hidden size of 64. The run uses AdamW, a learning rate of 0.002, batches of 32, and seed 7. From the repository root, run

```bash
pip install -e . matplotlib
python -m experiments.train_transformer
```

The script regenerates the figure and the [per-step measurements and package versions](experiments/heldout_metrics.json).

## Mathematical result
An 8-bit RGB pixel has (256^3=2^{24}) possible states. A sequence of (N) pixels has (2^{24N}) possible states, i.e. a finite representational capacity of (24N) bits. This is a cardinality result, **not** proof of semantic compression, improved learning, or performance scaling.

- Paper: [paper/pixel.tex](paper/pixel.tex)
- Lean proof: [formal/Pixel.lean](formal/Pixel.lean)
- Tests: [tests](tests)

## Research caveat
RGB byte packing is exactly a reversible grouping of three UTF-8 bytes. It removes subword tokenization but does not reduce the underlying byte information. Learned color encoders and claims of improved expressivity require separate experiments and formal arguments.
