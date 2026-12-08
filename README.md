# Pixel 参考程度文献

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


## JEPA latent pretraining

Pixel-JEPA adds a separate self-supervised pretraining path. A context encoder receives RGB triplets with a random subset replaced by a learned mask token. An EMA target encoder processes the unmasked sequence. A predictor is trained with cosine-distance loss to predict the target encoder latent vectors only at masked positions. The target branch is stop-gradient and updated after each optimizer step with exponential moving average (EMA). No RGB pixels are reconstructed, and this objective is not causal next-pixel language modeling.

```bash
pip install -e ".[train]"
python examples/train_jepa.py --text data.txt --output_dir ./pixel-jepa-checkpoint \
  --block_size 256 --hidden_size 256 --layers 4 --heads 4 \
  --batch_size 16 --epochs 1 --mask_ratio 0.5 --ema_decay 0.996
```

Python API: `PixelJEPAConfig` and `PixelJEPAForPreTraining`. Call `loss = model(pixel_values=batch).loss`, run the optimizer step, then call `model.update_target_encoder()`. Checkpoints use the Hugging Face `save_pretrained()` / `from_pretrained()` interface. JEPA checkpoints are representation-pretraining artifacts; they do not generate text directly. A causal Pixel model would need a separately defined transfer/fine-tuning procedure.

The existing throughput table below reports the repository causal-model experiments only. It is not a JEPA benchmark; JEPA speed, memory, and downstream quality must be measured independently.

## Hugging Face compatibility
`PixelConfig` and `PixelForCausalLM` implement the Transformers configuration/model interfaces, including `save_pretrained()` and `from_pretrained()`. Inputs are `pixel_values` with shape `[batch, sequence, 3]`; a tokenizer and `input_ids` are intentionally not required. Use `pixel.register_auto_classes()` to register Auto classes in the active Python process.

## Comparing RGB, byte, and BPE training

[Read the paper (PDF)](paper/pixel.pdf) · [LaTeX source](paper/pixel.tex)

How does predicting an RGB triplet compare with conventional next-token training? We trained three causal Transformers from scratch on the same 448 sentences and evaluated them on the same 64 held-out combinations. The lines show three-seed means (7, 17, 27). Shading spans the smallest and largest result at each step.

![Held-out bits per byte and exact six-byte completion for RGB, next-byte, and BPE Transformers](experiments/training_comparison.png)

| Prediction unit | Parameters | Input units per sentence | Final bits per byte ↓ | Final exact suffix ↑ |
| --- | ---: | ---: | ---: | ---: |
| RGB triplet (three parallel byte heads) | 118,272 | 16 | 0.752 | 21.4% |
| Next UTF-8 byte | 118,132 | 48 | 0.222 | 100.0% |
| Next BPE token | 118,261 | 23 | 0.210 | 100.0% |

At step 300, both next-token models generated the suffix correctly on all 64 sentences for every seed. RGB matched 15, 19, and 7 suffixes across the three seeds.

Each seed uses identical batches of 32 sentences for all three models across 300 AdamW updates (learning rate 0.002). Each model has two layers, four attention heads, and width 64. We adjusted the feed-forward widths to match parameter counts within 0.12%. Sequence lengths differ, so each update can require a different amount of compute. This paired run uses its own minibatch generator, independent of model initialization.

The loss sums the negative log probabilities of the reference encoding after the first three bytes and divides by the same 45 target bytes, in bits. BPE learns its 323-token vocabulary on the training split. It can encode a familiar object name in a single token. For exact suffix accuracy, all models see the same 42-byte prefix and generate the following six bytes greedily. The result measures generalization to new combinations within this one English sentence template.

To regenerate the comparison on CPU, run the following command from the repository root.

```bash
pip install -e . matplotlib
python -m experiments.compare_training
```

[Per-seed measurements at every checkpoint](experiments/training_comparison.json)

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

## License

Pixel is distributed under the [MIT License](LICENSE).
