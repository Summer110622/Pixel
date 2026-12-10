# Pixel

**Tokenizer-free RGB pixel-color language-model research framework.**

Pixel packs UTF-8 bytes into RGB triplets and models the resulting `[batch, sequence, 3]` tensor with a causal neural network. It does not use a learned BPE/WordPiece vocabulary. RGB packing is a reversible grouping of bytes; it does not itself compress information.

## What's in this revision

- Fused PyTorch scaled-dot-product attention (SDPA) replaces the high-overhead `nn.MultiheadAttention` path.
- RGB output uses the chain-rule factorization `p(R,G,B|context)=p(R|context)p(G|context,R)p(B|context,R,G)`. Training teacher-forces the target channels and generation samples R, then G conditioned on R, then B conditioned on R and G.
- Generation exposes greedy or sampled decoding, temperature, and top-k controls and restores the model's prior train/eval mode.
- Dataset windows include the final partial window without repeating the corpus, validate lengths, and support a configurable stride.
- Tests cover UTF-8 round trips, causal prefix invariance, generation, checkpoint round trips, and data collation.

## Install

```bash
pip install -e .
pip install -e ".[train,dev]"
```

## Train

```bash
python examples/train.py --text data.txt --output_dir ./pixel-checkpoint \
  --block_size 256 --batch_size 8 --hidden_size 384 --layers 6 --heads 6
```

For a smaller GPU, reduce `--block_size`, `--hidden_size`, `--layers`, or `--batch_size`. The trainer selects BF16 when supported and FP16 otherwise.

## Generate

```bash
python examples/generate.py --model ./pixel-checkpoint --prompt "Hello" \
  --max_new_pixels 64 --temperature 0.8 --top_k 40
```

Use `--greedy` for deterministic argmax decoding and `--trim_padding` to remove trailing zero bytes from the decoded output.

## Hugging Face compatibility

`PixelConfig` and `PixelForCausalLM` implement the Transformers configuration/model interfaces, including `save_pretrained()` and `from_pretrained()`. The model input is `pixel_values` with shape `[batch, sequence, 3]`; a tokenizer and `input_ids` are intentionally not required. Use `pixel.register_auto_classes()` to register Auto classes in the active Python process.

## Benchmark figures from the previous model

These figures show the model with three parallel RGB output heads at [`a9c0a1a`](https://github.com/Summer110622/Pixel/tree/a9c0a1a09308fb5c6a64fe43fceeafa5548e7c01). The conditional RGB model in this PR has no new benchmark results.

### RGB, byte, and BPE comparison

![Held-out bits per byte and exact six-byte completion for RGB, byte, and BPE models](experiments/training_comparison.png)

All three models trained for 300 updates on 448 synthetic sentences. On 64 held-out sentences, the final mean bits per byte across seeds 7, 17, and 27 were 0.752 for RGB, 0.222 for byte, and 0.210 for BPE. Lower is better. [Per-seed measurements](https://github.com/Summer110622/Pixel/blob/a9c0a1a09308fb5c6a64fe43fceeafa5548e7c01/experiments/training_comparison.json)

### Single-seed RGB training

![Training and validation bits per byte and the number of exact six-byte completions](experiments/heldout_transformer.png)

In this separate run, the RGB model reached 0.772 held-out bits per byte and completed 10 of 64 suffixes exactly at step 300. [Per-step measurements](https://github.com/Summer110622/Pixel/blob/a9c0a1a09308fb5c6a64fe43fceeafa5548e7c01/experiments/heldout_metrics.json)

## Evaluation and interpretation

The repository includes controlled synthetic held-out experiments in `experiments/`. These are correctness and methodology demonstrations, not evidence of broad language understanding or superiority to byte/BPE baselines. For claims about efficiency, compare models at matched parameter counts **and** matched wall-clock update time, report multiple paired seeds, and include actual validation BPB and hardware/software metadata.

An RGB pixel has $256^3=2^{24}$ possible states. A sequence of $N$ pixels has $2^{24N}$ possible states, i.e. a finite representational capacity of $24N$ bits. This is a cardinality result, not proof of semantic compression, improved learning, or performance scaling.

## Research caveat

RGB byte packing is exactly a reversible grouping of three UTF-8 bytes. It removes subword tokenization but does not reduce the underlying byte information. Conditional channel prediction is a different probabilistic factorization of the same byte stream; any quality or speed improvement must be measured empirically.

## License

MIT. See [LICENSE](LICENSE).
