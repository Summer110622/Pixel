# Pixel

**Tokenizer-free RGB pixel-color language-model research framework.**

Pixel packs UTF-8 bytes into RGB triplets and models the resulting `[batch, sequence, 3]` tensor with a causal neural network. It does not use a learned BPE/WordPiece vocabulary. Recovering the exact bytes after padding requires the original byte length. Packing alone does not compress the text.

## What's in this revision

- Each Transformer block uses causal PyTorch scaled-dot-product attention (SDPA).
- At position $t$, the model predicts pixel $t+1$. Green conditions on the target red, and blue on the target red and green. Training, likelihood evaluation and sequential generation use this ordering.
- Generation exposes greedy or sampled decoding, temperature, and top-k controls and restores the model's prior train/eval mode.
- The final partial RGB triplet can supply one or two real target bytes. The dataset uses `-100` labels for padded bytes. With the default stride of `block_size - 1`, adjacent windows share a context pixel and every byte after the first three is scored once.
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

**Migration:** `TextDataset("data.txt")` treats strings literally as text, not file paths, and now issues a visible migration warning for every implicit string. It never probes whether a string names an existing file. Use `TextDataset.from_text(text)` for literal text (no warning), and `TextDataset(Path("data.txt"))` or `TextDataset.from_file("data.txt")` for file input. The training CLI already passes an explicit `Path` and is unchanged.

The CLI uses `PixelTrainer`, passes `--seed` to model initialization and data sampling, and supports `--gradient_checkpointing`. CI exercises an optimizer update and checkpoint reload. The benchmark uses an explicit AdamW loop to preserve the original experiment protocol.

For a smaller GPU, reduce `--block_size`, `--hidden_size`, `--layers`, or `--batch_size`. On NVIDIA GPUs the trainer uses BF16 with native support and FP16 otherwise. CPU training uses FP32.

## Generate

```bash
python examples/generate.py --model ./pixel-checkpoint --prompt "Hello" \
  --max_new_pixels 64 --temperature 0.8 --top_k 40
```

Use `--greedy` for deterministic argmax decoding. Text continuation preserves prompt bytes, including the known channels in an incomplete last triplet. For a one- or two-byte prompt, a zero RGB context supplies the first prediction. The optional `--trim_padding` strips trailing NULs from the generated continuation only.

For exact codec round trips, keep the encoded byte length, including genuine trailing NUL characters.

```python
from pixel import encode_text, decode_pixels
pixels, length = encode_text("A\0", return_length=True)
assert decode_pixels(pixels, byte_length=length) == "A\0"
```

## Hugging Face compatibility

`PixelConfig` and `PixelForCausalLM` implement the Transformers configuration/model interfaces, including `save_pretrained()` and `from_pretrained()`. The model takes `pixel_values` with shape `[batch, sequence, 3]` and requires no tokenizer or `input_ids`. Labels accept integer byte values and the ignore index `-100`. Use `pixel.register_auto_classes()` to register Auto classes in the active Python process. When loading the original MultiheadAttention checkpoints, `PixelForCausalLM.from_pretrained()` maps QKV/output weights and biases and both LayerNorms to the SDPA block. The new red/green conditioning tables start at zero to preserve the original channel probabilities. A missing legacy weight causes an error. Saving the converted model writes the current format.

Configuration dimensions accept integral scalars (including NumPy integers); dropout probabilities, LayerNorm epsilon and initializer standard deviation are normalized to native floats before serialization. Dropout must be finite and in `[0, 1)`; booleans, tensor scalars and numeric strings are rejected. See the [configuration regression audit](experiments/audit_20261224/config_followup/README.md).

## Conditional RGB benchmark

We trained a 150,528-parameter Pixel model on 448 synthetic English sentences and evaluated it on 64 unseen combinations of the same words. Seeds 7, 17 and 27 each ran for 300 AdamW updates with batch size 32 and learning rate 0.002. The CPU used float32 and two threads. Each sentence contributed the same 45 target bytes.

![Held-out bits per byte and greedy six-byte suffix accuracy for the corrected RGB model over 300 updates](experiments/conditional_rgb_benchmark.png)

| Held-out metric, averaged across seeds | Before training | After 300 updates | Earlier PR revision at 300 updates |
| --- | ---: | ---: | ---: |
| Loss returned by `forward` (bits/byte) | 8.038 | 0.412 | 0.657 |
| Loss from the generator’s conditional probabilities (bits/byte) | 8.038 | 0.412 | 0.701 |
| Greedy six-byte suffix exact match | 0.0% | 41.1% | 12.5% |

These published values describe the linked CPU run (Python 3.11.18, torch 2.15.0+cpu, Transformers 5.27.0). Determinism within one environment does not ensure cross-build reproducibility. See the [reproduction and regression audit](experiments/audit_20261224/README.md) for all fixed seeds, observed variation and version-specific comparisons. No optimizer or checkpoint was selected using the evaluation results.

The scorer independently sums the red, green-given-red and blue-given-red-and-green log probabilities in float64. The largest discrepancy from `forward` over all validation batches, checkpoints and seeds was **7.2e-07 bits/byte** (tolerance $10^{-5}$). Greedy generation starts from the same 42-byte prompt. At step 300, the three seeds completed **3/64, 36/64 and 40/64** suffixes exactly. The lines show means and the shaded bands span the observed seeds.

[Measured revision](https://github.com/Summer110622/Pixel/tree/153e8b9d398474c85d2f1f1b3a7dd33166d0077a) · [CPU run](https://github.com/Summer110622/Pixel/actions/runs/48540745136) · [Per-seed measurements](experiments/conditional_rgb_benchmark.json) · [Earlier measurements](https://github.com/Summer110622/Pixel/blob/7b68fc4fe3e860d58f495223d8b2610cf177c254/experiments/conditional_rgb_benchmark.json)

### Matched-parameter RGB, byte and BPE comparison

All three models trained on the same sentences and the same minibatches per seed. The scripts measure trainable parameters and choose the baseline feed-forward widths to match RGB. The largest model was 0.086% larger than the smallest. Each method scores bytes 4–48 and generates a six-byte ending from the same 42-byte prefix. For BPE, loss scores the canonical tokenization and greedy output is decoded to bytes for comparison.

![Three-seed held-out loss and greedy six-byte suffix accuracy for RGB, byte and BPE models](experiments/conditional_rgb_comparison.png)

| Prediction unit | Trainable parameters | Final bits/byte ↓ | Exact six-byte suffix ↑ |
| --- | ---: | ---: | ---: |
| RGB | 150,528 | 0.412 | 41.1% |
| Byte | 150,644 | 0.220 | 100.0% |
| BPE | 150,515 | 0.211 | 100.0% |

[Paired measurements](experiments/conditional_rgb_comparison.json) · [Comparison code](experiments/compare_training.py). Results describe this single English template. The runs match update counts and parameter budgets. They do not measure relative speed, equal wall-clock compute, GPU performance or general language ability.

Run these commands from the repository root to reproduce both experiments.

```bash
python -m pip install -e '.[bench]'
mkdir -p results
python -m experiments.benchmark_conditional_rgb --steps 300 --seeds 7 17 27 --threads 2 > results/conditional_rgb_benchmark.json
python -m experiments.plot_conditional_benchmark results/conditional_rgb_benchmark.json results/conditional_rgb_benchmark.png
python -m experiments.compare_training --steps 300 --seeds 7 17 27 --output-dir results
```

## Evaluation and interpretation

For variable-length evaluation, use `PixelTrainer.evaluate_bytes()` or `pixel.score_bytes(model, labeled_dataloader)` on one device. Both sum negative log-likelihood across observed shifted bytes and divide by the actual byte count; do not convert standard Trainer `eval_loss` directly to BPB when batches differ in scored-byte count. The ordinary Trainer loss and gradient accumulation behavior are unchanged. Repeated target bytes from nondefault overlapping windows count as repeated observations. Distributed and sharded evaluation are not supported by this helper. It uses native model forward precision, not Trainer autocast.

The repository includes controlled synthetic held-out experiments in `experiments/`. These are correctness and methodology demonstrations, not evidence of broad language understanding or superiority to byte/BPE baselines. For claims about efficiency, compare models at matched parameter counts **and** matched wall-clock update time, report multiple paired seeds, and include actual validation BPB and hardware/software metadata.

An RGB pixel has $256^3=2^{24}$ possible states. A sequence of $N$ pixels has $2^{24N}$ possible states, i.e. a finite representational capacity of $24N$ bits. This is a cardinality result, not proof of semantic compression, improved learning, or performance scaling.

## Paper version

The [historical paper](paper/README.md) describes the earlier parallel-channel model and its approximately 118k-parameter experiment. Its PDF and source remain unchanged; the current conditional 150,528-parameter benchmark above is a separate revision.

## Research caveat

RGB byte packing groups three UTF-8 bytes. Retain the original byte length to distinguish padding from a genuine trailing zero byte. It removes subword tokenization but does not reduce the underlying byte information. Conditional channel prediction is a different probabilistic factorization of the same byte stream; any quality or speed improvement must be measured empirically.

## License

MIT. See [LICENSE](LICENSE).
