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

## Conditional RGB benchmark

The measurements immediately below describe the **pre-fix revision** linked with the results.

A 150,528-parameter Pixel model trained from scratch on 448 synthetic English sentences. We held out 64 word combinations and ran 300 AdamW updates for each of three seeds (7, 17, 27). All measurements used float32 on CPU, with batch size 32 and a learning rate of 0.002.

![Held-out bits per byte and greedy six-byte suffix accuracy of the conditional RGB model across 300 updates](experiments/conditional_rgb_benchmark.png)

| Held-out metric | Before training | After 300 updates |
| --- | ---: | ---: |
| Loss returned by `forward` (bits per byte, lower is better) | 8.038 | 0.657 |
| Loss of the generator’s conditional distribution (bits per byte, lower is better) | 8.038 | 0.701 |
| Greedy exact match for the final six bytes | 0% | 12.5% |

Each loss scores the same 45 target bytes per sentence. The first uses the loss returned by the model. The second scores each target triplet with the generator’s channel ordering, giving green the target red and blue the target red and green. The gap reflects the current training alignment. Greedy completion uses `generate_pixels` on a 42-byte prefix. At the final update, the three seeds reproduced 13, 0 and 11 of 64 suffixes respectively. The plot shows seed means and observed ranges. This experiment measures one sentence template and includes no Byte/BPE or speed comparison.

[Measured revision](https://github.com/Summer110622/Pixel/tree/5b2a2f760b4d2beb44c072a263c97d1d88e36e78) · [CPU run](https://github.com/Summer110622/Pixel/actions/runs/48539050721) · [Per-seed measurements](experiments/conditional_rgb_benchmark.json)

Run these commands from the repository root to reproduce the measurements and plot.

```bash
python -m pip install -e . matplotlib
python -m experiments.benchmark_conditional_rgb --steps 300 --seeds 7 17 27 --threads 2 > results.json
python -m experiments.plot_conditional_benchmark results.json conditional_rgb_benchmark.png
```

## Evaluation and interpretation

The repository includes controlled synthetic held-out experiments in `experiments/`. These are correctness and methodology demonstrations, not evidence of broad language understanding or superiority to byte/BPE baselines. For claims about efficiency, compare models at matched parameter counts **and** matched wall-clock update time, report multiple paired seeds, and include actual validation BPB and hardware/software metadata.

An RGB pixel has $256^3=2^{24}$ possible states. A sequence of $N$ pixels has $2^{24N}$ possible states, i.e. a finite representational capacity of $24N$ bits. This is a cardinality result, not proof of semantic compression, improved learning, or performance scaling.

## Research caveat

RGB byte packing groups three UTF-8 bytes. Retain the original byte length to distinguish padding from a genuine trailing zero byte. It removes subword tokenization but does not reduce the underlying byte information. Conditional channel prediction is a different probabilistic factorization of the same byte stream; any quality or speed improvement must be measured empirically.

## License

MIT. See [LICENSE](LICENSE).
