# Historical Transformer smoke experiment

This archived result predates the conditional RGB implementation; see the [current README](../README.md#conditional-rgb-benchmark) for the current synthetic held-out protocol.

A CPU smoke experiment was run with a 303,360-parameter, 2-layer causal Transformer (hidden size 96, 4 heads), 48-pixel context, batch size 8, AdamW at 0.002, for 101 optimization steps.

- Training cross-entropy: 5.5893 → 1.9220 nats
- Relative reduction: 65.6%
- Runtime: 1.45 s on CPU
- Data: repeated short synthetic English corpus; training windows sampled from the same corpus

For a separate run with a held-out split and a learning curve, see the [Transformer experiment](https://github.com/Summer110622/Pixel/blob/a9c0a1a09308fb5c6a64fe43fceeafa5548e7c01/README.md#transformer-experiment).

## Interpretation and limitations

This confirms that a small Transformer can optimize the next-RGB-pixel objective. It is only a smoke test: no held-out split, no byte-level baseline, no benchmark of language understanding, and no evidence that pixel count increases semantic expressivity. RGB here is a reversible grouping of UTF-8 bytes, not a learned semantic color code.
