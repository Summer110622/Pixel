import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .configuration_pixel import PixelConfig


class PixelPreTrainedModel(PreTrainedModel):
    config_class = PixelConfig
    base_model_prefix = "pixel"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = False

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


class PixelBlock(nn.Module):
    """Pre-norm causal Transformer block using PyTorch's fused SDPA kernels."""

    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = h // self.num_heads
        self.norm1 = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.out_proj = nn.Linear(h, h, bias=False)
        self.attn_dropout = config.attention_dropout
        self.resid_dropout = nn.Dropout(config.hidden_dropout)
        self.norm2 = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(h, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, h),
            nn.Dropout(config.hidden_dropout),
        )

    def forward(self, hidden_states):
        batch, length, width = hidden_states.shape
        qkv = self.qkv(self.norm1(hidden_states))
        q, k, v = qkv.chunk(3, dim=-1)
        shape = (batch, length, self.num_heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        hidden_states = hidden_states + self.resid_dropout(self.out_proj(attended))
        return hidden_states + self.mlp(self.norm2(hidden_states))


class PixelForCausalLM(PixelPreTrainedModel):
    """Autoregressive RGB-byte LM with a chain-rule conditional channel head.

    p(R,G,B|context) = p(R|context) p(G|context,R) p(B|context,R,G).
    """

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.input_projection = nn.Linear(3, h)
        self.position = nn.Embedding(config.max_position_embeddings, h)
        self.blocks = nn.ModuleList(PixelBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
        self.channel_heads = nn.ModuleList(nn.Linear(h, 256) for _ in range(3))
        self.condition_r = nn.Embedding(256, h)
        self.condition_g = nn.Embedding(256, h)
        self.post_init()

    def _hidden(self, pixel_values):
        if pixel_values is None or pixel_values.ndim != 3 or pixel_values.shape[-1] != 3:
            raise ValueError("pixel_values must have shape [batch, sequence, 3]")
        if pixel_values.shape[1] == 0:
            raise ValueError("pixel_values sequence must not be empty")
        if pixel_values.is_complex() or pixel_values.dtype == torch.bool:
            raise TypeError("pixel_values must contain real numeric byte values")
        if torch.any((pixel_values < 0) | (pixel_values > 255)):
            raise ValueError("pixel_values must be in the inclusive range [0, 255]")
        batch, length, _ = pixel_values.shape
        if length > self.config.max_position_embeddings:
            raise ValueError(f"Sequence length {length} exceeds max_position_embeddings={self.config.max_position_embeddings}")
        positions = torch.arange(length, device=pixel_values.device)
        x = self.input_projection(pixel_values.to(self.input_projection.weight.dtype) / 127.5 - 1.0)
        x = x + self.position(positions).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def _channel_logits(self, hidden, rgb_targets=None):
        red = self.channel_heads[0](hidden)
        if rgb_targets is None:
            green = self.channel_heads[1](hidden)
            blue = self.channel_heads[2](hidden)
        else:
            green_hidden = hidden + self.condition_r(rgb_targets[..., 0].long())
            green = self.channel_heads[1](green_hidden)
            blue_hidden = green_hidden + self.condition_g(rgb_targets[..., 1].long())
            blue = self.channel_heads[2](blue_hidden)
        return torch.stack((red, green, blue), dim=2)

    def forward(self, pixel_values=None, labels=None, **kwargs):
        if labels is not None:
            if pixel_values is None or labels.shape != pixel_values.shape:
                raise ValueError("labels must have the same [batch, sequence, 3] shape as pixel_values")
            if torch.any((labels < 0) | (labels > 255)):
                raise ValueError("labels must be byte values in [0, 255]")
        hidden = self._hidden(pixel_values)
        logits = self._channel_logits(hidden, labels)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, 256),
                labels[:, 1:].long().reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logits)

    @staticmethod
    def _sample(logits, temperature=1.0, top_k=0, do_sample=True):
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        scores = logits.float() / temperature
        if top_k:
            if top_k < 1:
                raise ValueError("top_k must be >= 1 or 0 to disable")
            k = min(int(top_k), scores.shape[-1])
            cutoff = scores.topk(k, dim=-1).values[..., -1, None]
            scores = scores.masked_fill(scores < cutoff, float("-inf"))
        if not do_sample:
            return scores.argmax(dim=-1)
        return torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1).squeeze(-1)

    @torch.no_grad()
    def generate_pixels(self, pixel_values, max_new_pixels=64, temperature=0.8, top_k=40, do_sample=True):
        if max_new_pixels < 0:
            raise ValueError("max_new_pixels must be >= 0")
        was_training = self.training
        self.eval()
        try:
            output = pixel_values.unsqueeze(0) if pixel_values.ndim == 2 else pixel_values
            if output.ndim != 3 or output.shape[-1] != 3:
                raise ValueError("prompt must have shape [sequence, 3] or [batch, sequence, 3]")
            output = output.to(device=next(self.parameters()).device, dtype=torch.float32)
            for _ in range(max_new_pixels):
                context = output[:, -self.config.max_position_embeddings:]
                hidden = self._hidden(context)[:, -1]
                red = self._sample(self.channel_heads[0](hidden), temperature, top_k, do_sample)
                green_hidden = hidden + self.condition_r(red)
                green = self._sample(self.channel_heads[1](green_hidden), temperature, top_k, do_sample)
                blue_hidden = green_hidden + self.condition_g(green)
                blue = self._sample(self.channel_heads[2](blue_hidden), temperature, top_k, do_sample)
                next_pixel = torch.stack((red, green, blue), dim=-1).unsqueeze(1)
                output = torch.cat((output, next_pixel.float()), dim=1)
            return output
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_text(self, prompt, max_new_pixels=64, temperature=0.8,
                      top_k=40, do_sample=True, trim_padding=False):
        from .encoding import encode_text, decode_pixels
        device = next(self.parameters()).device
        prefix = encode_text(prompt).float().unsqueeze(0).to(device)
        generated = self.generate_pixels(
            prefix, max_new_pixels=max_new_pixels, temperature=temperature,
            top_k=top_k, do_sample=do_sample,
        )[0]
        return decode_pixels(generated, trim_padding=trim_padding, errors="replace")
