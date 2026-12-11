from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from .configuration_jepa import PixelJEPAConfig


@dataclass
class PixelJEPAOutput(ModelOutput):
    loss: torch.Tensor = None
    predictions: torch.Tensor = None
    targets: torch.Tensor = None
    mask: torch.Tensor = None


def _encoder(config):
    layer = nn.TransformerEncoderLayer(
        d_model=config.hidden_size,
        nhead=config.num_attention_heads,
        dim_feedforward=config.intermediate_size,
        dropout=config.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=config.num_hidden_layers,
                                 norm=nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps))


class PixelJEPAForPreTraining(PreTrainedModel):
    """JEPA objective: predict EMA-teacher latent features at masked pixel positions.

    The objective is latent-space prediction, not RGB reconstruction or next-pixel
    language modeling. Inputs are losslessly packed UTF-8 RGB triplets [B, T, 3].
    """

    config_class = PixelJEPAConfig
    base_model_prefix = "pixel_jepa"
    main_input_name = "pixel_values"

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.input_projection = nn.Linear(3, h)
        self.position = nn.Embedding(config.max_position_embeddings, h)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, h))

        self.context_encoder = _encoder(config)
        self.target_encoder = deepcopy(self.context_encoder)
        self.target_input_projection = deepcopy(self.input_projection)
        self.target_norm = nn.LayerNorm(h, eps=config.layer_norm_eps)

        predictor_layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=config.num_attention_heads,
            dim_feedforward=config.intermediate_size,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.predictor = nn.TransformerEncoder(
            predictor_layer, num_layers=config.predictor_layers,
            norm=nn.LayerNorm(h, eps=config.layer_norm_eps),
        )
        self.predictor_projection = nn.Linear(h, h)
        self.post_init()
        self._sync_target()
        self._freeze_target()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @torch.no_grad()
    def _sync_target(self):
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        self.target_input_projection.load_state_dict(self.input_projection.state_dict())

    def _freeze_target(self):
        self.target_encoder.requires_grad_(False)
        self.target_input_projection.requires_grad_(False)
        self.target_norm.requires_grad_(False)

    @torch.no_grad()
    def update_target_encoder(self, decay=None):
        """EMA-update the non-trainable target encoder after each optimizer step."""
        decay = self.config.ema_decay if decay is None else decay
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        for online, target in zip(self.input_projection.parameters(),
                                  self.target_input_projection.parameters()):
            target.lerp_(online, 1.0 - decay)
        for online, target in zip(self.context_encoder.parameters(),
                                  self.target_encoder.parameters()):
            target.lerp_(online, 1.0 - decay)

    def _make_mask(self, batch, length, device, mask):
        if mask is None:
            mask = torch.rand(batch, length, device=device) < self.config.mask_ratio
            # Ensure every row has at least one prediction target and one visible token.
            if length < 2:
                raise ValueError("JEPA requires at least two pixels per sequence")
            empty = ~mask.any(dim=1)
            mask[empty, torch.randint(length, (int(empty.sum()),), device=device)] = True
            full = mask.all(dim=1)
            mask[full, torch.randint(length, (int(full.sum()),), device=device)] = False
        else:
            mask = torch.as_tensor(mask, device=device, dtype=torch.bool)
            if mask.shape != (batch, length):
                raise ValueError("mask must have shape [batch, sequence]")
            if torch.any(mask.all(dim=1)) or torch.any(~mask.any(dim=1)):
                raise ValueError("each sample needs both masked and visible pixels")
        return mask

    def forward(self, pixel_values, mask=None, **kwargs):
        if pixel_values.ndim != 3 or pixel_values.shape[-1] != 3:
            raise ValueError("pixel_values must have shape [B, T, 3]")
        batch, length, _ = pixel_values.shape
        if length > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds max_position_embeddings")
        positions = self.position(torch.arange(length, device=pixel_values.device))[None]
        mask = self._make_mask(batch, length, pixel_values.device, mask)

        context = self.input_projection(pixel_values.float() / 127.5 - 1.0) + positions
        context = torch.where(mask.unsqueeze(-1), self.mask_token.expand(batch, length, -1), context)
        online_latents = self.context_encoder(context)
        predictions = self.predictor_projection(self.predictor(online_latents))

        with torch.no_grad():
            target_input = self.target_input_projection(pixel_values.float() / 127.5 - 1.0) + positions
            targets = self.target_norm(self.target_encoder(target_input))

        # Normalize feature vectors and regress only the masked target positions.
        pred = F.normalize(predictions.float(), dim=-1)
        target = F.normalize(targets.float(), dim=-1)
        per_position = 2.0 - 2.0 * (pred * target).sum(dim=-1)
        loss = per_position.masked_select(mask).mean()
        return PixelJEPAOutput(loss=loss, predictions=predictions, targets=targets, mask=mask)
