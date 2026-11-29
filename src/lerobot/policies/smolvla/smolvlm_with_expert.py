# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from lerobot.utils.import_utils import _transformers_available, require_package

if TYPE_CHECKING or _transformers_available:
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoModelForImageTextToText,
        AutoProcessor,
        DynamicCache,
        SmolVLMForConditionalGeneration,
    )
else:
    AutoConfig = None
    AutoModel = None
    AutoModelForImageTextToText = None
    AutoProcessor = None
    DynamicCache = None
    SmolVLMForConditionalGeneration = None


TactileKVCache = dict[int, tuple[torch.Tensor, torch.Tensor]]


def cross_attention_position_ids(
    positions: torch.Tensor, *, cls_start: int = 0, cls_count: int = 0
) -> torch.Tensor:
    origin_positions = positions
    if cls_count:
        origin_positions = torch.cat((positions[:, :cls_start], positions[:, cls_start + cls_count :]), dim=1)
    return positions - origin_positions.amin(dim=1, keepdim=True)


def apply_rope(x, positions, max_wavelength=10_000):
    """
    Applies RoPE positions [B, L] to x [B, L, H, D].
    """
    d_half = x.shape[-1] // 2
    device = x.device
    dtype = x.dtype
    x = x.to(torch.float32)

    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)

    radians = radians[..., None, :]

    sin = torch.sin(radians)  # .to(dtype=dtype)
    cos = torch.cos(radians)  # .to(dtype=dtype)

    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin

    return res.to(dtype)


def get_intermediate_size(hidden_dim, ffn_dim_multiplier=4, multiple_of=256):
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
    return hidden_dim


class AdaptiveRMSNormModulation(nn.Module):
    """Apply condition-dependent scale and shift after an existing RMSNorm."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, 2 * hidden_size)
        # Start with the original expert behavior when adding delay conditioning.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, normalized: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = (
            self.projection(condition.to(self.projection.weight.dtype)).to(normalized.dtype).chunk(2, dim=-1)
        )
        if scale.ndim == 2:
            scale, shift = scale[:, None, :], shift[:, None, :]
        return normalized * (1 + scale) + shift


class AdaptiveRMSNormZeroModulation(nn.Module):
    """Zero-initialized scale/shift/gate applied after the existing pretrained RMSNorm."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(hidden_size, 3 * hidden_size)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, normalized: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        modulation = self.projection(F.silu(condition.to(self.projection.weight.dtype)))
        scale, shift, _ = modulation.to(normalized.dtype).chunk(3, dim=-1)
        if scale.ndim == 2:
            scale, shift = scale[:, None, :], shift[:, None, :]
        return normalized * (1 + scale) + shift

    def gate(self, residual: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        # Compute only the gate rows, without retaining per-call state on the module.
        width = residual.shape[-1]
        gate = F.linear(
            F.silu(condition.to(self.projection.weight.dtype)),
            self.projection.weight[2 * width :],
            self.projection.bias[2 * width :],
        ).to(residual.dtype)
        return residual * (gate[:, None, :] if gate.ndim == 2 else gate)


class FlowTimeRMSNorm(nn.Module):
    """Pi0.5 AdaRMS: unweighted RMS normalization and a linear time modulation."""

    def __init__(self, hidden_size: int, *, residual_gate: bool = True) -> None:
        super().__init__()
        # The reference final norm discards gate; omit its unused projection rows.
        self.projection = nn.Linear(hidden_size, (3 if residual_gate else 2) * hidden_size)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, hidden_states: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = hidden_states.float()
        normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
        modulation = self.projection(condition.to(self.projection.weight.dtype))
        if modulation.ndim == 2:
            modulation = modulation[:, None, :]
        width = hidden_states.shape[-1]
        scale, shift = modulation[..., : 2 * width].float().chunk(2, dim=-1)
        return (normalized * (1 + scale) + shift).to(hidden_states.dtype)

    def gate(self, residual: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        width = residual.shape[-1]
        gate = self.projection(condition.to(self.projection.weight.dtype))[..., 2 * width :].to(
            residual.dtype
        )
        return residual * (gate[:, None, :] if gate.ndim == 2 else gate)


class SmolVLMWithExpertModel(nn.Module):
    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        load_vlm_weights: bool = True,
        train_expert_only: bool = True,
        freeze_vision_encoder: bool = False,
        attention_mode: str = "self_attn",
        num_expert_layers: int = -1,
        num_vlm_layers: int = -1,
        self_attn_every_n_layers: int = -1,
        expert_width_multiplier: float = 0.5,
        device: str = "auto",
        use_observation_delay_adarms: bool = False,
        use_observation_delay_adaln_zero: bool = False,
        use_noise_adarms: bool = False,
        use_tactile_adarms: bool = False,
        tactile_residual_delta: bool = False,
        use_tactile_cross_attention: bool = False,
        use_fm_tactile_kv_cache: bool = False,
        use_fm_tactile_kv_self_attention: bool = False,
        use_fm_tactile_serial_attention: bool = False,
        use_tactile_self_attention: bool = True,
        use_modality_count_bias: bool = False,
        fm_tactile_stop_gradient_to_vlm: bool = False,
        tactile_transformer_num_layers: int = 0,
        tactile_cls_reads_patches: bool = False,
        tactile_cls_in_suffix: bool = False,
    ):
        super().__init__()
        require_package("transformers", extra="smolvla")
        if load_vlm_weights:
            print(f"Loading  {model_id} weights ...")
            self.vlm = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype="bfloat16",
                low_cpu_mem_usage=True,
            )
            config = self.vlm.config
        else:
            config = AutoConfig.from_pretrained(model_id)
            self.vlm = SmolVLMForConditionalGeneration(config=config)
        self.processor = AutoProcessor.from_pretrained(model_id)
        if num_vlm_layers > 0:
            print(f"Reducing the number of VLM layers to {num_vlm_layers} ...")
            self.get_vlm_model().text_model.layers = self.get_vlm_model().text_model.layers[:num_vlm_layers]
        self.num_vlm_layers = len(self.get_vlm_model().text_model.layers)
        self.config = config
        # Smaller lm expert
        lm_expert_config = copy.deepcopy(config.text_config)
        hidden_size = lm_expert_config.hidden_size
        lm_expert_config.hidden_size = int(hidden_size * expert_width_multiplier)  # hidden_size // 2
        lm_expert_config.intermediate_size = get_intermediate_size(int(hidden_size * expert_width_multiplier))
        lm_expert_config.num_hidden_layers = self.num_vlm_layers
        if num_expert_layers > 0:
            assert len(self.get_vlm_model().text_model.layers) % num_expert_layers == 0, (
                f"Number of layers in the VLM {len(self.get_vlm_model().text_model.layers)} are not multiple of num_expert_layers {num_expert_layers}"
            )
            lm_expert_config.num_hidden_layers = num_expert_layers
        self.lm_expert = AutoModel.from_config(lm_expert_config)
        decoder_layer = type(self.lm_expert.layers[0])
        self.tactile_transformer_layers = nn.ModuleList(
            decoder_layer(lm_expert_config, layer_idx) for layer_idx in range(tactile_transformer_num_layers)
        )
        self.tactile_cls_reads_patches = tactile_cls_reads_patches
        self.tactile_cls_in_suffix = tactile_cls_in_suffix

        if use_noise_adarms:
            for layer in self.lm_expert.layers:
                layer.noise_adarms = nn.ModuleDict(
                    {branch: FlowTimeRMSNorm(lm_expert_config.hidden_size) for branch in ("attention", "mlp")}
                )
                # Reference AdaRMS replaces the learned static norm scale.
                layer.input_layernorm.requires_grad_(False)
                layer.post_attention_layernorm.requires_grad_(False)
            self.lm_expert.noise_adarms = FlowTimeRMSNorm(lm_expert_config.hidden_size, residual_gate=False)
            self.lm_expert.norm.requires_grad_(False)

        if use_observation_delay_adarms and not use_noise_adarms:
            for layer in self.lm_expert.layers:
                layer.observation_delay_adarms = nn.ModuleDict(
                    {
                        "attention": AdaptiveRMSNormModulation(lm_expert_config.hidden_size),
                        "mlp": AdaptiveRMSNormModulation(lm_expert_config.hidden_size),
                    }
                )

        if use_observation_delay_adaln_zero and not use_noise_adarms:
            for layer in self.lm_expert.layers:
                layer.observation_delay_adaln_zero = nn.ModuleDict(
                    {
                        "attention": AdaptiveRMSNormZeroModulation(lm_expert_config.hidden_size),
                        "mlp": AdaptiveRMSNormZeroModulation(lm_expert_config.hidden_size),
                    }
                )

        if use_tactile_adarms:
            for layer in self.lm_expert.layers:
                layer.tactile_residual_delta = tactile_residual_delta
                layer.tactile_adaln_zero = nn.ModuleDict(
                    {
                        branch: AdaptiveRMSNormZeroModulation(lm_expert_config.hidden_size)
                        for branch in ("attention", "mlp")
                    }
                )

        self.num_expert_layers = len(self.lm_expert.layers)
        self.self_attn_every_n_layers = self_attn_every_n_layers
        if "cross" in attention_mode:
            kv_width = lm_expert_config.num_key_value_heads * lm_expert_config.head_dim
            # Preserve saved projection shapes for legacy policies with fewer expert layers.
            expert_layers = self.lm_expert.layers
            if use_fm_tactile_kv_cache:
                _, expert_layers = self.get_model_layers([self.get_vlm_model().text_model, self.lm_expert])
            for layer_idx, expert_layer in enumerate(expert_layers):
                if expert_layer is None:
                    continue
                use_self_attention = self._uses_self_attention(layer_idx)
                if use_fm_tactile_kv_cache and (
                    use_fm_tactile_serial_attention
                    or use_fm_tactile_kv_self_attention
                    or not use_self_attention
                ):
                    expert_layer.tactile_kv_k = nn.Linear(
                        lm_expert_config.hidden_size, kv_width, bias=lm_expert_config.attention_bias
                    )
                    expert_layer.tactile_kv_v = nn.Linear(
                        lm_expert_config.hidden_size, kv_width, bias=lm_expert_config.attention_bias
                    )
                if use_fm_tactile_serial_attention:
                    hidden_size = lm_expert_config.hidden_size
                    query_width = lm_expert_config.num_attention_heads * lm_expert_config.head_dim
                    expert_layer.tactile_serial_norm = nn.RMSNorm(
                        hidden_size, eps=lm_expert_config.rms_norm_eps
                    )
                    expert_layer.tactile_serial_q = nn.Linear(
                        hidden_size, query_width, bias=lm_expert_config.attention_bias
                    )
                    expert_layer.tactile_serial_o = nn.Linear(
                        query_width, hidden_size, bias=lm_expert_config.attention_bias
                    )
                    nn.init.zeros_(expert_layer.tactile_serial_o.weight)
                    if expert_layer.tactile_serial_o.bias is not None:
                        nn.init.zeros_(expert_layer.tactile_serial_o.bias)
                if use_self_attention:
                    continue
                expert_layer.self_attn.k_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    kv_width,
                    bias=lm_expert_config.attention_bias,
                )
                expert_layer.self_attn.v_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    kv_width,
                    bias=lm_expert_config.attention_bias,
                )
                if use_tactile_cross_attention:
                    expert_layer.tactile_cross_k = nn.Linear(
                        lm_expert_config.hidden_size, kv_width, bias=lm_expert_config.attention_bias
                    )
                    expert_layer.tactile_cross_v = nn.Linear(
                        lm_expert_config.hidden_size, kv_width, bias=lm_expert_config.attention_bias
                    )
        if use_fm_tactile_kv_cache and not any(
            hasattr(layer, "tactile_kv_k") for layer in self.lm_expert.layers
        ):
            raise ValueError("use_fm_tactile_kv_cache requires at least one FM layer configured to read it")
        # Remove unused embed_tokens
        self.lm_expert.embed_tokens = None

        self.num_attention_heads = self.config.text_config.num_attention_heads
        self.num_key_value_heads = self.config.text_config.num_key_value_heads

        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_mode = attention_mode
        self.use_modality_count_bias = use_modality_count_bias
        self.use_tactile_self_attention = use_tactile_self_attention
        self.use_fm_tactile_serial_attention = use_fm_tactile_serial_attention
        self.fm_tactile_stop_gradient_to_vlm = fm_tactile_stop_gradient_to_vlm
        self.expert_hidden_size = lm_expert_config.hidden_size
        self.set_requires_grad()

    def get_vlm_model(self):
        return self.vlm.model

    def set_requires_grad(self):
        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()
            for params in self.get_vlm_model().vision_model.parameters():
                params.requires_grad = False
        if self.train_expert_only:
            self.vlm.eval()
            for params in self.vlm.parameters():
                params.requires_grad = False
        else:
            # To avoid unused params issue with distributed training
            last_layers = [self.num_vlm_layers - 1]
            if (
                self.num_vlm_layers != self.num_expert_layers
                and self.num_vlm_layers % self.num_expert_layers == 0
            ):
                last_layers.append(self.num_vlm_layers - 2)
            frozen_layers = [
                "lm_head",
                "text_model.norm.weight",
            ]
            for layer in last_layers:
                frozen_layers.append(f"text_model.layers.{layer}.")

            unmatched_patterns = set(frozen_layers)
            for name, params in self.vlm.named_parameters():
                matched_patterns = [k for k in frozen_layers if k in name]
                if matched_patterns:
                    params.requires_grad = False
                    unmatched_patterns.difference_update(matched_patterns)
            if unmatched_patterns:
                raise RuntimeError(
                    "Some frozen layer patterns matched no VLM parameters, so the corresponding layers "
                    "would silently remain trainable (parameter naming may have changed in transformers): "
                    f"{sorted(unmatched_patterns)}"
                )
        # To avoid unused params issue with distributed training
        for name, params in self.lm_expert.named_parameters():
            if "lm_head" in name:
                params.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)

        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()

        if self.train_expert_only:
            self.vlm.eval()

    def embed_image(self, image: torch.Tensor):
        patch_attention_mask = None
        # Get sequence from the vision encoder
        image_hidden_states = (
            self.get_vlm_model()
            .vision_model(
                pixel_values=image.to(dtype=self.get_vlm_model().vision_model.dtype),
                patch_attention_mask=patch_attention_mask,
            )
            .last_hidden_state
        )
        # Modality projection & resampling
        image_hidden_states = self.get_vlm_model().connector(image_hidden_states)
        return image_hidden_states

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.get_vlm_model().text_model.get_input_embeddings()(tokens)

    @staticmethod
    def _merge_noise_condition(
        noise_condition: torch.Tensor, delay_condition: torch.Tensor | None
    ) -> torch.Tensor:
        if delay_condition is None:
            return noise_condition
        if noise_condition.ndim == 3 and delay_condition.ndim == 2:
            delay_condition = delay_condition[:, None, :]
        return noise_condition + delay_condition

    @staticmethod
    def _conditioned_norm(
        layer: nn.Module,
        hidden_states: torch.Tensor,
        condition: torch.Tensor | None,
        branch: str,
        noise_condition: torch.Tensor | None = None,
        delay_modulation_mask: torch.Tensor | None = None,
        tactile_condition: torch.Tensor | None = None,
        tactile_modulation_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm = layer.input_layernorm if branch == "attention" else layer.post_attention_layernorm
        if noise_condition is not None:
            combined = SmolVLMWithExpertModel._merge_noise_condition(noise_condition, condition)
            normalized = layer.noise_adarms[branch](hidden_states, combined)
        else:
            normalized = norm(hidden_states)
        if condition is not None and noise_condition is None:
            modulations = (
                layer.observation_delay_adaln_zero
                if hasattr(layer, "observation_delay_adaln_zero")
                else layer.observation_delay_adarms
            )
            modulated = modulations[branch](normalized, condition)
            normalized = (
                torch.where(delay_modulation_mask[:, None, None], modulated, normalized)
                if delay_modulation_mask is not None
                else modulated
            )
        if tactile_condition is not None:
            modulated = layer.tactile_adaln_zero[branch](normalized, tactile_condition)
            normalized = (
                torch.where(tactile_modulation_mask, modulated, normalized)
                if tactile_modulation_mask is not None
                else modulated
            )
        return normalized

    @staticmethod
    def _conditioned_residual(
        layer: nn.Module,
        residual: torch.Tensor,
        condition: torch.Tensor | None,
        branch: str,
        noise_condition: torch.Tensor | None = None,
        delay_modulation_mask: torch.Tensor | None = None,
        tactile_condition: torch.Tensor | None = None,
        tactile_modulation_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gated = None
        if noise_condition is not None:
            combined = SmolVLMWithExpertModel._merge_noise_condition(noise_condition, condition)
            gated = layer.noise_adarms[branch].gate(residual, combined)
        elif condition is not None and hasattr(layer, "observation_delay_adaln_zero"):
            gated = layer.observation_delay_adaln_zero[branch].gate(residual, condition)
            if delay_modulation_mask is not None:
                gated = torch.where(delay_modulation_mask[:, None, None], gated, residual)
        base = residual if gated is None else gated
        if tactile_condition is None:
            return base

        tactile_gated = layer.tactile_adaln_zero[branch].gate(residual, tactile_condition)
        # Sum independent residual gates to preserve gradients to each gate.
        if gated is not None or layer.tactile_residual_delta:
            tactile_gated = base + tactile_gated
        return (
            torch.where(tactile_modulation_mask, tactile_gated, base)
            if tactile_modulation_mask is not None
            else tactile_gated
        )

    @staticmethod
    def _modality_count_bias(
        attention_mask: torch.Tensor,
        *,
        prefix_key_count: int,
        auxiliary_key_count: int,
        fm_query_start: int = 0,
    ) -> torch.Tensor:
        """Build -log(n_visible) per query for prefix, tactile+delay and action keys.

        Groups occupy contiguous key ranges. CA0 belongs to the action group.
        VLM query rows receive zero bias; empty groups have no visible entries.
        """
        fm_mask = attention_mask[:, fm_query_start:]
        boundary = prefix_key_count + auxiliary_key_count
        groups = (
            fm_mask[..., :prefix_key_count],
            fm_mask[..., prefix_key_count:boundary],
            fm_mask[..., boundary:],
        )
        parts = []
        for group in groups:
            count = group.sum(dim=-1, keepdim=True).clamp_min(1).float()
            parts.append(-count.log().expand_as(group))
        bias = torch.cat(parts, dim=-1)
        return F.pad(bias, (0, 0, fm_query_start, 0))

    def _attend_with_detached_tactile_prefix(
        self,
        attention_mask: torch.Tensor,
        batch_size: int,
        head_dim: int,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attention_bias: torch.Tensor | None,
        tactile_query_start: int,
        tactile_token_count: int,
        tactile_keys: torch.Tensor,
        tactile_values: torch.Tensor,
    ) -> torch.Tensor:
        """Use the detached prefix only on FM tactile query rows."""
        attention = self.get_attention_interface()
        end = tactile_query_start + tactile_token_count
        groups = (
            (slice(0, tactile_query_start), keys, values),
            (slice(tactile_query_start, end), tactile_keys, tactile_values),
            (slice(end, queries.shape[1]), keys, values),
        )
        outputs = [
            attention(
                attention_mask[:, rows],
                batch_size,
                head_dim,
                queries[:, rows],
                group_keys,
                group_values,
                attention_bias[:, rows] if attention_bias is not None else None,
            )
            for rows, group_keys, group_values in groups
            if rows.start < rows.stop
        ]
        return torch.cat(outputs, dim=1)

    @staticmethod
    def _insert_tactile_kv(
        keys: torch.Tensor,
        values: torch.Tensor,
        attention_mask: torch.Tensor,
        attention_bias: torch.Tensor | None,
        tactile_kv: tuple[torch.Tensor, torch.Tensor],
        receivers: torch.Tensor,
        key_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        tactile_keys, tactile_values = tactile_kv
        num_tactile_keys = tactile_keys.shape[1]
        prefix_query_count = attention_mask.shape[1] - receivers.shape[0]
        visible = F.pad(receivers, (prefix_query_count, 0))[None, :, None].expand(
            attention_mask.shape[0], -1, num_tactile_keys
        )
        keys = torch.cat([keys[:, :key_index], tactile_keys, keys[:, key_index:]], dim=1)
        values = torch.cat([values[:, :key_index], tactile_values, values[:, key_index:]], dim=1)
        attention_mask = torch.cat(
            [attention_mask[..., :key_index], visible, attention_mask[..., key_index:]], dim=-1
        )
        if attention_bias is not None:
            zeros = attention_bias.new_zeros((*attention_bias.shape[:-1], num_tactile_keys))
            attention_bias = torch.cat(
                [attention_bias[..., :key_index], zeros, attention_bias[..., key_index:]], dim=-1
            )
        return keys, values, attention_mask, attention_bias

    def forward_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        attention_bias,
        batch_size,
        head_dim,
        use_cache: bool = True,
        past_key_values: "DynamicCache | None" = None,
        expert_condition: torch.Tensor | None = None,
        noise_condition: torch.Tensor | None = None,
        delay_modulation_mask: torch.Tensor | None = None,
        tactile_condition: torch.Tensor | None = None,
        tactile_modulation_mask: torch.Tensor | None = None,
        auxiliary_token_count: int = 0,
        tactile_token_index: int | None = None,
        tactile_token_count: int = 1,
        tactile_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        tactile_kv_receivers: torch.Tensor | None = None,
    ) -> "tuple[list[torch.Tensor], DynamicCache | None]":
        query_states = []
        key_states = []
        value_states = []
        for i, hidden_states in enumerate(inputs_embeds):
            layer = model_layers[i][layer_idx]
            if hidden_states is None or layer is None:
                continue
            hidden_states = self._conditioned_norm(
                layer,
                hidden_states,
                expert_condition if i == 1 else None,
                "attention",
                noise_condition if i == 1 else None,
                delay_modulation_mask if i == 1 else None,
                tactile_condition if i == 1 else None,
                tactile_modulation_mask if i == 1 else None,
            )

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            query_states.append(query_state)
            key_states.append(key_state)
            value_states.append(value_state)

        # B,L,H,D with L sequence length, H number of heads, D head dim
        # concatenate on the number of embeddings/tokens
        query_states = torch.cat(query_states, dim=1)
        key_states = torch.cat(key_states, dim=1)
        value_states = torch.cat(value_states, dim=1)
        seq_len = query_states.shape[1]
        if seq_len < position_ids.shape[1]:
            _position_ids = position_ids[:, :seq_len]
            _attention_mask = attention_mask[:, :seq_len, :seq_len]
            _attention_bias = attention_bias[:, :seq_len, :seq_len] if attention_bias is not None else None
        else:
            _position_ids = position_ids
            _attention_mask = attention_mask
            _attention_bias = attention_bias

        attention_mask_ = _attention_mask
        position_ids_ = _position_ids

        query_states = apply_rope(query_states, position_ids_)
        key_states = apply_rope(key_states, position_ids_)

        if use_cache:
            if past_key_values is None:
                raise ValueError(
                    "`use_cache=True` requires a `past_key_values` cache (forward() creates one on prefill)."
                )
            # `DynamicCache` stores tensors as [batch, heads, seq, head_dim]; this module works with
            # [batch, seq, heads, head_dim]. During prefix prefill this stores the (post-RoPE) K/V and
            # returns them unchanged; during denoising it appends the suffix K/V and returns
            # [prefix; suffix], exactly like the previous hand-rolled dict cache.
            key_states, value_states = past_key_values.update(
                key_states.transpose(1, 2), value_states.transpose(1, 2), layer_idx
            )
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)

        suffix_length = (
            inputs_embeds[1].shape[1]
            if inputs_embeds[1] is not None and model_layers[1][layer_idx] is not None
            else 0
        )
        prefix_length = key_states.shape[1] - suffix_length
        if not self.use_tactile_self_attention and tactile_token_index is not None and suffix_length:
            query_start = query_states.shape[1] - suffix_length
            tactile_end = tactile_token_index + tactile_token_count
            # Keep tactile's own time mask and prefix reads. Only action/CA0
            # reads of live tactile are disabled, on this layer's private mask.
            attention_mask_ = attention_mask_.clone()
            attention_mask_[
                :,
                query_start + tactile_end :,
                prefix_length + tactile_token_index : prefix_length + tactile_end,
            ] = False

        if tactile_kv is not None and suffix_length:
            assert tactile_kv_receivers is not None
            # Keep the extra keys with the auxiliary group and outside the reusable VLM cache.
            key_states, value_states, attention_mask_, _attention_bias = self._insert_tactile_kv(
                key_states,
                value_states,
                attention_mask_,
                _attention_bias,
                tactile_kv,
                tactile_kv_receivers,
                prefix_length + auxiliary_token_count,
            )
            auxiliary_token_count += tactile_kv[0].shape[1]

        if self.use_modality_count_bias and suffix_length:
            count_bias = self._modality_count_bias(
                attention_mask_,
                prefix_key_count=prefix_length,
                auxiliary_key_count=auxiliary_token_count,
                fm_query_start=query_states.shape[1] - suffix_length,
            )
            _attention_bias = count_bias if _attention_bias is None else _attention_bias + count_bias
        if (
            self.fm_tactile_stop_gradient_to_vlm
            and torch.is_grad_enabled()
            and tactile_token_index is not None
            and suffix_length
        ):
            att_output = self._attend_with_detached_tactile_prefix(
                attention_mask_,
                batch_size,
                head_dim,
                query_states,
                key_states,
                value_states,
                _attention_bias,
                query_states.shape[1] - suffix_length + tactile_token_index,
                tactile_token_count,
                torch.cat([key_states[:, :prefix_length].detach(), key_states[:, prefix_length:]], dim=1),
                torch.cat([value_states[:, :prefix_length].detach(), value_states[:, prefix_length:]], dim=1),
            )
        else:
            att_output = self.get_attention_interface()(
                attention_mask_, batch_size, head_dim, query_states, key_states, value_states, _attention_bias
            )
        return [att_output], past_key_values

    def forward_cross_attn_layer(
        self,
        model_layers,
        inputs_embeds,
        layer_idx,
        position_ids,
        attention_mask,
        attention_bias,
        batch_size,
        head_dim,
        use_cache: bool = True,
        past_key_values: "DynamicCache | None" = None,
        expert_condition: torch.Tensor | None = None,
        noise_condition: torch.Tensor | None = None,
        delay_modulation_mask: torch.Tensor | None = None,
        tactile_condition: torch.Tensor | None = None,
        tactile_modulation_mask: torch.Tensor | None = None,
        tactile_token_index: int | None = None,
        tactile_token_count: int = 1,
        tactile_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        tactile_kv_receivers: torch.Tensor | None = None,
    ) -> "tuple[list[torch.Tensor], DynamicCache | None]":
        attention_interface = self.get_attention_interface()

        att_outputs = []
        assert len(inputs_embeds) == 2 or (use_cache and past_key_values is not None), (
            f"Both len(inputs_embeds) == {len(inputs_embeds)} and past_key_values is {past_key_values}"
        )

        if len(inputs_embeds) == 2 and not past_key_values:
            # Prefix attention
            seq_len = inputs_embeds[0].shape[1]
            position_id, expert_position_id = position_ids[:, :seq_len], position_ids[:, seq_len:]
            prefix_attention_mask = attention_mask[:, :seq_len, :seq_len]
            prefix_attention_bias = (
                attention_bias[:, :seq_len, :seq_len] if attention_bias is not None else None
            )

            layer = model_layers[0][layer_idx]

            hidden_states = layer.input_layernorm(inputs_embeds[0])

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            # B,L,H,D with L sequence length, H number of heads, D head dim
            query_states = apply_rope(query_state, position_id)
            key_states = apply_rope(key_state, position_id)

            att_output = attention_interface(
                prefix_attention_mask,
                batch_size,
                head_dim,
                query_states,
                key_states,
                value_states,
                prefix_attention_bias,
            )
            att_outputs.append(att_output)
        else:
            expert_position_id = position_ids

        if use_cache and past_key_values is not None:
            # Cross-attention layers never fill the cache themselves: during the prefix prefill every
            # layer goes through `forward_attn_layer`, which stores the (post-RoPE) VLM K/V for this
            # layer index. Here we only read them back (no concatenation: the expert cross-attends to
            # the fixed prefix). `DynamicCache` stores [batch, heads, seq, head_dim]; transpose back.
            key_states = past_key_values.layers[layer_idx].keys.transpose(1, 2)
            value_states = past_key_values.layers[layer_idx].values.transpose(1, 2)

        # Expert
        expert_layer = model_layers[1][layer_idx]
        if expert_layer is not None:
            expert_hidden_states = self._conditioned_norm(
                expert_layer,
                inputs_embeds[1],
                expert_condition,
                "attention",
                noise_condition,
                delay_modulation_mask,
                tactile_condition,
                tactile_modulation_mask,
            )

            expert_input_shape = expert_hidden_states.shape[:-1]
            expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)

            expert_hidden_states = expert_hidden_states.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
            expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)

            # reshape (not view): K/V read back from the cache are transposed, hence non-contiguous
            _key_states = key_states.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).reshape(
                *key_states.shape[:2], -1
            )
            expert_key_states = expert_layer.self_attn.k_proj(_key_states).view(
                *_key_states.shape[:-1], -1, expert_layer.self_attn.head_dim
            )  # k_proj should have same dim as kv

            _value_states = value_states.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).reshape(
                *value_states.shape[:2], -1
            )
            expert_value_states = expert_layer.self_attn.v_proj(_value_states).view(
                *_value_states.shape[:-1], -1, expert_layer.self_attn.head_dim
            )

            expert_position_id = cross_attention_position_ids(
                expert_position_id,
                cls_start=tactile_token_index or 0,
                cls_count=tactile_token_count
                if self.tactile_cls_in_suffix and tactile_token_index is not None
                else 0,
            )
            expert_attention_mask = attention_mask[
                :, -inputs_embeds[1].shape[1] :, : expert_key_states.shape[1] :
            ]  # take into account kv
            expert_attention_bias = (
                attention_bias[:, -inputs_embeds[1].shape[1] :, : expert_key_states.shape[1] :]
                if attention_bias is not None
                else None
            )

            prefix_key_count = expert_key_states.shape[1]
            if tactile_token_index is not None and hasattr(expert_layer, "tactile_cross_k"):
                if (
                    tactile_token_count < 1
                    or not 0 <= tactile_token_index < expert_hidden_states.shape[1] - tactile_token_count
                ):
                    raise ValueError("tactile_token_index must precede the action suffix")
                tactile_end = tactile_token_index + tactile_token_count
                tactile_hidden = expert_hidden_states[:, tactile_token_index:tactile_end]
                tactile_key = expert_layer.tactile_cross_k(tactile_hidden).view(
                    batch_size, tactile_token_count, -1, expert_layer.self_attn.head_dim
                )
                tactile_value = expert_layer.tactile_cross_v(tactile_hidden).view(
                    batch_size, tactile_token_count, -1, expert_layer.self_attn.head_dim
                )
                tactile_key = apply_rope(tactile_key, expert_position_id[:, tactile_token_index:tactile_end])
                expert_key_states = torch.cat([expert_key_states, tactile_key], dim=1)
                expert_value_states = torch.cat([expert_value_states, tactile_value], dim=1)
                # Reuse the suffix mask for tactile history and action receivers.
                tactile_visible = attention_mask[
                    :,
                    -expert_hidden_states.shape[1] :,
                    prefix_key_count + tactile_token_index : prefix_key_count + tactile_end,
                ]
                expert_attention_mask = torch.cat([expert_attention_mask, tactile_visible], dim=-1)
                if expert_attention_bias is not None:
                    expert_attention_bias = F.pad(expert_attention_bias, (0, tactile_token_count))
                # These K/V are transient: never append them to the VLM cache.

            if tactile_kv is not None:
                assert tactile_kv_receivers is not None
                expert_key_states, expert_value_states, expert_attention_mask, expert_attention_bias = (
                    self._insert_tactile_kv(
                        expert_key_states,
                        expert_value_states,
                        expert_attention_mask,
                        expert_attention_bias,
                        tactile_kv,
                        tactile_kv_receivers,
                        expert_key_states.shape[1],
                    )
                )

            if self.use_modality_count_bias:
                count_bias = self._modality_count_bias(
                    expert_attention_mask,
                    prefix_key_count=prefix_key_count,
                    auxiliary_key_count=expert_key_states.shape[1] - prefix_key_count,
                )
                expert_attention_bias = (
                    count_bias if expert_attention_bias is None else expert_attention_bias + count_bias
                )
            expert_query_states = apply_rope(expert_query_state, expert_position_id)

            if (
                self.fm_tactile_stop_gradient_to_vlm
                and torch.is_grad_enabled()
                and tactile_token_index is not None
                and (_key_states.requires_grad or _value_states.requires_grad)
            ):
                # The expert's K/V projections still learn from the tactile rows.
                tactile_prefix_keys = expert_layer.self_attn.k_proj(_key_states.detach()).reshape_as(
                    expert_key_states[:, :prefix_key_count]
                )
                tactile_prefix_values = expert_layer.self_attn.v_proj(_value_states.detach()).reshape_as(
                    expert_value_states[:, :prefix_key_count]
                )
                att_output = self._attend_with_detached_tactile_prefix(
                    expert_attention_mask,
                    batch_size,
                    head_dim,
                    expert_query_states,
                    expert_key_states,
                    expert_value_states,
                    expert_attention_bias,
                    tactile_token_index,
                    tactile_token_count,
                    torch.cat([tactile_prefix_keys, expert_key_states[:, prefix_key_count:]], dim=1),
                    torch.cat([tactile_prefix_values, expert_value_states[:, prefix_key_count:]], dim=1),
                )
            else:
                att_output = attention_interface(
                    expert_attention_mask,
                    batch_size,
                    head_dim,
                    expert_query_states,
                    expert_key_states,
                    expert_value_states,
                    expert_attention_bias,
                )
            att_outputs.append(att_output)
        else:
            att_outputs.append(None)

        # att_output = att_output.to(dtype=models[i].dtype)
        return att_outputs, past_key_values

    def get_model_layers(self, models: list) -> list:
        vlm_layers = []
        expert_layers = []
        multiple_of = self.num_vlm_layers // self.num_expert_layers
        for i in range(self.num_vlm_layers):
            if multiple_of > 0 and i > 0 and i % multiple_of != 0:
                expert_layer = None
            else:
                expert_layer_index = i // multiple_of if multiple_of > 0 else i
                expert_layer = models[1].layers[expert_layer_index]
            vlm_layers.append(models[0].layers[i])
            expert_layers.append(expert_layer)
        return [vlm_layers, expert_layers]

    def _uses_self_attention(self, layer_idx: int) -> bool:
        return self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0

    def fuse_tactile_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run FM-style decoder blocks over each frame's tactile tokens."""
        # Learned patch embeddings supply spatial position. FM applies temporal RoPE after K/V projection.
        shape = (1, tokens.shape[1], self.config.text_config.head_dim)
        position_embeddings = (tokens.new_ones(shape), tokens.new_zeros(shape))
        attention_mask = None
        if self.tactile_cls_reads_patches:
            token_count = tokens.shape[1]
            attention_mask = tokens.new_zeros((1, 1, token_count, token_count))
            attention_mask[..., 1:, 0] = -torch.inf
        for layer in self.tactile_transformer_layers:
            tokens = layer(
                tokens,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                is_causal=False,
            )
        return tokens

    def project_tactile_kv(
        self,
        tokens: torch.Tensor,
        *,
        cross_position_ids: torch.Tensor,
        self_position_ids: torch.Tensor,
        cross_only_token_count: int = 0,
    ) -> TactileKVCache:
        """Build per-layer FM K/V from encoder tokens and rotate K once."""
        _, expert_layers = self.get_model_layers([self.get_vlm_model().text_model, self.lm_expert])
        cache: TactileKVCache = {}
        for layer_idx, layer in enumerate(expert_layers):
            if layer is None or not hasattr(layer, "tactile_kv_k"):
                continue
            layer_tokens = tokens
            position_ids = cross_position_ids
            if not self.use_fm_tactile_serial_attention and self._uses_self_attention(layer_idx):
                position_ids = self_position_ids
                if cross_only_token_count:
                    layer_tokens = tokens[:, :-cross_only_token_count]
                    position_ids = position_ids[:, :-cross_only_token_count]
            head_shape = (*layer_tokens.shape[:2], -1, layer.self_attn.head_dim)
            keys = layer.tactile_kv_k(layer_tokens.to(layer.tactile_kv_k.weight.dtype)).view(head_shape)
            values = layer.tactile_kv_v(layer_tokens.to(layer.tactile_kv_v.weight.dtype)).view(head_shape)
            cache[layer_idx] = (apply_rope(keys, position_ids), values)
        return cache

    def _serial_tactile_attention(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        tactile_kv: tuple[torch.Tensor, torch.Tensor],
        receivers: torch.Tensor,
    ) -> torch.Tensor:
        keys, values = tactile_kv
        batch_size, query_count, _ = hidden_states.shape
        head_dim = keys.shape[-1]
        normalized = layer.tactile_serial_norm(hidden_states)
        queries = layer.tactile_serial_q(normalized.to(layer.tactile_serial_q.weight.dtype))
        queries = apply_rope(queries.reshape(batch_size, query_count, -1, head_dim), positions)
        mask = receivers[None, :, None].expand(batch_size, query_count, keys.shape[1])
        attended = self.get_attention_interface()(mask, batch_size, head_dim, queries, keys, values, None)
        residual = layer.tactile_serial_o(attended.to(layer.tactile_serial_o.weight.dtype))
        return residual.masked_fill(~receivers[None, :, None], 0).to(hidden_states.dtype)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: "DynamicCache | None" = None,
        inputs_embeds: list[torch.Tensor | None] | None = None,
        use_cache: bool | None = None,
        attention_bias: torch.Tensor | None = None,
        expert_condition: torch.Tensor | None = None,
        noise_condition: torch.Tensor | None = None,
        delay_modulation_mask: torch.Tensor | None = None,
        tactile_condition: torch.Tensor | None = None,
        tactile_token_index: int | None = None,
        tactile_token_count: int = 1,
        auxiliary_token_count: int = 0,
        tactile_modulation_mask: torch.Tensor | None = None,
        tactile_kv_cache: TactileKVCache | None = None,
        tactile_kv_receivers: torch.Tensor | None = None,
    ):
        if inputs_embeds is None:
            raise ValueError(
                "`inputs_embeds` is required: pass the [prefix, suffix] embeddings (either may be None)."
            )
        # `None` means "no cache", like `False`.
        use_cache = bool(use_cache)
        models = [self.get_vlm_model().text_model, self.lm_expert]
        model_layers = self.get_model_layers(models)
        for hidden_states in inputs_embeds:
            # TODO this is very inefficient
            # dtype is always the same, batch size too (if > 1 len)
            # device could be trickier in multi gpu edge cases but that's it
            if hidden_states is None:
                continue
            batch_size = hidden_states.shape[0]

        # Prefix prefill: no cache was passed, so create one and fill it (every layer runs
        # self-attention over the prefix). When a filled cache is passed (denoising), layers
        # read from it instead.
        fill_kv_cache = use_cache and past_key_values is None
        if fill_kv_cache:
            past_key_values = DynamicCache()

        serial_positions = None
        if self.use_fm_tactile_serial_attention and tactile_kv_cache:
            assert tactile_kv_receivers is not None and position_ids is not None
            serial_positions = cross_attention_position_ids(
                position_ids[:, -tactile_kv_receivers.numel() :],
                cls_start=tactile_token_index or 0,
                cls_count=tactile_token_count
                if self.tactile_cls_in_suffix and tactile_token_index is not None
                else 0,
            )

        # RMSNorm
        num_layers = self.num_vlm_layers
        head_dim = self.vlm.config.text_config.head_dim
        for layer_idx in range(num_layers):
            tactile_kv = tactile_kv_cache.get(layer_idx) if tactile_kv_cache is not None else None
            main_tactile_kv = None if self.use_fm_tactile_serial_attention else tactile_kv
            if fill_kv_cache or "cross" not in self.attention_mode or self._uses_self_attention(layer_idx):
                att_outputs, past_key_values = self.forward_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    attention_bias,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    past_key_values=past_key_values,
                    expert_condition=expert_condition,
                    noise_condition=noise_condition,
                    delay_modulation_mask=delay_modulation_mask,
                    tactile_condition=tactile_condition,
                    tactile_modulation_mask=tactile_modulation_mask,
                    auxiliary_token_count=auxiliary_token_count,
                    tactile_token_index=tactile_token_index,
                    tactile_token_count=tactile_token_count,
                    tactile_kv=main_tactile_kv,
                    tactile_kv_receivers=tactile_kv_receivers,
                )
            else:
                att_outputs, past_key_values = self.forward_cross_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    attention_bias,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    past_key_values=past_key_values,
                    expert_condition=expert_condition,
                    noise_condition=noise_condition,
                    delay_modulation_mask=delay_modulation_mask,
                    tactile_condition=tactile_condition,
                    tactile_modulation_mask=tactile_modulation_mask,
                    tactile_token_index=tactile_token_index,
                    tactile_token_count=tactile_token_count,
                    tactile_kv=main_tactile_kv,
                    tactile_kv_receivers=tactile_kv_receivers,
                )
            outputs_embeds = []
            start = 0
            for i, hidden_states in enumerate(inputs_embeds):
                layer = model_layers[i][layer_idx]
                att_output = (
                    att_outputs[i] if i < len(att_outputs) else att_outputs[0]
                )  # in case of self_attn
                if hidden_states is not None:
                    if layer is None:
                        outputs_embeds.append(hidden_states)
                        continue
                    end = start + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    att_out = att_output[:, start:end]
                    out_emb = layer.self_attn.o_proj(att_out)
                    condition = expert_condition if i == 1 else None
                    time_condition = noise_condition if i == 1 else None
                    out_emb = self._conditioned_residual(
                        layer,
                        out_emb,
                        condition,
                        "attention",
                        time_condition,
                        delay_modulation_mask if i == 1 else None,
                        tactile_condition if i == 1 else None,
                        tactile_modulation_mask if i == 1 else None,
                    )

                    out_emb += hidden_states
                    if i == 1 and serial_positions is not None and tactile_kv is not None:
                        assert tactile_kv_receivers is not None
                        out_emb = out_emb + self._serial_tactile_attention(
                            layer, out_emb, serial_positions, tactile_kv, tactile_kv_receivers
                        )
                    after_first_residual = out_emb.clone()

                    out_emb = self._conditioned_norm(
                        layer,
                        out_emb,
                        condition,
                        "mlp",
                        time_condition,
                        delay_modulation_mask if i == 1 else None,
                        tactile_condition if i == 1 else None,
                        tactile_modulation_mask if i == 1 else None,
                    )
                    out_emb = layer.mlp(out_emb)
                    out_emb = self._conditioned_residual(
                        layer,
                        out_emb,
                        condition,
                        "mlp",
                        time_condition,
                        delay_modulation_mask if i == 1 else None,
                        tactile_condition if i == 1 else None,
                        tactile_modulation_mask if i == 1 else None,
                    )

                    out_emb += after_first_residual

                    outputs_embeds.append(out_emb)

                    start = end if len(att_outputs) == 1 else 0
                else:
                    outputs_embeds.append(None)

            inputs_embeds = outputs_embeds

        # final norm
        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):
            if hidden_states is not None:
                out_emb = (
                    self.lm_expert.noise_adarms(
                        hidden_states, self._merge_noise_condition(noise_condition, expert_condition)
                    )
                    if i == 1 and noise_condition is not None
                    else models[i].norm(hidden_states)
                )
                outputs_embeds.append(out_emb)
            else:
                outputs_embeds.append(None)
        return outputs_embeds, past_key_values

    def get_attention_interface(self):
        attention_interface = self.eager_attention_forward
        return attention_interface

    def eager_attention_forward(
        self,
        attention_mask,
        batch_size,
        head_dim,
        query_states,
        key_states,
        value_states,
        attention_bias=None,
    ):
        num_att_heads = self.num_attention_heads
        num_key_value_heads = self.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        key_states = key_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim
        )
        value_states = value_states.reshape(
            batch_size, sequence_length, num_key_value_heads * num_key_value_groups, head_dim
        )

        # Attention here is upcasted to float32 to match the original eager implementation.
        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        att_weights *= head_dim**-0.5

        att_weights = att_weights.to(dtype=torch.float32)
        if attention_bias is not None:
            att_weights = att_weights + attention_bias[:, None, :, :].to(dtype=att_weights.dtype)
        big_neg = torch.finfo(att_weights.dtype).min  # -2.3819763e38  # See gemma/modules.py
        masked_att_weights = torch.where(attention_mask[:, None, :, :], att_weights, big_neg)
        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        # A query with no visible keys must return zero, rather than averaging
        # every masked value. This occurs for isolated T in prefix-only cross layers.
        probs = probs.masked_fill(~attention_mask[:, None, :, :], 0)
        probs = probs.to(dtype=value_states.dtype)

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))

        att_output = att_output.permute(0, 2, 1, 3)
        # we use -1 because sequence length can change
        att_output = att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)

        return att_output
