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

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from lerobot.utils.feature_utils import dataset_to_policy_features

from ..rtc.configuration_rtc import RTCConfig

FM_TACTILE_SUMMARY_OFFSETS = (0, 5, 10, 15)


def validate_streaming_window_size(window_size: int, streaming_chunk_size: int) -> None:
    """Check the number of head positions integrated per FM invocation."""
    if type(window_size) is not int or not 1 <= window_size <= streaming_chunk_size:
        raise ValueError(f"streaming_window_size must be an integer in [1, {streaming_chunk_size}]")


@PreTrainedConfig.register_subclass("smolvla")
@dataclass
class SmolVLAConfig(PreTrainedConfig):
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    # Research-time streaming controls shared with the Pi05 experiments.
    # ``mask`` and ``bidirectional`` use the same action-block visibility rule
    # as the reference implementation; ``causal`` advances attention at every
    # streaming chunk boundary. ``random_gate`` samples a continuous gate in
    # training and adds its log as an inter-chunk attention bias. Inference
    # uses bidirectional attention for this mode.
    streaming: bool = False
    streaming_chunk_size: int = 5
    streaming_attention_mode: str = "bidirectional"
    streaming_constant_weight: float = 0.2
    streaming_chunk_wise_weight: float = 0.8

    # Concatenate the FM timestep encoding with action embeddings before the MLP.
    # Disabling this removes the explicit time condition, not action noising.
    use_noise_embedding: bool = True
    # Pi0.5 flow-time AdaRMS: per-token scale/shift, residual gates and final norm.
    use_noise_adarms: bool = False
    # FM logits subtract log(visible key count) for prefix/action/tactile+delay groups.
    use_modality_count_bias: bool = False

    # Observation-delay conditioning. The values are discrete chunk/token
    # counts and are sampled by the policy during training when the dataset
    # does not provide explicit delay fields.
    observation_delay_max_chunks: int = 0
    observation_delay_max_tokens: int = 0
    # Encode each action's age d+i with sinusoidal features followed by an MLP.
    # False preserves the original scalar/table encoding for existing checkpoints.
    use_observation_delay_sincos: bool = False
    use_observation_delay_embedding: bool = False
    # Per-expert-layer scale/shift after the attention and MLP RMSNorms.
    use_observation_delay_adarms: bool = False
    # Keep pretrained RMSNorm; add scale/shift and zero-initialized residual gates.
    use_observation_delay_adaln_zero: bool = False
    # At d=0, bypass Zero scale/shift and use residual gate=1 for every action.
    observation_delay_zero_bypass: bool = False
    # Add FM delay tokens: one shared token, or one per action with sin/cos encoding.
    use_observation_delay_token: bool = False

    # Tactile conditioning. The feature names are intentionally configurable
    # because UniVTAC datasets use both dotted and flat naming conventions.
    use_tactile: bool = False
    # "image_size" scales marker x/y by 320/240 before the model sees them.
    tactile_normalization: Literal["legacy", "image_size"] = "legacy"
    # Subtract the preprocessed baseline from the preprocessed current coordinates.
    use_tactile_delta: bool = False
    # Feed only the preprocessed current coordinates to the tactile encoder.
    use_tactile_current_only: bool = False
    # Horizontally reflect the right UniVTAC marker grid into the left finger's axes.
    use_tactile_mirror: bool = False
    # One token per finger, with shared per-branch encoder and learned finger IDs.
    use_tactile_finger_tokens: bool = False
    # Six joint left/right marker patches per FM tactile frame.
    use_fm_tactile_patch_tokens: bool = False
    # Prepend an independently encoded full-grid token to each frame's patch tokens.
    use_fm_tactile_global_token: bool = False
    # Fuse each frame's patches and a learned CLS with a tactile self-attention encoder.
    use_fm_tactile_transformer: bool = False
    fm_tactile_transformer_num_layers: int = 1
    fm_tactile_cls_injection: Literal["joint_kv", "token", "cross_attention", "adaln"] = "joint_kv"
    fm_tactile_cls_attention: Literal["bidirectional", "cls_reads_patches"] = "bidirectional"
    # Include cached CLS alongside patch K/V in the FM self-attention layers.
    use_fm_tactile_cls_kv_self_attention: bool = False
    # Legacy option name: per-layer RMSNorm scale/shift and zero residual gates.
    use_tactile_adarms: bool = False
    tactile_adarms_target: Literal["all_tokens", "ca0", "first_chunk", "all_actions"] = "all_tokens"
    tactile_adarms_per_token: bool = False  # Condition the modulation on the FM token's position.
    # Use the discrete PCA/HMM state as the tactile AdaLN-Zero condition.
    use_tactile_hmm: bool = False
    # Populated from dataset meta/hmm.json and saved with the policy for inference.
    tactile_hmm_metadata: dict[str, Any] | None = field(default=None, repr=False)
    use_fm_tactile_token: bool = False
    # Also expose FM tactile K/V to every real action in the horizon.
    fm_tactile_all_actions: bool = False
    use_fm_tactile_summary_token: bool = False
    # Action receivers read S only, or both the history tokens and S.
    fm_tactile_summary_only: bool = True
    use_fm_tactile_summary_aux_loss: bool = False
    fm_tactile_summary_aux_weight: float = 0.0
    # Stop prefix K/V gradients from FM tactile queries while retaining their values.
    fm_tactile_stop_gradient_to_vlm: bool = False
    # Include the separate CA0 action copy. By default, CA0 is the sole tactile receiver.
    use_tactile_ca0: bool = True
    # Independent tactile encoder in the VLM prefix, appended after state.
    use_vlm_tactile_token: bool = False
    # VLM tactile queries may read state when True.
    vlm_tactile_reads_state: bool = False
    # State reads VLM tactile only when vlm_context_reads_tactile is also True.
    vlm_state_reads_tactile: bool = False
    # Master permission for VLM image/language/state queries to read tactile.
    vlm_context_reads_tactile: bool = True
    # FM tactile queries may read VLM tactile K/V, independently of other prefix context.
    fm_tactile_reads_vlm_tactile: bool = True
    # Action receivers read live FM tactile K/V in cross-attention layers.
    use_tactile_cross_attention: bool = False
    # Project encoded tactile history directly into each FM cross-attention layer's K/V.
    use_fm_tactile_kv_cache: bool = False
    # Give FM self-attention layers their own projections of the same encoded history.
    use_fm_tactile_kv_self_attention: bool = False
    # Read tactile K/V in a separate residual cross-attention in every FM layer.
    use_fm_tactile_serial_attention: bool = False
    fm_tactile_kv_scope: Literal["ca0", "first_chunk", "all_actions"] = "ca0"
    # Action receivers read live FM tactile K/V in self-attention layers.
    use_tactile_self_attention: bool = True
    # Learn CFG strength from the final FM tactile hidden state. Training
    # freezes the original policy and updates only this gate.
    use_tactile_cfg_gate: bool = False
    # Freeze the policy; decode current tactile markers from the encoder/TCN output.
    use_tactile_reconstruction: bool = False
    tactile_reconstruction_hidden_dim: int = 256
    tactile_cfg_gate_hidden_dim: int = 256
    tactile_cfg_lambda_init: float = 0.5
    tactile_cfg_lambda_max: float = 2.0
    # True: emit one causal TCN summary per five frames. False: keep each frame.
    use_tactile_tcn: bool = False
    # Direct history tokens read only themselves and older tactile frames.
    use_tactile_causal_attention: bool = False
    # Tactile queries attend only to tactile tokens, without reading VLM prefix K/V.
    tactile_no_vlm_attention: bool = False
    tactile_token_history_length: int = 1
    # Per-branch lengths; None preserves the legacy shared value above.
    fm_tactile_token_history_length: int | None = None
    fm_tactile_token_history_stride: int = 1
    vlm_tactile_token_history_length: int | None = None
    tactile_feature_names: tuple[str, ...] = (
        "observation.tactile.left_marker",
        "observation.tactile.right_marker",
    )

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Input dimensions for the state/action projection MLPs.  SmolVLA used to
    # hard-code a 32-dimensional padded vector here, which made checkpoints
    # unnecessarily tied to one embodiment.  Keep the small default used by
    # the lightweight policy and override these explicitly for a dataset with
    # a different number of joints (for example, ``--policy.state_dim=9
    # --policy.action_dim=9``).
    state_dim: int = 6
    action_dim: int = 6

    # Legacy padding fields kept in the serialized config for compatibility
    # with older SmolVLA checkpoints.  New model code uses state_dim/action_dim.
    max_state_dim: int = 32
    max_action_dim: int = 32
    # Explicitly enable overlap-copy adaptation when loading a legacy projection
    # checkpoint whose padded 32-wide MLPs differ from the configured dimensions.
    adapt_pretrained_dimensions: bool = False

    # Image preprocessing
    resize_imgs_with_padding: tuple[int, int] = (512, 512)

    # Add empty images. Used by smolvla_aloha_sim which adds the empty
    # left and right wrist cameras in addition to the top camera.
    empty_cameras: int = 0

    # Converts the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model.
    adapt_to_pi_aloha: bool = False

    # Converts joint dimensions to relative values with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions_aloha: bool = False

    # Tokenizer
    tokenizer_max_length: int = 48

    # Decoding
    num_steps: int = 10

    # Attention utils
    use_cache: bool = True

    # Finetuning settings
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    train_state_proj: bool = True

    # Training presets
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10
    optimizer_fused: bool | None = None

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # Select the VLM backbone.
    # Set to False when training the expert from scratch; set to True when
    # initializing from pretrained SmolVLA weights.
    load_vlm_weights: bool = False

    add_image_special_tokens: bool = False  # Whether to use special image tokens around image features.

    attention_mode: str = "cross_attn"

    prefix_length: int = -1

    pad_language_to: str = "longest"  # "max_length"

    # Non-positive means that the action expert matches the VLM depth.
    num_expert_layers: int = -1
    num_vlm_layers: int = 16  # Number of layers used in the VLM (first num_vlm_layers layers)
    self_attn_every_n_layers: int = 2  # Interleave SA layers each self_attn_every_n_layers
    expert_width_multiplier: float = 0.75  # The action expert hidden size (wrt to the VLM)

    min_period: float = 4e-3  # sensitivity range for the timestep used in sine-cosine positional encoding
    max_period: float = 4.0

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None

    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode

    def __post_init__(self):
        super().__post_init__()

        """Input validation (not exhaustive)."""
        allowed_attention_modes = {"bidirectional", "mask", "causal", "random_gate"}
        if self.streaming_attention_mode not in allowed_attention_modes:
            raise ValueError(
                "SmolVLA streaming_attention_mode must be one of: bidirectional, mask, causal, random_gate"
            )
        if self.streaming_chunk_size <= 0:
            raise ValueError("streaming_chunk_size must be positive")
        if self.streaming and self.chunk_size % self.streaming_chunk_size != 0:
            raise ValueError("chunk_size must be divisible by streaming_chunk_size when streaming=True")
        if self.streaming_attention_mode == "random_gate" and not self.streaming:
            raise ValueError("random_gate requires streaming=True")
        if self.streaming_constant_weight < 0 or self.streaming_chunk_wise_weight < 0:
            raise ValueError("streaming regime weights must be non-negative")
        if self.streaming and self.streaming_constant_weight + self.streaming_chunk_wise_weight <= 0:
            raise ValueError("At least one streaming regime weight must be positive")
        if self.observation_delay_max_chunks < 0 or self.observation_delay_max_tokens < 0:
            raise ValueError("observation delay limits must be non-negative")
        if self.observation_delay_max_chunks and self.observation_delay_max_tokens:
            raise ValueError(
                "observation_delay_max_chunks and observation_delay_max_tokens cannot both be non-zero"
            )
        if (self.observation_delay_max_chunks or self.observation_delay_max_tokens) and not self.streaming:
            raise ValueError("observation delay requires streaming=True")
        if (
            (
                self.use_observation_delay_embedding
                or self.use_observation_delay_adarms
                or self.use_observation_delay_adaln_zero
                or self.use_observation_delay_token
            )
            and self.observation_delay_max_chunks == 0
            and self.observation_delay_max_tokens == 0
        ):
            raise ValueError("observation delay conditioning requires a non-zero observation delay limit")
        if self.use_observation_delay_adarms and self.use_observation_delay_adaln_zero:
            raise ValueError("observation delay AdaRMS and AdaLN-Zero cannot both be enabled")
        if self.observation_delay_zero_bypass and (
            not self.use_observation_delay_adaln_zero or self.use_noise_adarms
        ):
            raise ValueError("observation_delay_zero_bypass requires delay AdaLN-Zero without noise AdaRMS")
        if self.use_tactile_adarms and not self.use_tactile:
            raise ValueError("use_tactile_adarms requires use_tactile=True")
        if self.tactile_adarms_target not in ("all_tokens", "ca0", "first_chunk", "all_actions"):
            raise ValueError("tactile_adarms_target must be all_tokens, ca0, first_chunk, or all_actions")
        if self.use_tactile_hmm and not self.use_tactile_adarms:
            raise ValueError("use_tactile_hmm requires use_tactile_adarms=True")
        if self.use_tactile_delta and not self.use_tactile:
            raise ValueError("use_tactile_delta requires use_tactile=True")
        if self.use_tactile_current_only and not self.use_tactile:
            raise ValueError("use_tactile_current_only requires use_tactile=True")
        if self.use_tactile_current_only and self.use_tactile_delta:
            raise ValueError("use_tactile_current_only and use_tactile_delta are mutually exclusive")
        if self.use_tactile_mirror:
            if not self.use_tactile:
                raise ValueError("use_tactile_mirror requires use_tactile=True")
            if not self.use_tactile_delta and self.tactile_normalization != "image_size":
                raise ValueError(
                    "Mirroring absolute tactile coordinates requires tactile_normalization='image_size'"
                )
        if self.use_tactile_finger_tokens and not self.use_tactile:
            raise ValueError("use_tactile_finger_tokens requires use_tactile=True")
        if self.use_fm_tactile_global_token and not self.use_fm_tactile_patch_tokens:
            raise ValueError("use_fm_tactile_global_token requires use_fm_tactile_patch_tokens=True")
        if self.fm_tactile_transformer_num_layers < 1:
            raise ValueError("fm_tactile_transformer_num_layers must be positive")
        if self.use_fm_tactile_transformer:
            if not self.use_fm_tactile_patch_tokens:
                raise ValueError("use_fm_tactile_transformer requires use_fm_tactile_patch_tokens=True")
            if self.use_fm_tactile_global_token:
                raise ValueError("FM tactile Transformer CLS and full-grid MLP tokens are mutually exclusive")
        if self.fm_tactile_cls_attention != "bidirectional" and not self.use_fm_tactile_transformer:
            raise ValueError("fm_tactile_cls_attention requires use_fm_tactile_transformer=True")
        if self.fm_tactile_cls_injection != "joint_kv":
            if not (self.use_fm_tactile_transformer and self.use_fm_tactile_kv_cache):
                raise ValueError("CLS routing requires the FM tactile Transformer and patch K/V cache")
            if self.use_fm_tactile_cls_suffix and self.use_fm_tactile_token:
                raise ValueError("The CLS suffix route supplies its own FM tokens")
            if self.fm_tactile_cls_injection == "adaln" and (
                not self.use_tactile_adarms or self.use_tactile_hmm
            ):
                raise ValueError("CLS AdaLN requires use_tactile_adarms=True and use_tactile_hmm=False")
        if self.use_fm_tactile_patch_tokens:
            if not self.has_fm_tactile_history:
                raise ValueError("FM tactile patches require FM tactile tokens or FM tactile K/V")
            if not self.use_tactile_mirror or not (self.use_tactile_current_only or self.use_tactile_delta):
                raise ValueError(
                    "FM tactile patches require mirrored current coordinates or mirrored displacements"
                )
            if self.use_tactile_finger_tokens:
                raise ValueError("FM tactile patches and separate finger tokens are mutually exclusive")
        if self.use_fm_tactile_token and not self.use_tactile:
            raise ValueError("use_fm_tactile_token requires use_tactile=True")
        if (self.use_fm_tactile_summary_token or self.fm_tactile_stop_gradient_to_vlm) and (
            not self.use_fm_tactile_token
        ):
            raise ValueError("FM tactile summary and stop-gradient require use_fm_tactile_token=True")
        if self.use_fm_tactile_summary_token and self.fm_tactile_summary_only and self.use_tactile_adarms:
            raise ValueError("fm_tactile_summary_only requires use_tactile_adarms=False")
        if not math.isfinite(self.fm_tactile_summary_aux_weight) or self.fm_tactile_summary_aux_weight < 0:
            raise ValueError("fm_tactile_summary_aux_weight must be finite and non-negative")
        if self.use_fm_tactile_summary_aux_loss:
            if not self.use_fm_tactile_summary_token:
                raise ValueError("fm_tactile_summary_aux_weight requires use_fm_tactile_summary_token=True")
            if self.use_tactile_cfg_gate or self.use_tactile_reconstruction:
                raise ValueError("FM tactile summary auxiliary loss requires joint policy training")
        if self.use_vlm_tactile_token and not self.use_tactile:
            raise ValueError("use_vlm_tactile_token requires use_tactile=True")
        if not self.vlm_context_reads_tactile and not self.use_vlm_tactile_token:
            raise ValueError("vlm_context_reads_tactile requires use_vlm_tactile_token=True")
        if not self.fm_tactile_reads_vlm_tactile and not (
            self.use_fm_tactile_token and self.use_vlm_tactile_token
        ):
            raise ValueError("fm_tactile_reads_vlm_tactile requires both VLM and FM tactile tokens")
        if self.use_tactile_cross_attention and (
            not (self.use_fm_tactile_token or self.use_fm_tactile_cls_suffix)
            or "cross" not in self.attention_mode
        ):
            raise ValueError(
                "use_tactile_cross_attention requires FM tactile or CLS suffix tokens and cross attention"
            )
        if self.use_fm_tactile_kv_cache and (not self.use_tactile or "cross" not in self.attention_mode):
            raise ValueError("use_fm_tactile_kv_cache requires use_tactile=True and cross attention")
        if self.use_fm_tactile_kv_self_attention and not self.use_fm_tactile_kv_cache:
            raise ValueError("use_fm_tactile_kv_self_attention requires use_fm_tactile_kv_cache=True")
        if self.use_fm_tactile_cls_kv_self_attention and (
            self.fm_tactile_cls_injection != "cross_attention" or not self.use_fm_tactile_kv_self_attention
        ):
            raise ValueError(
                "use_fm_tactile_cls_kv_self_attention requires fm_tactile_cls_injection='cross_attention' "
                "and use_fm_tactile_kv_self_attention=True"
            )
        if self.use_fm_tactile_serial_attention and not self.use_fm_tactile_kv_cache:
            raise ValueError("use_fm_tactile_serial_attention requires use_fm_tactile_kv_cache=True")
        if self.fm_tactile_kv_scope not in ("ca0", "first_chunk", "all_actions"):
            raise ValueError("fm_tactile_kv_scope must be ca0, first_chunk, or all_actions")
        if self.use_tactile_cfg_gate and not self.use_fm_tactile_token:
            raise ValueError("use_tactile_cfg_gate requires use_fm_tactile_token=True")
        if self.use_tactile_cfg_gate and not self.use_tactile_ca0:
            raise ValueError("use_tactile_cfg_gate requires use_tactile_ca0=True")
        if self.use_tactile_reconstruction:
            if not self.use_fm_tactile_token:
                raise ValueError("use_tactile_reconstruction requires use_fm_tactile_token=True")
            if self.use_tactile_cfg_gate:
                raise ValueError("use_tactile_reconstruction and use_tactile_cfg_gate are mutually exclusive")
            if self.use_peft:
                raise ValueError("use_tactile_reconstruction trains only the reconstruction MLP without PEFT")
        if self.tactile_reconstruction_hidden_dim <= 0:
            raise ValueError("tactile_reconstruction_hidden_dim must be positive")
        if self.tactile_cfg_gate_hidden_dim <= 0:
            raise ValueError("tactile_cfg_gate_hidden_dim must be positive")
        if not (
            math.isfinite(self.tactile_cfg_lambda_init)
            and math.isfinite(self.tactile_cfg_lambda_max)
            and 0 < self.tactile_cfg_lambda_init < self.tactile_cfg_lambda_max
        ):
            raise ValueError("tactile CFG lambda requires finite 0 < init < max")
        if self.use_tactile_cfg_gate and self.use_peft:
            raise ValueError("use_tactile_cfg_gate trains only the gate and does not support PEFT")
        has_tactile_tokens = self.use_fm_tactile_token or self.use_vlm_tactile_token
        if self.use_tactile_tcn and not (has_tactile_tokens or self.use_fm_tactile_kv_cache):
            raise ValueError(
                "use_tactile_tcn requires FM tactile tokens, VLM tactile tokens, or FM tactile K/V cache"
            )
        if self.tactile_no_vlm_attention and not has_tactile_tokens:
            raise ValueError(
                "tactile_no_vlm_attention requires use_fm_tactile_token=True or use_vlm_tactile_token=True"
            )
        if self.use_tactile_causal_attention and (not has_tactile_tokens or self.use_tactile_tcn):
            raise ValueError(
                "use_tactile_causal_attention requires use_fm_tactile_token=True or use_vlm_tactile_token=True, "
                "and use_tactile_tcn=False"
            )
        if self.tactile_token_history_length <= 0:
            raise ValueError("tactile_token_history_length must be positive")
        for name in ("fm_tactile_token_history_length", "vlm_tactile_token_history_length"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.fm_tactile_token_history_stride <= 0:
            raise ValueError("fm_tactile_token_history_stride must be positive")
        if self.use_tactile_tcn:
            for vlm, enabled in ((False, self.has_fm_tactile_history), (True, self.use_vlm_tactile_token)):
                if enabled and self.get_tactile_history_length(vlm=vlm) % 5:
                    branch = "VLM" if vlm else "FM"
                    raise ValueError(f"TCN {branch} tactile history length must be a multiple of 5")
        if not math.isfinite(self.streaming_constant_weight) or not math.isfinite(
            self.streaming_chunk_wise_weight
        ):
            raise ValueError("streaming regime weights must be finite")
        if self.state_dim <= 0 or self.action_dim <= 0:
            raise ValueError(
                f"SmolVLA state_dim/action_dim must be positive, got {self.state_dim}/{self.action_dim}."
            )
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.use_delta_joint_actions_aloha:
            raise NotImplementedError(
                "`use_delta_joint_actions_aloha` is used by SmolVLA for "
                "Aloha real models. It is not ported yet in LeRobot."
            )

    @property
    def use_fm_tactile_cls_suffix(self) -> bool:
        return self.fm_tactile_cls_injection == "token"

    @property
    def tactile_adarms_uses_ca0(self) -> bool:
        return self.use_tactile_adarms and self.tactile_adarms_target == "ca0"

    @property
    def fm_tactile_kv_uses_ca0(self) -> bool:
        return self.use_fm_tactile_kv_cache and self.fm_tactile_kv_scope == "ca0"

    @property
    def has_fm_tactile_history(self) -> bool:
        return self.use_fm_tactile_token or self.use_fm_tactile_kv_cache

    def validate_features(self) -> None:
        if self.input_features is None:
            raise ValueError("`input_features` must be resolved before `validate_features()` is called.")

        state_shape = None
        dataset_meta = getattr(self, "_runtime_dataset_meta", None)
        if dataset_meta is not None:
            dataset_state = dataset_meta.features.get("observation.state")
            if dataset_state is not None:
                state_shape = dataset_state.get("shape")
        if state_shape is None:
            state_feature = self.input_features.get("observation.state")
            state_shape = state_feature.shape if state_feature is not None else None
        if state_shape is not None and state_shape[0] > self.state_dim:
            raise ValueError(
                f"Dataset state dimension {state_shape[0]} exceeds SmolVLA state_dim={self.state_dim}. "
                "Set --policy.state_dim to the dataset dimension."
            )
        action_feature = (self.output_features or {}).get("action")
        if action_feature is not None and action_feature.shape[0] > self.action_dim:
            raise ValueError(
                f"Dataset action dimension {action_feature.shape[0]} exceeds SmolVLA action_dim={self.action_dim}. "
                "Set --policy.action_dim to the dataset dimension."
            )

        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGES}.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, 480, 640),
            )
            self.input_features[key] = empty_camera

    def set_dataset_feature_metadata(self, features: dict[str, dict]) -> None:
        """Use the fine-tuning dataset's state and real camera contracts.

        A pretrained SmolVLA config already contains the base embodiment's
        features (historically 6-D state and three 256x256 cameras). Keeping
        those fields when fine-tuning another dataset makes the saved
        checkpoint advertise the wrong runtime contract. The default policy
        consumes ``observation.state`` and RGB images; when ``use_tactile`` is
        enabled, tactile marker streams are retained as additional inputs.
        """
        policy_features = dataset_to_policy_features(features)
        self.input_features = {
            key: feature
            for key, feature in policy_features.items()
            if key == OBS_STATE
            or feature.type is FeatureType.VISUAL
            or (self.use_tactile and "tactile" in key.lower())
        }

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
            fused=self.optimizer_fused,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        # Training receives a contiguous current-to-past window. Runtime still
        # accepts one current observation; delayed inference is represented by
        # the age of the cached VLM prefix.
        return list(range(-(self.n_obs_steps - 1), 1))

    @property
    def fm_tactile_history_delta_indices(self) -> range:
        stride = self.fm_tactile_token_history_stride
        return range((1 - self.get_tactile_history_length()) * stride, 1, stride)

    @property
    def tactile_history_delta_indices(self) -> list[int]:
        fm_indices = self.fm_tactile_history_delta_indices if self.has_fm_tactile_history else (0,)
        if not self.use_vlm_tactile_token:
            return list(fm_indices)
        vlm_count = self.get_tactile_history_length(vlm=True) + max(
            self.observation_delay_max_tokens,
            self.observation_delay_max_chunks * self.streaming_chunk_size,
        )
        return sorted(set(fm_indices).union(range(1 - vlm_count, 1)))

    @property
    def tactile_observation_delta_indices(self) -> list[int]:
        indices = self.tactile_history_delta_indices
        if self.use_fm_tactile_summary_aux_loss:
            indices.extend(FM_TACTILE_SUMMARY_OFFSETS[1:])
        return indices

    def get_tactile_history_length(self, *, vlm: bool = False) -> int:
        value = self.vlm_tactile_token_history_length if vlm else self.fm_tactile_token_history_length
        return self.tactile_token_history_length if value is None else value

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
