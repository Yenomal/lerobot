#!/usr/bin/env python

# Copyright 2025 HuggingFace Inc. team. All rights reserved.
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

"""
SmolVLA:

[Paper](https://huggingface.co/papers/2506.01844)

Designed by Hugging Face.

Install smolvla extra dependencies:
```bash
pip install -e ".[smolvla]"
```

Example of finetuning the smolvla pretrained model (`smolvla_base`):
```bash
lerobot-train \
--policy.path=lerobot/smolvla_base \
--dataset.repo_id=<USER>/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of finetuning a smolVLA. SmolVLA is composed of a pretrained VLM,
and an action expert.
```bash
lerobot-train \
--policy.type=smolvla \
--dataset.repo_id=<USER>/svla_so100_task1_v3 \
--batch_size=64 \
--steps=200000
```

Example of using the smolvla pretrained model outside LeRobot training framework:
```python
policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
```

"""

import logging
import math
from collections import deque
from collections.abc import Iterator
from copy import copy
from pathlib import Path
from typing import Any, Self, Unpack

import torch
import torch.nn.functional as F  # noqa: N812
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor, nn

from lerobot.configs import FeatureType
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from lerobot.utils.feature_spec import FeatureSpec
from lerobot.utils.import_utils import require_package

from ..common.flow_matching import (
    euler_integrate,
    sample_noise,
    sample_time_beta,
)
from ..common.vla_utils import (
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    pad_vector,
    resize_with_pad,
)
from ..pretrained import PreTrainedPolicy, RTCActionSelectKwargs
from ..rtc.modeling_rtc import RTCProcessor
from ..utils import (
    log_model_loading_keys,
    populate_queues,
)
from .configuration_smolvla import FM_TACTILE_SUMMARY_OFFSETS, SmolVLAConfig, validate_streaming_window_size
from .smolvlm_with_expert import SmolVLMWithExpertModel, TactileKVCache, cross_attention_position_ids
from .tactile_cfg_logging import TactileCFGLambdaLogger
from .tactile_hmm import TACTILE_HMM_RAW, TACTILE_HMM_STATE, TACTILE_HMM_STATES, TactileHMM

FM_TACTILE_GRID_SHAPE = (7, 9)
FM_TACTILE_PATCH_ROW_STARTS = (0, 3)
FM_TACTILE_PATCH_COL_STARTS = (0, 3, 6)
FM_TACTILE_PATCH_COUNT = len(FM_TACTILE_PATCH_ROW_STARTS) * len(FM_TACTILE_PATCH_COL_STARTS)
FM_TACTILE_PATCH_HEIGHT = 4
FM_TACTILE_PATCH_WIDTH = 3
FM_TACTILE_PATCH_FEATURES = FM_TACTILE_PATCH_HEIGHT * FM_TACTILE_PATCH_WIDTH * 2 * 2


def normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)


def unnormalize(x, min_val, max_val):
    return x * (max_val - min_val) + min_val


def safe_arcsin(value):
    # This ensures that the input stays within
    # [−1,1] to avoid invalid values for arcsin
    return torch.arcsin(torch.clamp(value, -1.0, 1.0))


def aloha_gripper_to_angular(value):
    # Aloha transforms the gripper positions into a linear space. The following code
    # reverses this transformation to be consistent with smolvla which is pretrained in
    # angular space.
    #
    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_POSITION_OPEN, PUPPET_GRIPPER_POSITION_CLOSED
    value = unnormalize(value, min_val=0.01844, max_val=0.05800)

    # This is the inverse of the angular to linear transformation inside the Interbotix code.
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return safe_arcsin(value)

    # The constants are taken from the Interbotix code.
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # Normalize to [0, 1].
    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    return normalize(value, min_val=0.4, max_val=1.5)


def aloha_gripper_from_angular(value):
    # Convert from the gripper position used by smolvla to the gripper position that is used by Aloha.
    # Note that the units are still angular but the range is different.

    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    value = unnormalize(value, min_val=0.4, max_val=1.5)

    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_JOINT_OPEN, PUPPET_GRIPPER_JOINT_CLOSE
    return normalize(value, min_val=-0.6213, max_val=1.4910)


def aloha_gripper_from_angular_inv(value):
    # Directly inverts the gripper_from_angular function.
    value = unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return normalize(value, min_val=0.4, max_val=1.5)


class SmolVLAPolicy(PreTrainedPolicy):
    """Wrapper class around VLAFlowMatching model to train and run inference within LeRobot."""

    config_class = SmolVLAConfig
    name = "smolvla"
    # The runtime contract intentionally consumes one current frame. n_obs_steps
    # controls training history sampling, not the number of runtime frames.
    runtime_ignores_n_obs_steps = True

    def supports_rtc(self) -> bool:
        return True

    def __init__(
        self,
        config: SmolVLAConfig,
        **kwargs,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
        """

        require_package("transformers", extra="smolvla")
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = VLAFlowMatching(config, rtc_processor=self.rtc_processor)
        self.reset()

    def initialize_lazy_parameters(self) -> bool:
        """Materialize tactile LazyLinear parameters before distributed wrapping.

        FSDP2 inspects parameter storage during ``accelerator.prepare`` and cannot
        handle uninitialized parameters. The tactile encoder intentionally uses a
        LazyLinear because the sensor layout is dataset-dependent, so initialize it
        from the resolved dataset feature shapes before the optimizer is built.
        """
        encoders = [self.model.tactile_encoder, getattr(self.model, "vlm_tactile_encoder", None)]
        pending = [
            encoder
            for encoder in encoders
            if encoder is not None
            and isinstance(encoder[0], nn.LazyLinear)
            and encoder[0].has_uninitialized_params()
        ]
        if not pending:
            return False

        device = next(self.parameters()).device
        tactile_batch = {}
        for side in ("left", "right"):
            key = f"observation.tactile.{side}_marker"
            feature = (self.config.input_features or {}).get(key)
            if feature is None:
                raise ValueError(f"Missing resolved tactile feature {key!r} for LazyLinear initialization")
            # Training batches carry the observation-step axis even when
            # n_obs_steps=1; mirror that shape so the lazy raw marker encoder
            # is initialized from one physical tactile frame.
            tactile_batch[key] = torch.zeros((1, 1, *feature.shape), device=device, dtype=torch.float32)

        was_training = self.training
        self.eval()
        with torch.no_grad():
            inputs = self.model._tactile_encoder_inputs(
                tactile_batch["observation.tactile.left_marker"],
                tactile_batch["observation.tactile.right_marker"],
            )
            flat = inputs.reshape(-1, inputs.shape[-1])
            for encoder in pending:
                encoder(flat.to(encoder[0].weight.dtype))
        if was_training:
            self.train()
        return True

    @classmethod
    def _load_as_safetensor(cls, model, model_file, map_location, strict):
        """Load weights, optionally adapting the three embodiment projections."""
        initialize_lazy = getattr(model, "initialize_lazy_parameters", None)
        if callable(initialize_lazy):
            initialize_lazy()
        if getattr(model.config, "use_fm_tactile_token", False) or getattr(
            model.config, "fm_tactile_kv_uses_ca0", False
        ):
            # model_file identifies the weights actually loaded, including
            # resumed/EMA checkpoints; config.pretrained_path may name a base model.
            model.model._tactile_cfg_lambda_logger = TactileCFGLambdaLogger(Path(model_file).parent)
        if getattr(model.config, "use_tactile_cfg_gate", False) or getattr(
            model.config, "use_tactile_reconstruction", False
        ):
            # Only the newly added head may be absent when freezing the backbone.
            head = "tactile_cfg_gate" if model.config.use_tactile_cfg_gate else "tactile_reconstruction"
            with safe_open(model_file, framework="pt", device="cpu") as checkpoint_file:
                checkpoint_keys = set(checkpoint_file.keys())
            missing_backbone = [
                name
                for name in model.state_dict()
                if not name.startswith(f"model.{head}.") and name not in checkpoint_keys
            ]
            if missing_backbone:
                raise ValueError(
                    "Frozen tactile head training requires a complete tactile-token checkpoint; "
                    f"missing backbone tensors: {missing_backbone[:5]}"
                )
        if not model.config.adapt_pretrained_dimensions:
            return super()._load_as_safetensor(model, model_file, map_location, strict)

        own_state = model.state_dict()
        with safe_open(model_file, framework="pt", device="cpu") as checkpoint_file:
            mismatched_keys = [
                key
                for key in checkpoint_file.keys()  # noqa: SIM118 -- safe_open is not an iterable mapping.
                if key in own_state
                and tuple(checkpoint_file.get_slice(key).get_shape()) != tuple(own_state[key].shape)
            ]
        if not mismatched_keys:
            return super()._load_as_safetensor(model, model_file, map_location, strict)

        # Load on CPU so opting into adaptation does not create a full duplicate
        # of the checkpoint in GPU memory during fine-tuning initialization.
        checkpoint = load_file(model_file, device="cpu")
        projection_axes = {
            "model.state_proj.weight": 1,
            "model.action_in_proj.weight": 1,
            "model.action_out_proj.weight": 0,
            "model.action_out_proj.bias": 0,
        }
        pretrained_projection_dims = getattr(model.config, "_pretrained_projection_dims", {})
        adapted = []
        for key, value in checkpoint.items():
            expected = own_state.get(key)
            if expected is None or expected.shape == value.shape:
                continue
            axis = projection_axes.get(key)
            if axis is None or value.ndim != expected.ndim or value.ndim not in (1, 2):
                raise ValueError(
                    f"Cannot adapt incompatible SmolVLA checkpoint tensor {key}: "
                    f"checkpoint shape {tuple(value.shape)}, model shape {tuple(expected.shape)}."
                )
            other_axis = 1 - axis if value.ndim == 2 else None
            if other_axis is not None and value.shape[other_axis] != expected.shape[other_axis]:
                raise ValueError(
                    f"Cannot adapt SmolVLA projection {key}: non-embodiment dimension differs "
                    f"({tuple(value.shape)} vs {tuple(expected.shape)})."
                )
            adapted_value = expected.detach().cpu().clone()
            copy_dim = min(value.shape[axis], expected.shape[axis])
            active_dim = pretrained_projection_dims.get(
                "state" if key == "model.state_proj.weight" else "action"
            )
            if active_dim is not None:
                copy_dim = min(copy_dim, active_dim)
            if value.ndim == 1:
                adapted_value[:copy_dim] = value[:copy_dim]
            elif axis == 0:
                adapted_value[:copy_dim, :] = value[:copy_dim, :]
            else:
                adapted_value[:, :copy_dim] = value[:, :copy_dim]
            checkpoint[key] = adapted_value
            adapted.append(
                f"{key}: {tuple(value.shape)} -> {tuple(expected.shape)}; copied {copy_dim} active dimensions"
            )

        missing_keys, unexpected_keys = model.load_state_dict(checkpoint, strict=False)
        if adapted:
            logging.getLogger(__name__).warning(
                "Adapted pretrained SmolVLA projection tensors by overlap-copying: %s", "; ".join(adapted)
            )
        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(f"Missing keys: {missing_keys}; unexpected keys: {unexpected_keys}")
        log_model_loading_keys(missing_keys, unexpected_keys)
        return model

    def fork_runtime_session(self) -> Self:
        """Share loaded weights and keep streaming state on a separate model instance."""
        policy = copy(self)
        policy._modules = self._modules.copy()
        policy.model = copy(self.model)
        lambda_logger = getattr(self.model, "_tactile_cfg_lambda_logger", None)
        policy.model._tactile_cfg_lambda_logger = None
        policy.init_rtc_processor()
        policy.reset()
        if lambda_logger is not None:
            policy.model._tactile_cfg_lambda_logger = TactileCFGLambdaLogger(lambda_logger.checkpoint)
        return policy

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }
        self._tactile_history = {}
        self._vlm_tactile_history = {}
        self._tactile_hmm_posterior = None
        self._tactile_hmm_tasks = None
        self._random_tactile_generators: dict[str, torch.Generator] = {}
        model_value = getattr(self, "model", None)
        if model_value is not None:
            model_value.reset_stream_head_state()

    def init_rtc_processor(self):
        """Initialize RTC processor if RTC is enabled in config."""
        self.rtc_processor = None

        # Lets create processor if the config provided
        # If RTC is not enabled - we still can track the denoising data
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)

            # In case of calling init_rtc_processor after the model is created
            # We need to set the rtc_processor to the model
            # During the normal initialization process the model is not created yet
            model_value = getattr(self, "model", None)
            if model_value is not None:
                model_value.rtc_processor = self.rtc_processor

    def get_optim_params(self) -> Iterator[nn.Parameter]:
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def _get_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        # TODO: Check if this for loop is needed.
        # Context: In fact, self.queues contains only ACTION field, and in inference, we don't have action in the batch
        # In the case of offline inference, we have the action in the batch
        # that why without the k != ACTION check, it will raise an error because we are trying to stack
        # on an empty container.
        for k in batch:
            if k in self._queues and k != ACTION:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)

        images, img_masks, state, lang_tokens, lang_masks = self._prepare_model_inputs(batch)
        actions = self.model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            noise=noise,
            observation_delay_chunks=batch.get("observation_delay_chunks"),
            observation_delay_tokens=batch.get("observation_delay_tokens"),
            tactile_batch=batch,
            **kwargs,
        )

        return self._postprocess_action_chunk(actions)

    def _prepare_model_inputs(self, batch: dict[str, Tensor]):
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        return images, img_masks, state, lang_tokens, lang_masks

    def _postprocess_action_chunk(self, actions: Tensor) -> Tensor:
        """Crop model padding and restore the checkpoint's action convention."""

        # Unpad actions
        action_feature = self.config.action_feature
        if action_feature is None:
            raise ValueError("SmolVLA requires an action output feature.")
        actions = actions[:, :, : action_feature.shape[0]]

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

        return actions

    @torch.no_grad()
    def encode_prefix(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        """Encode the VLM prefix for the split Runtime streaming path."""
        self.eval()
        # Prefix refreshes advance only the independent VLM tactile history.
        vlm_tactile = getattr(self.config, "use_vlm_tactile_token", False)
        batch = self._prepare_batch(
            batch,
            update_tactile_history=vlm_tactile,
            tactile_history_store=self._vlm_tactile_history if vlm_tactile else None,
        )
        images, img_masks, state, lang_tokens, lang_masks = self._prepare_model_inputs(batch)
        return self.model.encode_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            observation_delay_chunks=batch.get("observation_delay_chunks"),
            observation_delay_tokens=batch.get("observation_delay_tokens"),
            tactile_batch=batch,
        )

    @torch.no_grad()
    def predict_action_chunk_from_prefix(
        self,
        batch: dict[str, Tensor],
        prefix_cache: dict[str, Any],
        *,
        noise: Tensor | None = None,
        cache_delay: int = 1,
        ema: float = 0.0,
        streaming_window_size: int | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Run only FM denoising against a previously encoded VLM prefix."""
        self.eval()
        batch = self._prepare_batch(batch)
        # Runtime refreshes cache age in the current FM batch. Forward it
        # explicitly instead of falling back to the age stored at VLM prefill.
        for key in ("observation_delay_tokens", "observation_delay_chunks"):
            if key in batch and key not in kwargs:
                kwargs[key] = batch[key]
        actions = self.model.sample_actions_from_prefix(
            prefix_cache,
            noise=noise,
            tactile_batch=batch,
            cache_delay=cache_delay,
            ema=ema,
            streaming_window_size=streaming_window_size,
            **kwargs,
        )
        return self._postprocess_action_chunk(actions)

    def _prepare_batch(
        self,
        batch: dict[str, Tensor],
        *,
        update_tactile_history: bool = True,
        delay_mask: Tensor | None = None,
        tactile_history_store: dict[str, deque] | None = None,
        update_vlm_tactile_history: bool = False,
    ) -> dict[str, Tensor]:
        if (
            update_tactile_history
            and tactile_history_store is None
            and not self.training
            and getattr(self, "_exp_random_tactile", False)
        ):
            batch = self._randomize_tactile_batch(batch)
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])

        if (
            update_tactile_history
            and not self.training
            and tactile_history_store is None
            and self.config.use_tactile_hmm
            and TACTILE_HMM_STATE not in batch
        ):
            # Direct rollout calls can supply raw markers without a Runtime session.
            if getattr(self, "_tactile_hmm", None) is None:
                if self.config.tactile_hmm_metadata is None:
                    raise ValueError("Missing PCA/HMM parameters for tactile conditioning")
                self._tactile_hmm = TactileHMM(self.config.tactile_hmm_metadata)
            task = batch.get("task")
            tasks = tuple(task) if isinstance(task, (tuple, list)) else task
            markers = []
            for side, key in enumerate(self._tactile_hmm.policy_features):
                value = batch.get(f"{TACTILE_HMM_RAW}.{side}", batch[key])
                markers.append(value.detach().to(device="cpu", dtype=torch.float64).numpy())
            markers = [value[:, -1] if value.ndim == 5 else value for value in markers]
            emission = self._tactile_hmm.log_emissions(*markers)
            previous = self._tactile_hmm_posterior
            if tasks != self._tactile_hmm_tasks or (
                previous is not None and previous.shape != emission.shape
            ):
                self._tactile_hmm_posterior = None
            self._tactile_hmm_tasks = tasks
            self._tactile_hmm_posterior = self._tactile_hmm.update(emission, self._tactile_hmm_posterior)
            state_id = torch.as_tensor(
                self._tactile_hmm_posterior.argmax(axis=-1),
                dtype=torch.long,
                device=batch[OBS_STATE].device,
            ).reshape(-1)
            batch = {**batch, TACTILE_HMM_STATE: state_id}

        max_delay = max(self.config.observation_delay_max_chunks, self.config.observation_delay_max_tokens)
        if max_delay:
            key = (
                "observation_delay_tokens"
                if self.config.observation_delay_max_tokens
                else "observation_delay_chunks"
            )
            if key not in batch:
                batch_size = batch[OBS_STATE].shape[0]
                if self.training:
                    batch[key] = torch.randint(
                        0,
                        max_delay + 1,
                        (batch_size,),
                        device=batch[OBS_STATE].device,
                        dtype=torch.long,
                    )
                else:
                    batch[key] = torch.zeros(
                        batch_size,
                        device=batch[OBS_STATE].device,
                        dtype=torch.long,
                    )
            if self.training and delay_mask is not None:
                # Match the reference streaming recipe: constant-time samples
                # always use the current observation; delayed observations are
                # sampled only for chunk-wise/token-wise streaming samples.
                sampled_delay = batch[key].to(device=batch[OBS_STATE].device, dtype=torch.long)
                if sampled_delay.ndim > 1:
                    sampled_delay = sampled_delay[:, -1]
                batch[key] = torch.where(delay_mask, sampled_delay, torch.zeros_like(sampled_delay))

            # When the dataset exposes an observation history, select the
            # historical frame represented by the sampled delay. For a
            # one-step batch this is a no-op, so deployment clients can keep
            # sending the ordinary current-frame contract.
            delay = batch[key].to(device=batch[OBS_STATE].device, dtype=torch.long)
            if delay.ndim > 1:
                delay = delay[:, -1]
            delay_step = self.config.streaming_chunk_size if self.config.observation_delay_max_chunks else 1
            delay = delay * delay_step
            state = batch[OBS_STATE]
            if state.ndim == 3:
                indices = (state.shape[1] - 1 - delay).clamp(0, state.shape[1] - 1)
                batch[OBS_STATE] = state[torch.arange(state.shape[0], device=state.device), indices]
            for image_key in getattr(self.config, "image_features", {}):
                image = batch.get(image_key)
                if image is not None and image.ndim == 5:
                    indices = (image.shape[1] - 1 - delay).clamp(0, image.shape[1] - 1)
                    batch[image_key] = image[torch.arange(image.shape[0], device=image.device), indices]

        if (
            update_tactile_history
            and self.config.use_tactile
            and (self.config.has_fm_tactile_history or self.config.use_vlm_tactile_token)
            and not self.training
        ):
            for side in ("left", "right"):
                current_key = next(
                    (
                        key
                        for key in batch
                        if "tactile" in key.lower() and side in key.lower() and "history" not in key.lower()
                    ),
                    None,
                )
                if current_key is None:
                    continue
                value = batch[current_key]
                if not torch.is_tensor(value):
                    value = torch.as_tensor(value)
                if batch.get("_runtime_tactile_history", False):
                    # Runtime already collected the contiguous observation history.
                    continue
                stores = []
                if tactile_history_store is not None:
                    stores.append(
                        (
                            tactile_history_store,
                            range(1 - self.config.get_tactile_history_length(vlm=True), 1),
                            "_vlm_history",
                        )
                    )
                else:
                    if self.config.has_fm_tactile_history:
                        stores.append(
                            (self._tactile_history, self.config.fm_tactile_history_delta_indices, "_history")
                        )
                    if update_vlm_tactile_history and getattr(self.config, "use_vlm_tactile_token", False):
                        stores.append(
                            (
                                self._vlm_tactile_history,
                                range(1 - self.config.get_tactile_history_length(vlm=True), 1),
                                "_vlm_history",
                            )
                        )
                for store, offsets, suffix in stores:
                    span = 1 - offsets.start
                    history = store.setdefault(current_key, deque(maxlen=span))
                    history.append(value.detach())
                    while len(history) < span:
                        history.appendleft(history[0])
                    batch[f"{current_key}{suffix}"] = torch.stack(tuple(history)[:: offsets.step], dim=1)

        return batch

    def enable_random_tactile_experiment(self) -> None:
        """Replace normalized tactile observations for a runtime-only ablation."""
        if not self.config.has_fm_tactile_history:
            raise ValueError(
                "--exp-random-tactile requires use_fm_tactile_token=True or use_fm_tactile_kv_cache=True"
            )
        self._exp_random_tactile = True
        self.model._exp_random_tactile = True
        self._random_tactile_generators = {}

    def _randomize_tactile_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        randomized = dict(batch)
        for side in ("left", "right"):
            for history in (False, True):
                key = self.model._find_tactile_key(batch, side, history=history)
                if key is None:
                    continue
                value = batch[key]
                device_key = str(value.device)
                generator = self._random_tactile_generators.get(device_key)
                if generator is None:
                    generator = torch.Generator(device=value.device).manual_seed(0)
                    self._random_tactile_generators[device_key] = generator
                randomized[key] = torch.randn(
                    value.shape, device=value.device, dtype=torch.float32, generator=generator
                ).to(value.dtype)
        return randomized

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        self.eval()

        batch = self._prepare_batch(batch, update_vlm_tactile_history=True)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        actions = self._get_action_chunk(batch, noise=noise, **kwargs)
        return actions

    @torch.no_grad()
    def select_action(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """

        assert not self._rtc_enabled(), (
            "RTC is not supported for select_action, use it with predict_action_chunk"
        )

        self.eval()
        batch = self._prepare_batch(batch, update_vlm_tactile_history=True)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        if self._check_get_actions_condition():
            actions = self._get_action_chunk(batch, noise=noise)

            # `self.predict_action_chunk` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
            # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])

        return self._queues[ACTION].popleft()

    def _check_get_actions_condition(self) -> bool:
        return len(self._queues[ACTION]) == 0

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor, dict[str, float]]:
        """Do a full training forward pass to compute the loss.

        Args:
            batch: Training batch containing observations and actions.
            noise: Optional noise tensor for flow matching.
            time: Optional time tensor for flow matching.
            reduction: How to reduce the loss. Options:
                - "mean": Return scalar mean loss (default, backward compatible)
                - "none": Return per-sample losses of shape (batch_size,) for RA-BC weighting
        """
        streaming_regime = None
        delay_mask = None
        if self.config.streaming:
            total = self.config.streaming_constant_weight + self.config.streaming_chunk_wise_weight
            draw = torch.rand(batch[OBS_STATE].shape[0], device=batch[OBS_STATE].device) * total
            streaming_regime = (draw >= self.config.streaming_constant_weight).long()
            delay_mask = streaming_regime != 0
        # Apply the same delay sampling/history selection used by the regular
        # policy path before constructing model inputs. Without this call,
        # observation_delay_max_* only existed in the inference helper and had
        # no effect on training batches.
        batch = self._prepare_batch(batch, update_tactile_history=False, delay_mask=delay_mask)
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("action_is_pad")
        loss_dict: dict[str, float] = {}
        result = self.model.forward(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            actions,
            noise,
            time,
            observation_delay_chunks=batch.get("observation_delay_chunks"),
            observation_delay_tokens=batch.get("observation_delay_tokens"),
            tactile_batch=batch,
            streaming_regime=streaming_regime,
        )
        summary_loss = None
        if isinstance(result, tuple):
            losses, prediction_errors, valid_targets = result
            summary_loss = prediction_errors.sum(dim=1) / valid_targets.sum(dim=1).clamp_min(1)
            loss_dict["tactile/summary_prediction_mse"] = summary_loss.mean().item()
            per_offset = prediction_errors.sum(dim=0) / valid_targets.sum(dim=0).clamp_min(1)
            for offset, mse in zip(FM_TACTILE_SUMMARY_OFFSETS, per_offset.detach().tolist(), strict=True):
                loss_dict[f"tactile/summary_prediction_mse_{offset}"] = mse
            summary_loss = self.config.fm_tactile_summary_aux_weight * summary_loss
        else:
            losses = result
        if (
            self.config.use_tactile_cfg_gate or self.config.use_tactile_reconstruction
        ) and actions_is_pad is not None:
            # Auxiliary head supervision covers only the current observation.
            actions_is_pad = actions_is_pad[:, :1]
        if self.config.use_tactile_cfg_gate:
            strength = self.model._last_tactile_cfg_lambda
            loss_dict.update(
                tactile_cfg_lambda_mean=strength.mean().item(),
                tactile_cfg_lambda_min=strength.min().item(),
                tactile_cfg_lambda_max=strength.max().item(),
            )
        action_feature = self.config.action_feature
        if action_feature is None:
            raise ValueError("SmolVLA requires an action output feature.")
        if not self.config.use_tactile_reconstruction:
            losses = losses[:, :, : action_feature.shape[0]]
        if self.config.has_fm_tactile_history or getattr(self.config, "tactile_adarms_uses_ca0", False):
            diagnostics = getattr(self.model, "_last_tactile_training_errors", None)
            if diagnostics is not None:
                valid = (
                    ~actions_is_pad[:, 0]
                    if actions_is_pad is not None
                    else torch.ones(losses.shape[0], dtype=torch.bool, device=losses.device)
                )
                per_sample = {
                    name: value[:, : action_feature.shape[0]].mean(dim=-1)
                    for name, value in diagnostics.items()
                }
                per_sample["ca0_a0_rms"] = per_sample["ca0_a0_mse"].sqrt()
                per_sample["ca0_target_improvement"] = (
                    per_sample["a0_target_mse"] - per_sample["ca0_target_mse"]
                )
                per_sample["ca0_better_fraction"] = (
                    per_sample["ca0_target_mse"] < per_sample["a0_target_mse"]
                ).float()
                for name, value in per_sample.items():
                    loss_dict[f"tactile/{name}"] = (
                        torch.where(valid, value, 0).sum() / valid.sum().clamp_min(1)
                    ).item()
        loss_dict["losses_after_forward"] = losses.clone().mean().item()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone().mean().item()

        # Remove padding
        if not self.config.use_tactile_reconstruction:
            losses = losses[:, :, : self.config.action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone().mean().item()

        if actions_is_pad is None:
            action_loss_per_sample = losses.mean(dim=(1, 2))
        else:
            num_valid = ((~actions_is_pad).sum(dim=1) * losses.shape[-1]).clamp_min(1)
            action_loss_per_sample = losses.sum(dim=(1, 2)) / num_valid
        if actions_is_pad is None:
            action_loss = action_loss_per_sample.mean()
        else:
            num_valid = ((~actions_is_pad).sum() * losses.shape[-1]).clamp_min(1)
            action_loss = losses.sum() / num_valid
        if summary_loss is not None:
            loss_dict["action_loss"] = action_loss.item()
            loss_dict["tactile/summary_aux_loss"] = summary_loss.mean().item()

        if reduction == "none":
            # Return per-sample losses (B,) by averaging over valid (time, action) entries
            per_sample_loss = action_loss_per_sample
            if summary_loss is not None:
                per_sample_loss = per_sample_loss + summary_loss
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            # Default: return scalar mean loss over valid (time, action) entries
            loss = action_loss
            if summary_loss is not None:
                loss = loss + summary_loss.mean()
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def validate_chunk_input_features(self, features: tuple[FeatureSpec, ...]) -> None:
        """Preserve prepare_images' camera subset, resizing and padding semantics.

        The deployment explicitly selects physical cameras. Missing visual slots
        remain missing; prepare_images applies the checkpoint's empty-camera limit
        and masks exactly as in local inference. Never synthesize unmasked cameras.
        """
        expected = self.config.input_features or {}
        supplied = {feature.name: feature for feature in features}
        required = {name for name, feature in expected.items() if feature.type != FeatureType.VISUAL}
        if not required <= supplied.keys() or not supplied.keys() <= expected.keys():
            raise ValueError("SmolVLA requires all nonvisual inputs and only known camera features.")
        if not any(expected[name].type == FeatureType.VISUAL for name in supplied):
            raise ValueError("SmolVLA requires at least one camera.")
        for name, feature in supplied.items():
            policy_feature = expected[name]
            if policy_feature.type == FeatureType.VISUAL:
                shape = policy_feature.shape
                if len(shape) != 3 or shape[0] != 3 or feature.kind != "rgb":
                    raise ValueError(f"SmolVLA requires RGB camera inputs: {name}.")
                if self.config.resize_imgs_with_padding is None and feature.shape != (
                    shape[1],
                    shape[2],
                    shape[0],
                ):
                    raise ValueError(f"RGB feature shape differs without policy resizing: {name}.")
            elif feature.kind != "tensor" or feature.shape != tuple(policy_feature.shape):
                raise ValueError(f"Tensor feature shape differs from checkpoint: {name}.")

    def prepare_images(self, batch):
        """Apply SmolVLA preprocessing to the images, like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.
        """
        images = []
        img_masks = []
        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [key for key in self.config.image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                "All image features are missing from the batch. At least one expected. "
                f"(batch: {batch.keys()}) (image_features: {self.config.image_features})"
            )
        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if img.dtype == torch.uint8:
                img = img.to(torch.float32) / 255.0
            if self.config.resize_imgs_with_padding is not None:
                # SmolVLA stores the target as (width, height); the shared helper expects (height, width).
                img = resize_with_pad(
                    img,
                    self.config.resize_imgs_with_padding[1],
                    self.config.resize_imgs_with_padding[0],
                    pad_value=0,
                )

            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            img = img * 2.0 - 1.0

            bsize = img.shape[0]
            device = img.device
            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)

        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def _pi_aloha_decode_state(self, state):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
        return state

    def _pi_aloha_encode_actions(self, actions):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
        return actions

    def _pi_aloha_encode_actions_inv(self, actions):
        # Flip the joints again.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
        return actions

    def prepare_state(self, batch):
        """Pad state to the configured dynamic state projection dimension."""
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        if state.shape[-1] > self.config.state_dim:
            raise ValueError(
                f"SmolVLA received state dimension {state.shape[-1]}, but state_dim={self.config.state_dim}. "
                "Set --policy.state_dim to the dataset state dimension."
            )
        state = pad_vector(state, self.config.state_dim)
        return state

    def prepare_action(self, batch):
        """Pad action to the configured dynamic action projection dimension."""
        if batch[ACTION].shape[-1] > self.config.action_dim:
            raise ValueError(
                f"SmolVLA received action dimension {batch[ACTION].shape[-1]}, "
                f"but action_dim={self.config.action_dim}. "
                "Set --policy.action_dim to the dataset action dimension."
            )
        actions = pad_vector(batch[ACTION], self.config.action_dim)
        return actions

    def _get_default_peft_targets(self) -> dict[str, Any]:
        """Return default PEFT target modules for SmolVLA fine-tuning."""
        common_projections = (
            "state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out|"
            "observation_delay_embedding|observation_delay_adarms|observation_delay_adaln_zero|"
            "observation_delay_token_embedding|"
            "tactile_encoder|tactile_adarms|"
            "tactile_token_tcn_in|tactile_token_tcn_1|"
            "tactile_token_tcn_2|tactile_token_out"
            "|vlm_tactile_encoder|vlm_tactile_token_tcn_in|vlm_tactile_token_tcn_1|"
            "vlm_tactile_token_tcn_2|vlm_tactile_token_out|vlm_tactile_projector"
        )
        if self.config.use_noise_adarms and not self.config.use_noise_embedding:
            common_projections = common_projections.replace("action_time_mlp_in|action_time_mlp_out|", "")
        if self.config.use_tactile_hmm:
            common_projections = common_projections.replace("tactile_adarms|", "")
        target_modules = rf"(model\.vlm_with_expert\.lm_expert\..*\.(q|v)_proj|model\.({common_projections}))"
        modules_to_save = []
        if (
            self.config.use_noise_adarms
            or self.config.use_tactile_adarms
            or self.config.use_tactile_cross_attention
            or self.config.use_fm_tactile_kv_cache
        ):
            # New zero-initialized modulation weights must train in full under PEFT.
            modules_to_save = [
                name
                for name, module in self.named_modules()
                if isinstance(module, (nn.Linear, nn.RMSNorm))
                and (
                    ".noise_adarms." in name
                    or ".tactile_adaln_zero." in name
                    or ".tactile_cross_" in name
                    or ".tactile_kv_" in name
                    or ".tactile_serial_" in name
                    or (self.config.use_noise_adarms and name in ("model.time_mlp_in", "model.time_mlp_out"))
                )
            ]
        if self.config.use_tactile_finger_tokens:
            modules_to_save.extend(
                name
                for name, module in self.named_modules()
                if isinstance(module, nn.Embedding) and name.endswith("tactile_finger_embedding")
            )
        if self.config.use_fm_tactile_patch_tokens:
            target_modules = target_modules.replace("|tactile_encoder|", "|")
            modules_to_save.extend(("model.tactile_encoder", "model.tactile_patch_position_embedding"))
        if self.config.use_fm_tactile_global_token:
            modules_to_save.append("model.tactile_global_encoder")
        if self.config.use_fm_tactile_transformer:
            modules_to_save.append("model.tactile_cls_token")
            modules_to_save.extend(
                f"model.vlm_with_expert.tactile_transformer_layers.{i}"
                for i in range(self.config.fm_tactile_transformer_num_layers)
            )
        if self.config.use_tactile_hmm:
            modules_to_save.append("model.tactile_adarms")
        if self.config.use_fm_tactile_summary_token:
            modules_to_save.append("model.tactile_summary_token")
        if self.config.use_fm_tactile_summary_aux_loss:
            modules_to_save.append("model.tactile_summary_decoder")
        return {
            "target_modules": target_modules,
            "modules_to_save": modules_to_save,
        }

    def _validate_peft_config(self, peft_config) -> None:
        """Validate PEFT configuration for SmolVLA."""
        if self.config.use_tactile_cfg_gate:
            raise ValueError("use_tactile_cfg_gate trains only the gate and does not support PEFT")
        if self.config.use_tactile_reconstruction:
            raise ValueError("use_tactile_reconstruction trains only the reconstruction MLP without PEFT")
        super()._validate_peft_config(peft_config)
        if not self.config.load_vlm_weights:
            import logging

            logging.warning(
                "Training SmolVLA from scratch using PEFT. This is unlikely to yield good results. "
                "Set `load_vlm_weights=True` to fine-tune the existing policy."
            )


def pad_tensor(tensor, max_len, pad_value=0):
    """
    Efficiently pads a tensor along sequence dimension to match max_len.

    Args:
        tensor (torch.Tensor): Shape (B, L, ...) or (B, L).
        max_len (int): Fixed sequence length.
        pad_value (int/float): Value for padding.

    Returns:
        torch.Tensor: Shape (B, max_len, ...) or (B, max_len).
    """
    b, d = tensor.shape[:2]

    # Create a padded tensor of max_len and copy the existing values
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]), pad_value, dtype=tensor.dtype, device=tensor.device
    )
    padded_tensor[:, :d] = tensor  # Efficient in-place copy

    return padded_tensor


class VLAFlowMatching(nn.Module):
    """
    SmolVLA

    [Paper]()

    Designed by Hugging Face.
    ┌──────────────────────────────┐
    │                 actions      │
    │                    ▲         │
    │ ┌─────────┐      ┌─|────┐    │
    │ |         │────► │      │    │
    │ |         │ kv   │      │    │
    │ |         │────► │Action│    │
    │ |   VLM   │cache │Expert│    |
    │ │         │────► |      │    │
    │ │         │      │      │    │
    │ └▲──▲───▲─┘      └───▲──┘    |
    │  │  |   |            │       |
    │  |  |   |          noise     │
    │  │  │ state                  │
    │  │ language tokens           │
    │  image(s)                    │
    └──────────────────────────────┘
    """

    def __init__(self, config: SmolVLAConfig, rtc_processor: RTCProcessor | None = None):
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithExpertModel(
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
            device=self.config.device if self.config.device is not None else "auto",
            use_observation_delay_adarms=self.config.use_observation_delay_adarms,
            use_observation_delay_adaln_zero=self.config.use_observation_delay_adaln_zero,
            use_noise_adarms=self.config.use_noise_adarms,
            use_tactile_adarms=self.config.use_tactile_adarms,
            tactile_residual_delta=self.config.use_tactile_hmm,
            use_tactile_cross_attention=self.config.use_tactile_cross_attention,
            use_fm_tactile_kv_cache=self.config.use_fm_tactile_kv_cache,
            use_fm_tactile_kv_self_attention=self.config.use_fm_tactile_kv_self_attention,
            use_fm_tactile_serial_attention=self.config.use_fm_tactile_serial_attention,
            use_tactile_self_attention=self.config.use_tactile_self_attention,
            fm_tactile_stop_gradient_to_vlm=self.config.fm_tactile_stop_gradient_to_vlm,
            use_modality_count_bias=self.config.use_modality_count_bias,
            tactile_transformer_num_layers=(
                config.fm_tactile_transformer_num_layers if config.use_fm_tactile_transformer else 0
            ),
            tactile_cls_reads_patches=config.fm_tactile_cls_attention == "cls_reads_patches",
            tactile_cls_in_suffix=config.use_fm_tactile_cls_suffix,
        )
        # The pretrained SmolVLM loader uses bfloat16 weights by default, while
        # the action expert and auxiliary projections are initialized in float32.
        # FSDP requires uniform original dtypes within each wrapped unit; keep
        # the default policy dtype uniform when no explicit dtype was requested.
        if self.config.dtype in (None, torch.float32):
            self.vlm_with_expert.float()
        self.state_proj = nn.Linear(
            self.config.state_dim, self.vlm_with_expert.config.text_config.hidden_size
        )
        self.action_in_proj = nn.Linear(self.config.action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size
        )
        if self.config.use_noise_adarms:
            width = self.vlm_with_expert.expert_hidden_size
            self.time_mlp_in = nn.Linear(width, width)
            self.time_mlp_out = nn.Linear(width, width)
            if not self.config.use_noise_embedding:
                self.action_time_mlp_in.requires_grad_(False)
                self.action_time_mlp_out.requires_grad_(False)

        self._delay_max = max(
            self.config.observation_delay_max_chunks,
            self.config.observation_delay_max_tokens,
        )
        delay_width = self.vlm_with_expert.expert_hidden_size

        def delay_encoder() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(delay_width, delay_width), nn.SiLU(), nn.Linear(delay_width, delay_width)
            )

        self.observation_delay_embedding = (
            (
                delay_encoder()
                if self.config.use_observation_delay_sincos
                else nn.Embedding(self._delay_max + 1, delay_width)
            )
            if self.config.use_observation_delay_embedding and self._delay_max > 0
            else None
        )
        self.observation_delay_adarms = (
            nn.Sequential(
                nn.Linear(delay_width if self.config.use_observation_delay_sincos else 1, delay_width),
                nn.SiLU(),
                nn.Linear(self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size),
            )
            if (self.config.use_observation_delay_adarms or self.config.use_observation_delay_adaln_zero)
            and self._delay_max > 0
            else None
        )
        self.observation_delay_token_embedding = (
            (
                delay_encoder()
                if self.config.use_observation_delay_sincos
                else nn.Embedding(self._delay_max + 1, delay_width)
            )
            if self.config.use_observation_delay_token and self._delay_max > 0
            else None
        )
        self.tactile_global_encoder: nn.Sequential | None = None
        self.tactile_cls_token: nn.Embedding | None = None
        if self.config.use_tactile:
            # LazyLinear keeps the policy compatible with both the UniVTAC
            # marker layout (2 x 63 x 2 per hand) and flattened tactile arrays
            # from other datasets without hard-coding a sensor width.
            tactile_hidden = self.vlm_with_expert.expert_hidden_size
            self.tactile_encoder = (
                nn.Sequential(
                    nn.Linear(FM_TACTILE_PATCH_FEATURES, tactile_hidden)
                    if config.use_fm_tactile_patch_tokens
                    else nn.LazyLinear(tactile_hidden),
                    nn.SiLU(),
                    nn.Linear(tactile_hidden, tactile_hidden),
                )
                if not config.use_tactile_hmm or config.has_fm_tactile_history
                else None
            )
            self.tactile_finger_embedding = (
                nn.Embedding(2, tactile_hidden) if self.config.use_tactile_finger_tokens else None
            )
            if config.use_fm_tactile_patch_tokens:
                self.tactile_patch_position_embedding = nn.Embedding(FM_TACTILE_PATCH_COUNT, tactile_hidden)
                nn.init.normal_(self.tactile_patch_position_embedding.weight, std=0.02)
            if config.use_fm_tactile_global_token:
                self.tactile_global_encoder = nn.Sequential(
                    nn.Linear(math.prod(FM_TACTILE_GRID_SHAPE) * 2 * 2, tactile_hidden),
                    nn.SiLU(),
                    nn.Linear(tactile_hidden, tactile_hidden),
                )
            if config.use_fm_tactile_transformer:
                self.tactile_cls_token = nn.Embedding(1, tactile_hidden)
                nn.init.normal_(self.tactile_cls_token.weight, std=0.02)
            if self.config.use_tactile_tcn:
                width = self.vlm_with_expert.expert_hidden_size
                self.tactile_token_tcn_in = nn.Linear(width, width)
                self.tactile_token_tcn_1 = nn.Linear(3 * width, width)
                self.tactile_token_tcn_2 = nn.Linear(3 * width, width)
                self.tactile_token_out = nn.Linear(width, width)
            else:
                self.tactile_token_tcn_in = None
                self.tactile_token_tcn_1 = None
                self.tactile_token_tcn_2 = None
                self.tactile_token_out = None
            if config.use_tactile_hmm:
                self.tactile_adarms = nn.Embedding(TACTILE_HMM_STATES, tactile_hidden)
            elif config.use_tactile_adarms:
                condition_width = tactile_hidden
                if config.fm_tactile_cls_injection == "adaln":
                    stride = 5 if config.use_tactile_tcn else 1
                    condition_width *= config.get_tactile_history_length() // stride
                self.tactile_adarms = nn.Sequential(
                    nn.Linear(condition_width, tactile_hidden),
                    nn.SiLU(),
                    nn.Linear(tactile_hidden, tactile_hidden),
                )
            else:
                self.tactile_adarms = None
        else:
            self.tactile_encoder = None
            self.tactile_adarms = None

        self.vlm_tactile_encoder = None
        self.vlm_tactile_projector = None
        if self.config.use_vlm_tactile_token:
            width = self.vlm_with_expert.expert_hidden_size
            self.vlm_tactile_encoder = nn.Sequential(nn.LazyLinear(width), nn.SiLU(), nn.Linear(width, width))
            self.vlm_tactile_finger_embedding = (
                nn.Embedding(2, width) if self.config.use_tactile_finger_tokens else None
            )
            self.vlm_tactile_projector = nn.Linear(width, self.vlm_with_expert.config.text_config.hidden_size)
            if self.config.use_tactile_tcn:
                tcn_width = width
                self.vlm_tactile_token_tcn_in = nn.Linear(width, tcn_width)
                self.vlm_tactile_token_tcn_1 = nn.Linear(3 * tcn_width, tcn_width)
                self.vlm_tactile_token_tcn_2 = nn.Linear(3 * tcn_width, tcn_width)
                self.vlm_tactile_token_out = nn.Linear(tcn_width, width)

        self.tactile_cfg_gate: nn.Sequential | None = None
        if self.config.use_tactile_cfg_gate:
            self.tactile_cfg_gate = nn.Sequential(
                nn.Linear(self.vlm_with_expert.expert_hidden_size, config.tactile_cfg_gate_hidden_dim),
                nn.SiLU(),
                nn.Linear(config.tactile_cfg_gate_hidden_dim, 1),
            )
            nn.init.zeros_(self.tactile_cfg_gate[-1].weight)
            nn.init.constant_(
                self.tactile_cfg_gate[-1].bias,
                math.log(
                    config.tactile_cfg_lambda_init
                    / (config.tactile_cfg_lambda_max - config.tactile_cfg_lambda_init)
                ),
            )

        self.tactile_summary_token: nn.Embedding | None = None
        self.tactile_summary_decoder: nn.Sequential | None = None
        expert_width = self.vlm_with_expert.expert_hidden_size
        if config.use_fm_tactile_summary_token:
            self.tactile_summary_token = nn.Embedding(1, expert_width)
            nn.init.normal_(self.tactile_summary_token.weight, std=0.02)
        if config.use_fm_tactile_summary_aux_loss:
            self.tactile_summary_decoder = nn.Sequential(
                nn.Linear(expert_width, expert_width),
                nn.SiLU(),
                nn.Linear(expert_width, len(FM_TACTILE_SUMMARY_OFFSETS) * self._tactile_marker_width()),
            )

        self.tactile_reconstruction: nn.Sequential | None = None
        if self.config.use_tactile_reconstruction:
            tactile_width = self._tactile_marker_width()
            if self.config.use_tactile_finger_tokens:
                tactile_width //= 2
            self.tactile_reconstruction = nn.Sequential(
                nn.Linear(self.vlm_with_expert.expert_hidden_size, config.tactile_reconstruction_hidden_dim),
                nn.SiLU(),
                nn.Linear(
                    config.tactile_reconstruction_hidden_dim,
                    tactile_width,
                ),
            )

        self.set_requires_grad()
        if self.config.use_tactile_cfg_gate or self.config.use_tactile_reconstruction:
            self.train(self.training)
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )

        self.add_image_special_tokens = self.config.add_image_special_tokens
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)
        self.prefix_length = self.config.prefix_length
        self.rtc_processor = rtc_processor
        self._stream_head_state: dict[str, Tensor] | None = None
        self._last_tactile_training_errors: dict[str, Tensor] | None = None

        # Compile model if requested
        if config.compile_model:
            self.sample_actions = torch.compile(  # type: ignore[method-assign]
                self.sample_actions,
                mode=config.compile_mode,
            )
            self.forward = torch.compile(self.forward, mode=config.compile_mode)  # type: ignore[method-assign]

    def _rtc_enabled(self):
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def set_requires_grad(self) -> None:
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj
        if self.config.use_tactile_cfg_gate or self.config.use_tactile_reconstruction:
            head = self.tactile_cfg_gate if self.config.use_tactile_cfg_gate else self.tactile_reconstruction
            assert head is not None
            for parameter in self.parameters():
                # Assignment also supports the unmaterialized tactile LazyLinear.
                parameter.requires_grad = False
            head.requires_grad_(True)

    def train(self, mode: bool = True) -> "VLAFlowMatching":
        if getattr(self.config, "use_tactile_cfg_gate", False) or getattr(
            self.config, "use_tactile_reconstruction", False
        ):
            # The policy wrapper remains in training mode for observation-delay
            # sampling, while the frozen model always uses inference behavior.
            super().train(False)
            head = self.tactile_cfg_gate if self.config.use_tactile_cfg_gate else self.tactile_reconstruction
            assert head is not None
            head.train(mode)
            return self
        return super().train(mode)

    def _tactile_cfg_strength(self, suffix_out: Tensor, action_count: int) -> Tensor:
        """Predict [B, 1] strength from the newest final T, after any history tokens."""
        assert self.tactile_cfg_gate is not None
        end = -(action_count + 1 + int(self._use_tactile_summary()))
        frame_size = self._fm_tactile_suffix_frame_size()
        tactile_hidden = suffix_out[:, end - frame_size : end].detach().mean(1)
        logits = self.tactile_cfg_gate(tactile_hidden.to(self.tactile_cfg_gate[0].weight.dtype))
        return self.config.tactile_cfg_lambda_max * torch.sigmoid(logits.float())

    @torch.no_grad()
    def _record_tactile_training_errors(
        self, raw: Tensor, tactile: Tensor, target: Tensor, fused: Tensor | None = None
    ) -> None:
        """Keep detached per-dimension errors; the wrapper excludes padded targets/dimensions."""
        self._last_tactile_training_errors = {
            "a0_target_mse": (raw.float() - target.float()).square(),
            "ca0_target_mse": (tactile.float() - target.float()).square(),
            "ca0_a0_mse": (tactile.float() - raw.float()).square(),
        }
        if fused is not None:
            self._last_tactile_training_errors["fused_target_mse"] = (fused.float() - target.float()).square()

    def sample_noise(self, shape, device):
        return sample_noise(shape, device)

    def sample_time(self, bsize, device):
        return sample_time_beta(bsize, device, alpha=1.5, beta=1.0, scale=0.999, offset=0.001)

    def _delay_tensor(self, delay_chunks, delay_tokens, *, batch_size, device):
        if self._delay_max <= 0:
            return torch.zeros(batch_size, device=device, dtype=torch.long)
        delay = delay_tokens if self.config.observation_delay_max_tokens else delay_chunks
        if delay is None:
            delay = torch.zeros(batch_size, device=device, dtype=torch.long)
        if delay.ndim > 1:
            delay = delay[:, -1]
        return delay.to(device=device, dtype=torch.long).clamp(0, self._delay_max)

    def _delay_position_encoding(self, delay: Tensor, action_count: int) -> Tensor:
        """Transformer sin/cos features of action ages in control steps, without clipping d+i."""
        if self.config.observation_delay_max_chunks:
            delay = delay * self.config.streaming_chunk_size
        positions = delay[:, None].float() + torch.arange(action_count, device=delay.device).float()[None, :]
        return self._fm_position_encoding(positions)

    def _fm_position_encoding(self, positions: Tensor) -> Tensor:
        width = self.vlm_with_expert.expert_hidden_size
        frequencies = torch.exp(
            -math.log(10_000.0) * torch.arange(0, width, 2, device=positions.device).float() / width
        )
        angles = positions[..., None] * frequencies
        return torch.cat([angles.sin(), angles.cos()], dim=-1)[..., :width]

    def _delay_token_count(self, action_count: int) -> int:
        if self.observation_delay_token_embedding is None:
            return 0
        return action_count if getattr(self.config, "use_observation_delay_sincos", False) else 1

    def _find_tactile_key(self, batch, side: str, *, history: bool = False):
        names = list(self.config.tactile_feature_names)
        suffix = "_history" if history else ""
        candidates = []
        for name in names:
            if side in name.lower():
                candidates.extend([f"{name}{suffix}", f"{name.replace('.', '_')}{suffix}"])
        candidates.extend(
            [
                f"observation.tactile.{side}_marker{suffix}",
                f"observation.tactile_{side}_marker{suffix}",
                f"tactile_{side}_marker{suffix}",
                f"tactile.{side}_marker{suffix}",
            ]
        )
        for candidate in candidates:
            if candidate in batch:
                return candidate
        for key in batch:
            lowered = key.lower()
            if "tactile" in lowered and side in lowered and (not history or "history" in lowered):
                return key
        return None

    @staticmethod
    def _causal_conv_inputs(x: Tensor, *, dilation: int) -> Tensor:
        """Build the three causal taps used by the Pi05 tactile TCN."""
        length = x.shape[1]
        taps = []
        for lag in (2 * dilation, dilation, 0):
            if lag == 0:
                taps.append(x)
            elif lag >= length:
                taps.append(x[:, :0].new_zeros(x.shape[0], length, x.shape[2]))
            else:
                taps.append(F.pad(x[:, :-lag], (0, 0, lag, 0)))
        return torch.cat(taps, dim=-1)

    def _tactile_frame_values(self, batch, *, vlm: bool = False) -> tuple[Tensor, Tensor]:
        """Return left/right marker frames as ``[B, H, ...]`` tensors."""
        values = []
        history_length = self.config.get_tactile_history_length(vlm=vlm)
        for side in ("left", "right"):
            key = self._find_tactile_key(batch, side)
            if key is None:
                raise ValueError(
                    "use_tactile=True requires left and right tactile marker features; "
                    f"available keys: {sorted(batch)}"
                )
            value = batch[key]
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(dtype=torch.float32)
            original_value = value
            # Runtime inputs are one current frame. Training inputs may carry
            # an observation axis; the tactile history is handled separately.
            if value.ndim >= 5:
                value = value[:, -1:]
            elif value.ndim == 4:
                value = value[:, None]
            elif value.ndim == 3:
                value = value[None, None]
            else:
                raise ValueError(f"Unsupported tactile marker shape for {key}: {tuple(value.shape)}")
            history_key = self._find_tactile_key(batch, side, history=True)
            if vlm and f"{key}_vlm_history" in batch:
                history_key = f"{key}_vlm_history"
            use_history = (
                self.config.has_fm_tactile_history
                or self.config.use_tactile_tcn
                or getattr(self.config, "use_vlm_tactile_token", False)
            )
            if use_history and history_key is not None:
                history = batch[history_key]
                if not torch.is_tensor(history):
                    history = torch.as_tensor(history)
                value = history.to(dtype=torch.float32)
                if value.ndim < 5:
                    raise ValueError("Tactile history must have shape (B, H, ...)")
                expected = history_length
                if value.shape[1] != expected:
                    raise ValueError(f"Expected tactile history length {expected}, got {value.shape[1]}")
            elif use_history and original_value.ndim >= 5:
                if vlm:
                    # Match delayed prefix images/state during training. FM
                    # still receives tactile history ending at the current frame.
                    delay = self._delay_tensor(
                        batch.get("observation_delay_chunks"),
                        batch.get("observation_delay_tokens"),
                        batch_size=value.shape[0],
                        device=value.device,
                    )
                    if self.config.observation_delay_max_chunks:
                        delay = delay * self.config.streaming_chunk_size
                    indices = (
                        original_value.shape[1]
                        - 1
                        + torch.arange(1 - history_length, 1, device=value.device)[None]
                        - delay[:, None]
                    )
                    value = original_value[
                        torch.arange(value.shape[0], device=value.device)[:, None],
                        indices.clamp(0, original_value.shape[1] - 1),
                    ]
                elif self.config.has_fm_tactile_history and self.config.fm_tactile_token_history_stride > 1:
                    offsets = self.config.fm_tactile_history_delta_indices
                    dataset_offsets = self.config.tactile_history_delta_indices
                    if not batch.get("_runtime_tactile_history", False) and original_value.shape[1] == len(
                        dataset_offsets
                    ):
                        # Dataset tensors contain the union of FM and VLM frame offsets.
                        indices = [dataset_offsets.index(offset) for offset in offsets]
                        value = original_value[:, indices]
                    else:
                        # Runtime tensors contain every received frame in the history span.
                        indices = (
                            original_value.shape[1] - 1 + torch.tensor(list(offsets), device=value.device)
                        )
                        value = original_value.index_select(1, indices.clamp_min(0))
                else:
                    value = original_value[:, -history_length:]
            if use_history and history_key is None:
                expected = history_length
                if value.shape[1] == 1 and expected > 1:
                    value = value.expand(-1, expected, *value.shape[2:])
                elif value.shape[1] < expected:
                    value = torch.cat(
                        [value[:, :1].expand(-1, expected - value.shape[1], *value.shape[2:]), value], dim=1
                    )
                else:
                    value = value[:, -expected:]
            values.append(value)
        return values[0], values[1]

    def _tactile_marker_values(self, value: Tensor) -> Tensor:
        """Select the configured representation from preprocessed marker coordinates."""
        delta = getattr(self.config, "use_tactile_delta", False)
        current_only = getattr(self.config, "use_tactile_current_only", False)
        if not (delta or current_only):
            return value
        if value.ndim < 3 or value.shape[-3] != 2 or value.shape[-1] != 2:
            raise ValueError(
                "Delta and current-only tactile inputs require marker shape [..., 2, markers, 2]"
            )
        current = value[..., 1, :, :]
        return current - value[..., 0, :, :] if delta else current

    def _mirror_tactile_grid(self, left: Tensor, right: Tensor) -> Tensor:
        """Pair marker values as [..., row, column, finger, xy] in the left finger's axes."""
        if left.shape[-2:] != (math.prod(FM_TACTILE_GRID_SHAPE), 2) or left.shape != right.shape:
            raise ValueError(
                "use_tactile_mirror requires matching UniVTAC marker grids with 63 XY pairs per finger"
            )
        left_grid = left.unflatten(-2, FM_TACTILE_GRID_SHAPE)
        right_grid = right.unflatten(-2, FM_TACTILE_GRID_SHAPE).flip(-2)
        right_x, right_y = right_grid.unbind(-1)
        # Displacements reflect about zero. Image-size coordinates reflect about x=0.5.
        right_x = -right_x if self.config.use_tactile_delta else 1.0 - right_x
        return torch.stack((left_grid, torch.stack((right_x, right_y), dim=-1)), dim=-2)

    def _tactile_encoder_inputs(self, left: Tensor, right: Tensor) -> Tensor:
        """Prepare [B, H, D] or [B, H, finger, D] inputs for the tactile MLP."""
        left = self._tactile_marker_values(left)
        right = self._tactile_marker_values(right)
        if self.config.use_tactile_mirror:
            grid = self._mirror_tactile_grid(left, right)
            # Keep each finger's marker features contiguous when flattening for the MLP.
            fingers = grid.movedim(-2, 2).flatten(3)
            return fingers if self.config.use_tactile_finger_tokens else fingers.flatten(2)

        left = left.flatten(2)
        right = right.flatten(2)
        if self.config.use_tactile_finger_tokens:
            if left.shape != right.shape:
                raise ValueError("Finger tokens require matching left/right marker widths")
            return torch.stack((left, right), dim=2)
        return torch.cat((left, right), dim=-1)

    @staticmethod
    def _fm_tactile_patches(grid: Tensor) -> Tensor:
        """Extract row-major patches with interleaved left/right XY values at each marker."""
        patches = [
            grid[:, :, row : row + FM_TACTILE_PATCH_HEIGHT, col : col + FM_TACTILE_PATCH_WIDTH].flatten(2)
            for row in FM_TACTILE_PATCH_ROW_STARTS
            for col in FM_TACTILE_PATCH_COL_STARTS
        ]
        return torch.stack(patches, dim=2)

    def _tactile_tokens_per_frame(self, *, vlm: bool = False) -> int:
        if not vlm and getattr(self.config, "use_fm_tactile_patch_tokens", False):
            has_global_token = (
                self.config.use_fm_tactile_global_token or self.config.use_fm_tactile_transformer
            )
            return FM_TACTILE_PATCH_COUNT + int(has_global_token)
        return 2 if getattr(self.config, "use_tactile_finger_tokens", False) else 1

    def _tactile_marker_width(self) -> int:
        features = self.config.input_features or {}
        width = 0
        for side in ("left", "right"):
            key = self._find_tactile_key(features, side)
            if key is None:
                raise ValueError(f"Tactile prediction requires a resolved {side} tactile input feature")
            shape = features[key].shape
            if self.config.use_tactile_delta or self.config.use_tactile_current_only:
                if len(shape) != 3 or shape[0] != 2 or shape[-1] != 2:
                    raise ValueError(
                        "Delta and current-only tactile inputs require per-finger shape [2, markers, 2]"
                    )
                shape = shape[1:]
            width += math.prod(shape)
        return width

    def _split_tactile_prediction_batch(
        self, batch: dict[str, Tensor]
    ) -> tuple[dict[str, Tensor], Tensor, Tensor]:
        """Keep label frames out of both FM and VLM observation histories."""
        history = dict(batch)
        target_frames = []
        valid = []
        count = len(FM_TACTILE_SUMMARY_OFFSETS)
        window = len(self.config.tactile_observation_delta_indices)
        for side in ("left", "right"):
            key = self._find_tactile_key(batch, side)
            if key is None or batch[key].ndim != 5 or batch[key].shape[1] != window:
                raise ValueError(
                    f"FM tactile summary loss requires {side} tactile history with {window} frames "
                    f"including target offsets {FM_TACTILE_SUMMARY_OFFSETS}"
                )
            frames = batch[key]
            history[key] = frames[:, : 1 - count]
            target_frames.append(frames[:, -count:].detach().float())
            pad_key = f"{key}_is_pad"
            padding = batch.get(pad_key)
            if padding is not None:
                history[pad_key] = padding[:, : 1 - count]
                valid.append(~padding[:, -count:])
        target = self._tactile_encoder_inputs(*target_frames).flatten(2)
        target_chunk = torch.cat([target[:, :1], target[:, 1:] - target[:, :1]], dim=1)
        valid_targets = (
            torch.stack(valid).all(dim=0)
            if valid
            else torch.ones(target_chunk.shape[:2], device=target_chunk.device, dtype=torch.bool)
        )
        return history, target_chunk, valid_targets

    def _encode_tactile_frames(self, batch, *, vlm: bool = False) -> Tensor | None:
        """Encode each tactile frame independently before temporal fusion."""
        enabled = (
            getattr(self.config, "use_vlm_tactile_token", False)
            if vlm
            else (
                self.config.has_fm_tactile_history
                or (self.config.use_tactile_adarms and not self.config.use_tactile_hmm)
            )
        )
        if not self.config.use_tactile or not enabled:
            return None
        encoder = self.vlm_tactile_encoder if vlm else self.tactile_encoder
        if encoder is None:
            raise RuntimeError("Tactile encoder was not initialized")
        left, right = self._tactile_frame_values(batch, vlm=vlm)
        grid = None
        if not vlm and self.config.use_fm_tactile_patch_tokens:
            grid = self._mirror_tactile_grid(
                self._tactile_marker_values(left), self._tactile_marker_values(right)
            )
            frame_tactile = self._fm_tactile_patches(grid)
        else:
            frame_tactile = self._tactile_encoder_inputs(left, right)
        flattened = frame_tactile.reshape(-1, frame_tactile.shape[-1])
        first_layer = encoder[0]
        expected_width = getattr(first_layer, "in_features", None)
        if expected_width not in (None, 0, flattened.shape[-1]):
            raise ValueError(
                "Tactile encoder input width differs from the checkpoint: "
                f"expected {expected_width}, frame width {flattened.shape[-1]}"
            )
        encoded = encoder(flattened.to(first_layer.weight.dtype))
        encoded = encoded.reshape(*frame_tactile.shape[:-1], -1)
        if grid is not None and self.tactile_global_encoder is not None:
            # Match the full-frame MLP input order: all left values, then all right values.
            global_input = grid.movedim(-2, 2).flatten(2)
            global_token = self.tactile_global_encoder(
                global_input.to(self.tactile_global_encoder[0].weight.dtype)
            )
            encoded = torch.cat((global_token.unsqueeze(2), encoded), dim=2)
        return encoded

    def _encode_tactile(self, batch, *, vlm: bool = False):
        """Encode tactile history into an FM-width block, or one TCN-fused token.

        This method is intentionally called from the FM path. The VLM prefix
        cache never stores this token, so every fresh inference observation can
        replace it without recomputing the visual/language prefix.
        """
        frames = self._encode_tactile_frames(batch, vlm=vlm)
        if frames is None:
            return None
        prefix = "vlm_" if vlm else ""
        grouped_tokens = frames.ndim == 4
        if grouped_tokens:
            batch_size, history, tokens_per_frame, width = frames.shape
            # Each token within a frame has its own temporal sequence.
            frames = frames.transpose(1, 2).reshape(batch_size * tokens_per_frame, history, width)
        tcn_in = getattr(self, f"{prefix}tactile_token_tcn_in", None)
        if self.config.use_tactile_tcn and tcn_in is not None:
            x = F.gelu(tcn_in(frames))
            x = F.gelu(
                x + getattr(self, f"{prefix}tactile_token_tcn_1")(self._causal_conv_inputs(x, dilation=1))
            )
            x = F.gelu(
                x + getattr(self, f"{prefix}tactile_token_tcn_2")(self._causal_conv_inputs(x, dilation=1))
            )
            frames = getattr(self, f"{prefix}tactile_token_out")(x[:, 4::5, :])
        if grouped_tokens:
            frames = frames.reshape(batch_size, tokens_per_frame, -1, width).transpose(1, 2)
            if not vlm and self.config.use_fm_tactile_patch_tokens:
                positions = self.tactile_patch_position_embedding.weight
                if self.config.use_fm_tactile_global_token:
                    positions = F.pad(positions, (0, 0, 1, 0))
            else:
                positions = getattr(self, f"{prefix}tactile_finger_embedding").weight
            frames = frames + positions[None, None].to(frames.dtype)
            if not vlm and self.tactile_cls_token is not None:
                cls = self.tactile_cls_token.weight.to(frames.dtype).expand(*frames.shape[:2], 1, width)
                frames = torch.cat((cls, frames), dim=2)
                frames = self.vlm_with_expert.fuse_tactile_tokens(frames.flatten(0, 1)).reshape_as(frames)
            return frames.flatten(1, 2)
        return frames

    def _fm_tactile_suffix_embedding(self, embedding: Tensor | None) -> Tensor | None:
        if embedding is None:
            return None
        if getattr(self.config, "use_fm_tactile_cls_suffix", False):
            return embedding[:, :: self._tactile_tokens_per_frame()]
        if not self.config.use_fm_tactile_token:
            return None
        if getattr(self.config, "fm_tactile_cls_injection", "joint_kv") != "joint_kv":
            return embedding.unflatten(1, (-1, self._tactile_tokens_per_frame()))[:, :, 1:].flatten(1, 2)
        return embedding

    def _fm_tactile_suffix_frame_size(self) -> int:
        route = getattr(self.config, "fm_tactile_cls_injection", "joint_kv")
        if route == "token":
            return 1
        if route in ("cross_attention", "adaln"):
            return FM_TACTILE_PATCH_COUNT
        return self._tactile_tokens_per_frame()

    def _tactile_token_count(self, embedding: Tensor | None) -> int:
        if embedding is None or not (
            self.config.use_fm_tactile_token or getattr(self.config, "use_fm_tactile_cls_suffix", False)
        ):
            return 0
        return embedding.shape[1] if embedding.ndim == 3 else 1

    def _use_tactile_ca0(self) -> bool:
        if getattr(self.config, "use_fm_tactile_cls_suffix", False):
            return self.config.fm_tactile_kv_uses_ca0
        return getattr(self.config, "use_tactile_ca0", True)

    def _fm_tactile_suffix_all_actions(self) -> bool:
        if getattr(self.config, "use_fm_tactile_cls_suffix", False):
            return self.config.fm_tactile_kv_scope == "all_actions"
        return getattr(self.config, "fm_tactile_all_actions", False)

    def _has_tactile_ca0(self, tactile_count: int, tactile_condition: Tensor | None) -> bool:
        return (
            getattr(self.config, "fm_tactile_kv_uses_ca0", False)
            or bool(tactile_count and self._use_tactile_ca0())
            or (tactile_condition is not None and getattr(self.config, "tactile_adarms_uses_ca0", False))
        )

    def _prepare_tactile_kv(
        self,
        embedding: Tensor | None,
        suffix_position_ids: Tensor,
        action_count: int,
        cache: TactileKVCache | None = None,
        *,
        suffix_tactile_count: int = 0,
    ) -> tuple[TactileKVCache | None, Tensor | None]:
        if not getattr(self.config, "use_fm_tactile_kv_cache", False):
            return None, None
        if embedding is None:
            raise ValueError("FM tactile K/V cache requires a tactile observation")

        if cache is None:
            cache = {}
        if not cache:
            cls_count = suffix_tactile_count if self.config.use_fm_tactile_cls_suffix else 0
            cross_positions = cross_attention_position_ids(
                suffix_position_ids, cls_start=self._delay_token_count(action_count), cls_count=cls_count
            )
            tokens = embedding if embedding.ndim == 3 else embedding[:, None, :]
            stride = (5 if self.config.use_tactile_tcn else 1) * self.config.fm_tactile_token_history_stride
            frame_size = self._tactile_tokens_per_frame()
            frames = torch.arange(tokens.shape[1], device=tokens.device) // frame_size
            offsets = (frames - frames[-1]) * stride
            project_options = {}
            if self.config.fm_tactile_cls_injection != "joint_kv":
                # Keep chronological patches first so CLS can be excluded by layer.
                grouped = tokens.unflatten(1, (-1, frame_size))
                tokens = grouped[:, :, 1:].flatten(1, 2)
                frame_offsets = offsets[::frame_size]
                offsets = frame_offsets.repeat_interleave(frame_size - 1)
                if self.config.fm_tactile_cls_injection == "cross_attention":
                    tokens = torch.cat((tokens, grouped[:, :, 0]), dim=1)
                    offsets = torch.cat((offsets, frame_offsets))
                    if not self.config.use_fm_tactile_cls_kv_self_attention:
                        project_options["cross_only_token_count"] = grouped.shape[1]
            cache.update(
                self.vlm_with_expert.project_tactile_kv(
                    tokens,
                    cross_position_ids=cross_positions[:, -action_count, None] + offsets,
                    self_position_ids=suffix_position_ids[:, -action_count, None] + offsets,
                    **project_options,
                )
            )

        receivers = torch.zeros_like(suffix_position_ids[0], dtype=torch.bool)
        action_start = receivers.shape[0] - action_count
        scope = self.config.fm_tactile_kv_scope
        if scope == "ca0":
            receivers[action_start - 1] = True
        elif scope == "first_chunk":
            receivers[action_start : action_start + self.config.streaming_chunk_size] = True
        else:
            receivers[action_start:] = True
        return cache, receivers

    def _use_tactile_summary(self) -> bool:
        return getattr(self.config, "use_fm_tactile_summary_token", False)

    def _prefix_tactile_keys(self, pad_masks: Tensor) -> Tensor:
        """VLM tactile is the final valid prefix block, before optional padding."""
        if not getattr(self.config, "use_vlm_tactile_token", False):
            return torch.zeros_like(pad_masks)
        count = self.config.get_tactile_history_length(vlm=True)
        if self.config.use_tactile_tcn:
            count //= 5
        count *= self._tactile_tokens_per_frame(vlm=True)
        positions = torch.arange(pad_masks.shape[1], device=pad_masks.device)[None, :]
        end = torch.where(pad_masks, positions + 1, 0).amax(-1, keepdim=True)
        return pad_masks & (positions >= end - count) & (positions < end)

    def _tactile_position_ids(
        self, positions: Tensor, tactile_mask: Tensor, *, tokens_per_frame: int, frame_interval: int = 1
    ) -> Tensor:
        """Preserve TCN summary endpoints and share one position across each frame."""
        stride = 5 if getattr(self.config, "use_tactile_tcn", False) else 1
        ordinal = tactile_mask.long().cumsum(-1) - 1
        starts_frame = ordinal % tokens_per_frame == 0
        extra = torch.where(starts_frame, stride - 1, -1)
        if frame_interval > 1:
            extra = extra + (starts_frame & (ordinal > 0)) * (frame_interval - 1) * stride
        return positions + (extra * tactile_mask).cumsum(-1)

    def _fm_tactile_position_ids(
        self, positions: Tensor, tactile_mask: Tensor, tactile_start: int, tactile_count: int, has_ca0: bool
    ) -> Tensor:
        end = tactile_start + tactile_count
        frame_interval = getattr(self.config, "fm_tactile_token_history_stride", 1)
        if tactile_count and getattr(self.config, "use_fm_tactile_cls_suffix", False):
            positions[:, end:] -= tactile_count
            stride = (5 if self.config.use_tactile_tcn else 1) * frame_interval
            offsets = torch.arange(1 - tactile_count, 1, device=positions.device) * stride
            positions[:, tactile_start:end] = positions[:, end : end + 1] + offsets
        else:
            positions = self._tactile_position_ids(
                positions,
                tactile_mask,
                tokens_per_frame=self._fm_tactile_suffix_frame_size(),
                frame_interval=frame_interval,
            )
        if tactile_count and self._use_tactile_summary():
            # S shares the latest tactile frame's position.
            positions[:, end:] -= 1
            end += 1
        if has_ca0:
            positions[:, end + 1 :] -= 1
        return positions

    def _encode_tactile_adarms(
        self, batch: dict[str, Tensor] | None, tactile_embedding: Tensor | None = None
    ) -> Tensor | None:
        """Project the current frame for per-layer tactile AdaLN-Zero conditioning."""
        if getattr(self, "tactile_adarms", None) is None:
            return None
        if self.config.fm_tactile_cls_injection == "adaln":
            if tactile_embedding is None:
                if batch is None:
                    return None
                tactile_embedding = self._encode_tactile(batch)
            assert tactile_embedding is not None
            cls = tactile_embedding[:, :: self._tactile_tokens_per_frame()].flatten(1)
            return self.tactile_adarms(cls.to(self.tactile_adarms[0].weight.dtype))
        if batch is None:
            return None
        if self.config.use_tactile_hmm:
            if TACTILE_HMM_STATE not in batch:
                raise ValueError("Missing causal tactile HMM state for AdaLN-Zero")
            return self.tactile_adarms(batch[TACTILE_HMM_STATE].reshape(-1).long())
        frames = self._encode_tactile_frames(batch)
        if frames is None:
            return None
        current = frames[:, -1]
        if current.ndim == 3:
            current = current.mean(1)
        return self.tactile_adarms(current)

    def _tactile_adarms_condition(
        self, condition: Tensor | None, suffix_length: int, action_count: int
    ) -> Tensor | None:
        """Add fixed position features to a shared tactile condition when enabled."""
        if (
            condition is None
            or condition.ndim != 2
            or not getattr(self.config, "tactile_adarms_per_token", False)
        ):
            return condition

        # Anchor slots at A0 so the real-action positions are independent of the
        # VLM prefix, tactile history, and any CA0 or delay tokens.
        positions = torch.arange(action_count - suffix_length, action_count, device=condition.device).float()
        return condition[:, None, :] + self._fm_position_encoding(positions).to(condition.dtype)

    def _tactile_adarms_mask(
        self, condition: Tensor | None, suffix_pad_masks: Tensor, action_count: int
    ) -> Tensor | None:
        target = getattr(self.config, "tactile_adarms_target", "all_tokens")
        if condition is None or target == "all_tokens":
            return None

        length = suffix_pad_masks.shape[1]
        action_start = length - action_count
        mask = torch.zeros(length, dtype=torch.bool, device=suffix_pad_masks.device)
        if target == "ca0":
            mask[action_start - 1] = True
        elif target == "first_chunk":
            stop = action_start + min(self.config.streaming_chunk_size, action_count)
            mask[action_start:stop] = True
        else:
            mask[action_start:] = True
        return mask[None, :, None]

    def _action_att_masks(self, batch_size: int, device, dtype):
        """Return action block boundaries for the requested streaming mode."""
        horizon = self.config.chunk_size
        if not self.config.streaming:
            boundaries = torch.ones(batch_size, horizon, device=device, dtype=dtype)
            return boundaries
        mode = self.config.streaming_attention_mode
        if mode in ("bidirectional", "mask"):
            boundaries = torch.zeros(batch_size, horizon, device=device, dtype=dtype)
            boundaries[:, 0] = 1
            return boundaries
        if mode == "causal":
            boundaries = torch.zeros(batch_size, horizon, device=device, dtype=dtype)
            boundaries[:, :: self.config.streaming_chunk_size] = 1
            return boundaries
        # random_gate uses a soft additive gate during training. Keep the
        # structural mask bidirectional so inference can use the same layout
        # without sampling a gate.
        boundaries = torch.zeros(batch_size, horizon, device=device, dtype=dtype)
        boundaries[:, 0] = 1
        return boundaries

    def _random_attention_log_gates(self, batch_size: int, device, dtype) -> Tensor:
        """Sample Master_Research-style continuous inter-chunk attention gates.

        The sampled gate is uniform on [epsilon, e], then converted to an
        additive attention bias with ``log(gate)``. Values above one therefore
        strengthen cross-chunk attention, while values below one weaken it.
        """
        chunk_count = self.config.chunk_size // self.config.streaming_chunk_size
        epsilon = torch.finfo(torch.float32).tiny
        gates = torch.empty(batch_size, chunk_count, device=device, dtype=torch.float32).uniform_(
            epsilon, math.e
        )
        return gates.log().to(dtype=dtype)

    def _make_action_attention_bias(
        self,
        log_gates: Tensor | None,
        *,
        query_length: int,
        key_length: int,
        action_query_start: int,
        action_key_start: int,
        action_count: int,
        include_ca0: bool = False,
    ) -> Tensor | None:
        """Build the additive bias used by random_gate during training."""
        if log_gates is None:
            return None
        chunk_size = self.config.streaming_chunk_size
        chunk_ids = torch.arange(action_count, device=log_gates.device) // chunk_size
        same_chunk = chunk_ids[:, None] == chunk_ids[None, :]
        query_gate = log_gates[:, chunk_ids]
        action_bias = torch.where(
            same_chunk[None], torch.zeros_like(query_gate[:, :, None]), query_gate[:, :, None]
        )
        bias = torch.zeros(
            log_gates.shape[0], query_length, key_length, device=log_gates.device, dtype=log_gates.dtype
        )
        bias[
            :,
            action_query_start : action_query_start + action_count,
            action_key_start : action_key_start + action_count,
        ] = action_bias
        if include_ca0:
            # CA0 duplicates A0's action context. Copy its inter-chunk bias
            # while moving the self key from A0 to CA0, as in the boolean mask.
            ca0_query, ca0_key = action_query_start - 1, action_key_start - 1
            if ca0_query < 0 or ca0_key < 0:
                raise ValueError("CA0 must precede the real action tokens")
            bias[:, ca0_query, action_key_start : action_key_start + action_count] = action_bias[:, 0]
            bias[:, ca0_query, ca0_key] = action_bias[:, 0, 0]
            bias[:, ca0_query, action_key_start] = 0
        return bias

    @staticmethod
    def _isolate_ca0(attention_mask: Tensor, action0_index: int, query_offset: int = 0) -> None:
        """Give CA0 A0's context with its own self key and hide CA0 from every other token."""
        ca0_index = action0_index - 1
        ca0_query = ca0_index - query_offset
        attention_mask[:, :, ca0_index] = False
        attention_mask[:, ca0_query, :] = attention_mask[:, action0_index - query_offset, :]
        attention_mask[:, ca0_query, ca0_index] = attention_mask[:, ca0_query, action0_index]
        attention_mask[:, ca0_query, action0_index] = False

    @staticmethod
    def _apply_tactile_token_mask(
        attention_mask: Tensor,
        *,
        prefix_len: int,
        action_count: int,
        query_offset: int = 0,
        delay_token: int = 0,
        tactile_token_count: int = 1,
        causal: bool = False,
        read_prefix: bool = True,
        read_vlm_tactile: bool = True,
        tactile_frame_size: int = 1,
        use_ca0: bool = True,
        ca0_reads_tactile: bool = True,
        tactile_action_count: int = 1,
        prefix_tactile_mask: Tensor | None = None,
        has_summary: bool = False,
        summary_only: bool = True,
        all_actions: bool = False,
    ) -> Tensor:
        """Route live FM tactile to CA0, the first chunk, or the full action horizon."""
        if action_count < 1 or tactile_token_count < 1:
            raise ValueError("tactile token masking requires at least one action and tactile token")
        special_offset = int(delay_token)
        tactile_index = prefix_len + special_offset
        history_end = tactile_index + tactile_token_count
        copy_action_index = history_end + int(has_summary)
        action0_index = copy_action_index + int(use_ca0)
        if attention_mask.shape[-1] < action0_index + action_count:
            raise ValueError("attention mask is shorter than the tactile-token suffix")
        tactile_query_index = tactile_index - query_offset
        copy_query_index = copy_action_index - query_offset
        action0_query_index = action0_index - query_offset
        if (
            not 0 <= tactile_query_index < attention_mask.shape[1]
            or not 0 <= action0_query_index < attention_mask.shape[1]
        ):
            raise ValueError("attention mask query rows do not cover the tactile-token suffix")

        masked = attention_mask.clone()
        # Hide tactile keys globally before adding the permitted reads.
        masked[:, :, tactile_index:copy_action_index] = False
        tactile_prefix = masked[:, tactile_query_index:copy_query_index, :prefix_len].clone()

        # T and S can read the prefix. T keeps its existing history mask and cannot read S.
        history_query_end = tactile_query_index + tactile_token_count
        tactile_rows = slice(tactile_query_index, copy_query_index)
        masked[:, tactile_rows, :] = False
        if read_prefix:
            masked[:, tactile_rows, :prefix_len] = tactile_prefix
            if not read_vlm_tactile and prefix_tactile_mask is not None:
                masked[:, tactile_rows, :prefix_len] &= ~prefix_tactile_mask[:, None, :]
        tactile_visibility = torch.ones(
            tactile_token_count, tactile_token_count, dtype=torch.bool, device=masked.device
        )
        if causal:
            times = torch.arange(tactile_token_count, device=masked.device) // tactile_frame_size
            tactile_visibility = times[None, :] <= times[:, None]
        masked[:, tactile_query_index:history_query_end, tactile_index:history_end] = tactile_visibility
        if has_summary:
            masked[:, history_query_end, tactile_index:copy_action_index] = True
        readable_tactile_start = history_end if has_summary and summary_only else tactile_index

        if not (use_ca0 and ca0_reads_tactile):
            heads = slice(action0_query_index, action0_query_index + min(tactile_action_count, action_count))
            masked[:, heads, readable_tactile_start:copy_action_index] = True
            if prefix_tactile_mask is not None:
                masked[:, heads, :prefix_len] &= ~prefix_tactile_mask[:, None, :]
        if all_actions:
            actions = slice(action0_query_index, action0_query_index + action_count)
            masked[:, actions, readable_tactile_start:copy_action_index] = True
        if use_ca0:
            VLAFlowMatching._isolate_ca0(masked, action0_index, query_offset)
            masked[:, copy_query_index, readable_tactile_start:copy_action_index] = ca0_reads_tactile
        return masked

    @staticmethod
    def _apply_delay_token_mask(
        attention_mask: Tensor,
        *,
        prefix_len: int,
        action_count: int,
        action_start_offset: int = 1,
        query_offset: int = 0,
        delay_token_count: int = 1,
    ) -> Tensor:
        """Delay tokens read prefix+self; each action reads its own delay (or the legacy shared one)."""
        delay_index = prefix_len
        action_start = prefix_len + action_start_offset
        delay_query = delay_index - query_offset
        if (
            action_count < 1
            or delay_token_count not in (1, action_count)
            or action_start_offset < delay_token_count
            or attention_mask.shape[-1] < action_start + action_count
        ):
            raise ValueError("invalid delay-token suffix")
        if not 0 <= delay_query < delay_query + delay_token_count <= attention_mask.shape[1]:
            raise ValueError("attention mask query rows do not cover delay token")
        masked = attention_mask.clone()
        masked[:, :, delay_index : delay_index + delay_token_count] = False
        delay_queries = slice(delay_query, delay_query + delay_token_count)
        prefix = masked[:, delay_queries, :prefix_len].clone()
        masked[:, delay_queries, :] = False
        masked[:, delay_queries, :prefix_len] = prefix
        indices = torch.arange(delay_token_count, device=masked.device)
        masked[:, delay_query + indices, delay_index + indices] = True
        q0 = action_start - query_offset
        if q0 < 0 or q0 + action_count > masked.shape[1]:
            raise ValueError("attention mask query rows do not cover the actions")
        if delay_token_count == 1:
            masked[:, q0 : q0 + action_count, delay_index] = True
        else:
            masked[:, q0 + indices, delay_index + indices] = True
        return masked

    @staticmethod
    def _apply_head_guidance(
        velocity: Tensor,
        *,
        inference_mode: str,
        context_cfg_lambda: float,
        chunk_size: int,
        streaming_chunk_size: int | None = None,
    ) -> Tensor:
        """Update only chunk heads for the head-streaming inference modes.

        ``chunk_size`` is the full action horizon. ``streaming_chunk_size`` is
        the temporal block size, so heads are at positions 0, C, 2C, ... .
        """
        if inference_mode not in ("stream-head", "stream-head-context-cfg", "stream-head-mean"):
            return velocity
        block = int(streaming_chunk_size or chunk_size)
        if block <= 0:
            raise ValueError("streaming_chunk_size must be positive")
        head_indices = torch.arange(0, velocity.shape[1], block, device=velocity.device)
        guided = torch.zeros_like(velocity)
        head_velocity = velocity[:, head_indices]
        if inference_mode == "stream-head":
            guided[:, head_indices] = head_velocity
            return guided
        if inference_mode == "stream-head-mean":
            # Mean along the same relative token time across chunks:
            # v_0, v_C, v_2C, ... . This is deliberately not a mean over
            # different token positions within one chunk.
            mean_head = head_velocity.mean(dim=1, keepdim=True)
            guided[:, head_indices] = mean_head.expand_as(head_velocity)
            return guided

        # Context-CFG uses the later token fields belonging to each same
        # chunk. Only chunk heads are updated; non-head tokens remain fixed.
        for head in head_indices.tolist():
            end = min(head + block, velocity.shape[1])
            context = velocity[:, head + 1 : end]
            current = velocity[:, head : head + 1]
            if context.shape[1] == 0:
                guided[:, head : head + 1] = current
                continue
            guided[:, head : head + 1] = current + context_cfg_lambda * (
                context.sum(dim=1, keepdim=True) - context.shape[1] * current
            )
        return guided

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state: torch.Tensor = None,
        observation_delay_chunks=None,
        observation_delay_tokens=None,
        tactile_batch=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for SmolVLM transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []
        for _img_idx, (
            img,
            img_mask,
        ) in enumerate(zip(images, img_masks, strict=False)):
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            img_emb = self.vlm_with_expert.embed_image(img)
            img_emb = img_emb

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask)

            att_masks += [0] * (num_img_embs)
            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device

        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1] * (states_seq_len)
        if getattr(self.config, "use_vlm_tactile_token", False):
            if tactile_batch is None:
                raise ValueError("use_vlm_tactile_token requires tactile observations for prefix encoding")
            tactile = self._encode_tactile(tactile_batch, vlm=True)
            if tactile.ndim == 2:
                tactile = tactile[:, None, :]
            tactile = self.vlm_tactile_projector(tactile.to(self.vlm_tactile_projector.weight.dtype))
            embs.append(tactile.to(state_emb.dtype))
            pad_masks.append(torch.ones(bsize, tactile.shape[1], dtype=torch.bool, device=device))
            # Role 2 marks VLM tactile positions for the custom prefix mask.
            # Positive increments keep FM suffix queries able to read the full prefix.
            att_masks += [2] * tactile.shape[1]
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        mask_dtype = torch.long if getattr(self.config, "use_vlm_tactile_token", False) else torch.bool
        att_masks = torch.tensor(att_masks, dtype=mask_dtype, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks

    def _apply_vlm_tactile_prefix_mask(
        self, attention_mask: Tensor, prefix_pad_masks: Tensor, prefix_att_masks: Tensor
    ) -> Tensor:
        """Configure VLM tactile/context edges; keep suffix visibility unchanged."""
        if not getattr(self.config, "use_vlm_tactile_token", False):
            return attention_mask
        count = prefix_pad_masks.shape[1]
        prefix_mask = attention_mask[:, :count, :count].clone()
        tactile = prefix_att_masks == 2
        image_language = prefix_att_masks == 0
        tactile_rows = tactile[:, :, None]
        tactile_keys = tactile[:, None, :]
        internal = tactile_rows & tactile_keys
        if self.config.use_tactile_causal_attention:
            group_size = self._tactile_tokens_per_frame(vlm=True)
            times = (tactile.long().cumsum(-1) - 1) // group_size
            internal = internal & (times[:, None, :] <= times[:, :, None])
        reads = internal
        if not self.config.tactile_no_vlm_attention:
            context = image_language
            if getattr(self.config, "vlm_tactile_reads_state", False):
                context = context | (prefix_att_masks == 1)
            reads = reads | (tactile_rows & context[:, None, :])
        prefix_mask = torch.where(tactile_rows, reads, prefix_mask)
        if not getattr(self.config, "vlm_context_reads_tactile", True):
            prefix_mask = prefix_mask & ~(~tactile_rows & tactile_keys)
        else:
            prefix_mask = prefix_mask | (image_language[:, :, None] & tactile_keys)
            if getattr(self.config, "vlm_state_reads_tactile", False):
                prefix_mask = prefix_mask | ((prefix_att_masks == 1)[:, :, None] & tactile_keys)
        prefix_mask = prefix_mask & prefix_pad_masks[:, :, None] & prefix_pad_masks[:, None, :]
        result = attention_mask.clone()
        result[:, :count, :count] = prefix_mask
        return result

    def embed_suffix(
        self,
        noisy_actions,
        timestep,
        observation_delay_chunks=None,
        observation_delay_tokens=None,
        tactile_embedding=None,
        *,
        has_ca0: bool | None = None,
    ):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        if self.config.use_noise_embedding:
            # Encode the noise level independently of observation-delay conditioning.
            time_emb = create_sinusoidal_pos_embedding(
                timestep,
                self.vlm_with_expert.expert_hidden_size,
                self.config.min_period,
                self.config.max_period,
                device=device,
            ).to(dtype=dtype)
            if time_emb.ndim == 2:
                time_emb = time_emb[:, None, :].expand_as(action_emb)
            elif time_emb.shape[:2] != action_emb.shape[:2]:
                time_emb = time_emb[:, : action_emb.shape[1], :]
        else:
            # Keep the MLP/checkpoint shapes while removing explicit timestep information.
            time_emb = torch.zeros_like(action_emb)
        if getattr(self.config, "use_noise_adarms", False) and not self.config.use_noise_embedding:
            # Pi0.5 keeps time out of action tokens; it only conditions the norms.
            action_time_emb = action_emb
        else:
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)
            action_time_emb = self.action_time_mlp_in(action_time_emb)
            action_time_emb = F.silu(action_time_emb)  # swish == silu
            action_time_emb = self.action_time_mlp_out(action_time_emb)

        delay = self._delay_tensor(
            observation_delay_chunks,
            observation_delay_tokens,
            batch_size=bsize,
            device=device,
        )

        # Delay is a dynamic FM condition. Keep it out of the reusable VLM
        # prefix so a lagging prefix can be paired with the current cache-age
        # value on every action-expert invocation.
        if self.observation_delay_embedding is not None:
            if self.config.use_observation_delay_sincos:
                encoder = self.observation_delay_embedding
                delay_embedding = encoder(
                    self._delay_position_encoding(delay, noisy_actions.shape[1]).to(
                        next(encoder.parameters()).dtype
                    )
                )
            else:
                delay_embedding = self.observation_delay_embedding(delay)[:, None, :]
            action_time_emb = action_time_emb + delay_embedding.to(action_time_emb.dtype)

        # The tactile suffix is ``T0..T(H-1), [S], [CA0], A0, A1, ...``. CA0 is a
        # copy of A0 with the same noisy input and timestep condition. Its
        # attention row is configured alongside the other tactile receivers.
        tactile_count = self._tactile_token_count(tactile_embedding)
        if has_ca0 is None:
            has_ca0 = self._has_tactile_ca0(tactile_count, None)
        use_delay_token = self.observation_delay_token_embedding is not None
        action_tokens = action_time_emb
        action_att_masks = self._action_att_masks(bsize, device, torch.bool)
        if use_delay_token:
            count = self._delay_token_count(noisy_actions.shape[1])
            if getattr(self.config, "use_observation_delay_sincos", False):
                encoder = self.observation_delay_token_embedding
                delay_token = encoder(
                    self._delay_position_encoding(delay, count).to(next(encoder.parameters()).dtype)
                )
            else:
                delay_token = self.observation_delay_token_embedding(delay)[:, None, :]
            delay_token = delay_token.to(dtype=action_time_emb.dtype)
            embs.append(delay_token)
            pad_masks.append(torch.ones(bsize, count, dtype=torch.bool, device=device))
            att_masks += [1] + [0] * (count - 1)
        if tactile_count:
            tactile_token = (
                tactile_embedding[:, None, :] if tactile_embedding.ndim == 2 else tactile_embedding
            ).to(dtype=action_time_emb.dtype)
            if self._use_tactile_summary():
                assert self.tactile_summary_token is not None
                summary_ids = torch.zeros((bsize, 1), device=device, dtype=torch.long)
                summary = self.tactile_summary_token(summary_ids).to(dtype=action_time_emb.dtype)
                tactile_token = torch.cat([tactile_token, summary], dim=1)
            tactile_count = tactile_token.shape[1]
            embs.append(tactile_token)
            pad_masks.append(torch.ones(bsize, tactile_count, dtype=torch.bool, device=device))
            att_masks += [1] + [0] * (tactile_count - 1)
        if has_ca0:
            action_tokens = torch.cat([action_time_emb[:, :1], action_time_emb], dim=1)
            att_masks.append(1)
        embs.append(action_tokens)
        pad_masks.append(torch.ones(bsize, action_tokens.shape[1], dtype=torch.bool, device=device))
        att_masks += action_att_masks[0].tolist()
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=device)[None, :].expand(bsize, -1)
        return embs, pad_masks, att_masks

    def _sample_training_time(
        self, batch_size: int, horizon: int, device, streaming_regime: Tensor | None = None
    ) -> Tensor:
        if not self.config.streaming:
            return self.sample_time(batch_size, device)
        total = self.config.streaming_constant_weight + self.config.streaming_chunk_wise_weight
        draw = torch.rand(batch_size, device=device) * total
        constant = self.sample_time(batch_size, device)[:, None].expand(batch_size, horizon)
        num_chunks = horizon // self.config.streaming_chunk_size
        # Match Pi05's diffusion-forcing schedule: chunk j samples inside its
        # own equal-width interval, then shares that timestep across the chunk.
        chunk_samples = self.sample_time(batch_size * num_chunks, device).reshape(batch_size, num_chunks)
        starts = torch.arange(num_chunks, device=device, dtype=chunk_samples.dtype)[None, :] / num_chunks
        chunk_times = starts + chunk_samples / num_chunks
        chunk_times = chunk_times.repeat_interleave(self.config.streaming_chunk_size, dim=1)
        constant_mask = (
            streaming_regime == 0
            if streaming_regime is not None
            else draw < self.config.streaming_constant_weight
        )
        return torch.where(
            constant_mask[:, None],
            constant,
            chunk_times,
        )

    def _noise_condition(
        self,
        timestep: Tensor,
        action_count: int,
        *,
        tactile_token: bool | int = False,
        has_ca0: bool | None = None,
    ) -> Tensor | None:
        """Keep token-wise flow times aligned with the complete FM suffix."""
        if not getattr(self.config, "use_noise_adarms", False):
            return None

        def encode(time: Tensor) -> Tensor:
            encoded = create_sinusoidal_pos_embedding(
                time,
                self.vlm_with_expert.expert_hidden_size,
                self.config.min_period,
                self.config.max_period,
                device=time.device,
            ).to(self.time_mlp_in.weight.dtype)
            return F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(encoded))))

        if timestep.ndim == 2:
            if timestep.shape[1] < action_count:
                raise ValueError("Token-wise timestep must cover every action token")
            timestep = timestep[:, :action_count]
        encoded = encode(timestep)
        if encoded.ndim == 2:
            encoded = encoded[:, None, :].expand(-1, action_count, -1)
        conditions = []
        # Dynamic condition tokens (including S) are clean. CA0 shares A0's flow time.
        static_count = self._delay_token_count(action_count) + int(tactile_token)
        if static_count:
            clean = encode(torch.zeros(timestep.shape[0], device=timestep.device, dtype=timestep.dtype))
            conditions.append(clean[:, None, :].expand(-1, static_count, -1))
        if has_ca0 is None:
            has_ca0 = self._has_tactile_ca0(int(tactile_token), None)
        if has_ca0:
            conditions.append(encoded[:, :1])
        return torch.cat([*conditions, encoded], dim=1)

    def _observation_delay_modulation_mask(
        self,
        batch_size: int,
        device: torch.device,
        observation_delay_chunks: Tensor | None = None,
        observation_delay_tokens: Tensor | None = None,
    ) -> Tensor | None:
        """Enable Zero modulation per sample using the first action's observation age."""
        if not getattr(self.config, "observation_delay_zero_bypass", False):
            return None
        return (
            self._delay_tensor(
                observation_delay_chunks, observation_delay_tokens, batch_size=batch_size, device=device
            )
            > 0
        )

    def _observation_delay_condition(
        self,
        batch_size: int,
        device: torch.device,
        observation_delay_chunks: Tensor | None = None,
        observation_delay_tokens: Tensor | None = None,
        *,
        action_count: int | None = None,
        tactile_token: bool | int = False,
        has_ca0: bool | None = None,
    ) -> Tensor | None:
        """Encode the current delay for adaptive norms, independently of prefix KV."""
        if self.observation_delay_adarms is None:
            return None
        delay = self._delay_tensor(
            observation_delay_chunks,
            observation_delay_tokens,
            batch_size=batch_size,
            device=device,
        )
        dtype = self.observation_delay_adarms[0].weight.dtype
        if getattr(self.config, "use_observation_delay_sincos", False):
            count = action_count if action_count is not None else self.config.chunk_size
            encoded = self.observation_delay_adarms(self._delay_position_encoding(delay, count).to(dtype))
            # Match the suffix layout: D0..D(L-1), optional T/CA0, then A0..A(L-1).
            conditions = []
            if self.observation_delay_token_embedding is not None:
                conditions.append(encoded)
            if has_ca0 is None:
                has_ca0 = self._has_tactile_ca0(int(tactile_token), None)
            extra_tokens = int(tactile_token) + int(has_ca0)
            if extra_tokens:
                conditions.append(encoded[:, :1].expand(-1, extra_tokens, -1))
            return torch.cat([*conditions, encoded], dim=1)
        return self.observation_delay_adarms((delay.to(dtype=dtype) / max(self._delay_max, 1)).unsqueeze(-1))

    def forward(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        actions,
        noise=None,
        time=None,
        *,
        observation_delay_chunks=None,
        observation_delay_tokens=None,
        tactile_batch=None,
        streaming_regime: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """Compute action losses and, when enabled, masked tactile prediction errors."""
        self._last_tactile_training_errors = None
        if self.config.use_tactile_reconstruction:
            if tactile_batch is None:
                raise ValueError("Tactile reconstruction training requires a tactile observation")
            assert self.tactile_reconstruction is not None
            # Probe the frozen tactile encoder directly, before any FM processing.
            # Absolute coordinates are normalized; delta mode retains raw coordinates.
            with torch.no_grad():
                tactile_embedding = self._encode_tactile(tactile_batch)
                if tactile_embedding.ndim == 3:
                    tactile_embedding = tactile_embedding[:, -self._tactile_tokens_per_frame() :]
                    if not self.config.use_tactile_finger_tokens:
                        tactile_embedding = tactile_embedding.mean(1)
                left, right = self._tactile_frame_values(tactile_batch)
                target = self._tactile_encoder_inputs(left[:, -1:], right[:, -1:])[:, 0]
            prediction = self.tactile_reconstruction(
                tactile_embedding.detach().to(self.tactile_reconstruction[0].weight.dtype)
            )
            errors = F.mse_loss(prediction.float(), target.detach().float(), reduction="none")
            return errors.reshape(errors.shape[0], 1, -1)
        tactile_targets = valid_tactile_targets = None
        if self.tactile_summary_decoder is not None:
            if tactile_batch is None:
                raise ValueError("FM tactile summary loss requires tactile observations")
            tactile_batch, tactile_targets, valid_tactile_targets = self._split_tactile_prediction_batch(
                tactile_batch
            )
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self._sample_training_time(
                actions.shape[0], actions.shape[1], actions.device, streaming_regime=streaming_regime
            )

        if time.ndim == 1:
            expanded_time = time[:, None, None]
            model_time = time
        else:
            expanded_time = time[:, :, None]
            model_time = time
        x_t = expanded_time * noise + (1 - expanded_time) * actions
        u_t = noise - actions
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
            observation_delay_chunks=observation_delay_chunks,
            observation_delay_tokens=observation_delay_tokens,
            tactile_batch=tactile_batch,
        )
        tactile_embedding = self._encode_tactile(tactile_batch) if tactile_batch is not None else None
        if self.config.use_tactile_cfg_gate and tactile_embedding is None:
            raise ValueError("Tactile CFG gate training requires a tactile observation")
        tactile_condition = self._encode_tactile_adarms(tactile_batch, tactile_embedding)
        suffix_tactile = self._fm_tactile_suffix_embedding(tactile_embedding)
        tactile_count = self._tactile_token_count(suffix_tactile)
        has_ca0 = self._has_tactile_ca0(tactile_count, tactile_condition)
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            x_t,
            model_time,
            observation_delay_chunks=observation_delay_chunks,
            observation_delay_tokens=observation_delay_tokens,
            tactile_embedding=suffix_tactile,
            has_ca0=has_ca0,
        )

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        att_2d_masks = self._apply_vlm_tactile_prefix_mask(att_2d_masks, prefix_pad_masks, prefix_att_masks)
        delay_token_count = self._delay_token_count(actions.shape[1])
        has_summary = bool(tactile_count and self._use_tactile_summary())
        tactile_block_count = tactile_count + int(has_summary)
        if self.observation_delay_token_embedding is not None:
            att_2d_masks = self._apply_delay_token_mask(
                att_2d_masks,
                prefix_len=prefix_pad_masks.shape[1],
                action_count=self.config.chunk_size,
                action_start_offset=delay_token_count + tactile_block_count + int(has_ca0),
                delay_token_count=delay_token_count,
            )
        if tactile_count:
            att_2d_masks = self._apply_tactile_token_mask(
                att_2d_masks,
                prefix_len=prefix_pad_masks.shape[1],
                action_count=self.config.chunk_size,
                delay_token=delay_token_count,
                tactile_token_count=tactile_count,
                tactile_frame_size=self._fm_tactile_suffix_frame_size(),
                causal=getattr(self.config, "use_tactile_causal_attention", False),
                read_prefix=not getattr(self.config, "tactile_no_vlm_attention", False),
                read_vlm_tactile=getattr(self.config, "fm_tactile_reads_vlm_tactile", True),
                use_ca0=has_ca0,
                ca0_reads_tactile=self._use_tactile_ca0(),
                tactile_action_count=getattr(self.config, "streaming_chunk_size", self.config.chunk_size),
                prefix_tactile_mask=prefix_att_masks == 2,
                has_summary=has_summary,
                summary_only=getattr(self.config, "fm_tactile_summary_only", True),
                all_actions=self._fm_tactile_suffix_all_actions(),
            )
        elif has_ca0:
            self._isolate_ca0(att_2d_masks, pad_masks.shape[1] - actions.shape[1])
        attention_bias = None
        if self.training and self.config.streaming and self.config.streaming_attention_mode == "random_gate":
            attention_log_gates = self._random_attention_log_gates(
                actions.shape[0], actions.device, torch.float32
            )
            action_start = prefix_pad_masks.shape[1] + suffix_pad_masks.shape[1] - self.config.chunk_size
            attention_bias = self._make_action_attention_bias(
                attention_log_gates,
                query_length=att_2d_masks.shape[1],
                key_length=att_2d_masks.shape[2],
                action_query_start=action_start,
                action_key_start=action_start,
                action_count=self.config.chunk_size,
                include_ca0=has_ca0,
            )
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        position_tactile_mask = torch.zeros_like(pad_masks)
        tactile_start = prefix_pad_masks.shape[1] + delay_token_count
        if self.config.use_vlm_tactile_token:
            position_tactile_mask[:, : prefix_pad_masks.shape[1]] = prefix_att_masks == 2
            position_ids = self._tactile_position_ids(
                position_ids, position_tactile_mask, tokens_per_frame=self._tactile_tokens_per_frame(vlm=True)
            )
            position_tactile_mask.zero_()
        if tactile_count:
            position_tactile_mask[:, tactile_start : tactile_start + tactile_count] = True
        position_ids = self._fm_tactile_position_ids(
            position_ids, position_tactile_mask, tactile_start, tactile_count, has_ca0
        )
        tactile_kv_cache, tactile_kv_receivers = self._prepare_tactile_kv(
            tactile_embedding,
            position_ids[:, prefix_pad_masks.shape[1] :],
            actions.shape[1],
            suffix_tactile_count=tactile_count,
        )
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            auxiliary_token_count=delay_token_count + tactile_block_count,
            tactile_token_index=delay_token_count if tactile_count else None,
            tactile_token_count=tactile_block_count,
            tactile_kv_cache=tactile_kv_cache,
            tactile_kv_receivers=tactile_kv_receivers,
            tactile_condition=self._tactile_adarms_condition(
                tactile_condition, suffix_pad_masks.shape[1], actions.shape[1]
            ),
            tactile_modulation_mask=self._tactile_adarms_mask(
                tactile_condition, suffix_pad_masks, actions.shape[1]
            ),
            use_cache=False,
            attention_bias=attention_bias,
            noise_condition=self._noise_condition(
                model_time,
                actions.shape[1],
                tactile_token=tactile_block_count,
                has_ca0=has_ca0,
            ),
            delay_modulation_mask=self._observation_delay_modulation_mask(
                actions.shape[0], actions.device, observation_delay_chunks, observation_delay_tokens
            ),
            expert_condition=self._observation_delay_condition(
                actions.shape[0],
                actions.device,
                observation_delay_chunks,
                observation_delay_tokens,
                action_count=actions.shape[1],
                tactile_token=tactile_block_count,
                has_ca0=has_ca0,
            ),
        )
        if self.config.use_tactile_cfg_gate:
            strength = self._tactile_cfg_strength(suffix_out, actions.shape[1])
            self._last_tactile_cfg_lambda = strength.detach()
            raw = self.action_out_proj(suffix_out[:, -actions.shape[1]].float()).detach()
            tactile = self.action_out_proj(suffix_out[:, -(actions.shape[1] + 1)].float()).detach()
            fused = raw + strength * (tactile - raw)
            self._record_tactile_training_errors(raw, tactile, u_t[:, 0], fused)
            return F.mse_loss(fused, u_t[:, 0], reduction="none")[:, None, :]
        copy_out = suffix_out[:, -(self.config.chunk_size + 1)] if has_ca0 else None
        summary_hidden = suffix_out[:, delay_token_count + tactile_count] if has_summary else None
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        # Original openpi code, upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")
        if copy_out is not None:
            copy_v_t = self.action_out_proj(copy_out.to(dtype=torch.float32))
            self._record_tactile_training_errors(v_t[:, 0], copy_v_t, u_t[:, 0])
            copy_loss = F.mse_loss(copy_v_t, u_t[:, 0], reduction="none")
            losses[:, 0] = 0.5 * (losses[:, 0] + copy_loss)
        if self.tactile_summary_decoder is not None:
            assert summary_hidden is not None
            assert tactile_targets is not None and valid_tactile_targets is not None
            decoder_dtype = next(self.tactile_summary_decoder.parameters()).dtype
            prediction = self.tactile_summary_decoder(summary_hidden.to(decoder_dtype))
            prediction = prediction.reshape_as(tactile_targets).float()
            error = F.mse_loss(prediction, tactile_targets, reduction="none").mean(dim=-1)
            return losses, error.masked_fill(~valid_tactile_targets, 0), valid_tactile_targets
        return losses

    def encode_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        *,
        observation_delay_chunks=None,
        observation_delay_tokens=None,
        tactile_batch=None,
    ) -> dict[str, Any]:
        """Run the VLM/prefix stage and return a reusable KV cache."""
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
            observation_delay_chunks=observation_delay_chunks,
            observation_delay_tokens=observation_delay_tokens,
            tactile_batch=tactile_batch,
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_att_2d_masks = self._apply_vlm_tactile_prefix_mask(
            prefix_att_2d_masks, prefix_pad_masks, prefix_att_masks
        )
        prefix_position_ids = self._tactile_position_ids(
            torch.cumsum(prefix_pad_masks, dim=1) - 1,
            prefix_att_masks == 2,
            tokens_per_frame=self._tactile_tokens_per_frame(vlm=True),
        )
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
        )
        return {
            "prefix_pad_masks": prefix_pad_masks,
            "past_key_values": past_key_values,
            "observation_delay_chunks": observation_delay_chunks,
            "observation_delay_tokens": observation_delay_tokens,
        }

    def sample_actions_from_prefix(
        self,
        prefix_cache: dict[str, Any],
        noise=None,
        tactile_batch=None,
        *,
        cache_delay: int = 1,
        ema: float = 0.0,
        streaming_window_size: int | None = None,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Run only the FM/action denoising stage against a prefix cache."""
        prefix_pad_masks = prefix_cache["prefix_pad_masks"]
        past_key_values = prefix_cache["past_key_values"]
        bsize = prefix_pad_masks.shape[0]
        device = prefix_pad_masks.device
        inference_mode = kwargs.get("inference_mode", "stream")
        if streaming_window_size is not None and inference_mode in ("diffusion", "stream"):
            raise ValueError("streaming_window_size requires a stream-head inference mode")
        if noise is None:
            noise = self.sample_noise((bsize, self.config.chunk_size, self.config.action_dim), device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        observation_delay_chunks = kwargs.get(
            "observation_delay_chunks", prefix_cache.get("observation_delay_chunks")
        )
        observation_delay_tokens = kwargs.get(
            "observation_delay_tokens", prefix_cache.get("observation_delay_tokens")
        )
        context_cfg_lambda = float(kwargs.get("context_cfg_lambda", 0.1))
        tactile_cfg_lambda = float(kwargs.get("tactile_cfg_lambda", 1.5))
        if inference_mode not in (
            "diffusion",
            "stream",
            "stream-head",
            "stream-head-cache",
            "stream-head-context-cfg",
            "stream-head-mean",
            "stream-head-mean-ht",
            "stream-head-tactile",
            "stream-head-tactile-cfg",
            "stream-head-mean-tactile-cfg",
        ):
            raise ValueError(f"Unsupported SmolVLA streaming inference mode: {inference_mode}")
        if context_cfg_lambda < 0 or not math.isfinite(context_cfg_lambda):
            raise ValueError("context_cfg_lambda must be finite and non-negative")
        if tactile_cfg_lambda < 0 or not math.isfinite(tactile_cfg_lambda):
            raise ValueError("tactile_cfg_lambda must be finite and non-negative")
        if not 0.0 <= ema < 1.0:
            raise ValueError("ema must be in [0, 1)")
        if inference_mode == "stream":
            return self.stream_step_from_prefix(
                prefix_cache,
                tactile_batch=tactile_batch,
                noise=noise,
                ema=ema,
                observation_delay_chunks=observation_delay_chunks,
                observation_delay_tokens=observation_delay_tokens,
            )
        if inference_mode in (
            "stream-head",
            "stream-head-cache",
            "stream-head-context-cfg",
            "stream-head-mean",
            "stream-head-mean-ht",
            "stream-head-tactile",
            "stream-head-tactile-cfg",
            "stream-head-mean-tactile-cfg",
        ):
            return self.stream_head_step_from_prefix(
                prefix_cache,
                tactile_batch=tactile_batch,
                noise=noise,
                inference_mode=inference_mode,
                context_cfg_lambda=context_cfg_lambda,
                tactile_cfg_lambda=tactile_cfg_lambda,
                cache_delay=cache_delay,
                ema=ema,
                streaming_window_size=streaming_window_size,
                observation_delay_chunks=observation_delay_chunks,
                observation_delay_tokens=observation_delay_tokens,
            )
        # Recompute tactile conditions on the FM side for every fresh
        # observation. They are intentionally absent from ``prefix_cache``.
        tactile_embedding = self._encode_tactile(tactile_batch) if tactile_batch is not None else None
        tactile_kv_cache: TactileKVCache = {}
        tactile_condition = self._encode_tactile_adarms(tactile_batch, tactile_embedding)
        return euler_integrate(
            lambda input_x_t, current_timestep: self.denoise_step(
                x_t=input_x_t,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=current_timestep,
                observation_delay_chunks=observation_delay_chunks,
                observation_delay_tokens=observation_delay_tokens,
                tactile_embedding=tactile_embedding,
                tactile_kv_cache=tactile_kv_cache,
                tactile_condition=tactile_condition,
                inference_mode=inference_mode,
                context_cfg_lambda=context_cfg_lambda,
            ),
            noise,
            self.config.num_steps,
            velocity_ema=ema,
            rtc_processor=self.rtc_processor,
            rtc_enabled=self._rtc_enabled(),
            inference_delay=kwargs.get("inference_delay"),
            prev_chunk_left_over=kwargs.get("prev_chunk_left_over"),
            execution_horizon=kwargs.get("execution_horizon"),
        )

    def reset_stream_head_state(self) -> None:
        """Clear token-aligned sliding-window state for a new runtime session."""
        self._stream_head_state = None
        self._stream_state = None
        lambda_logger = getattr(self, "_tactile_cfg_lambda_logger", None)
        if lambda_logger is not None:
            lambda_logger.reset_session()

    @staticmethod
    def _smooth_stream_velocity(velocity: Tensor, previous: Tensor | None, shift: int, ema: float) -> Tensor:
        """Match the previous EMA to surviving tokens, seeding new tokens with their own fields."""
        if previous is None:
            return velocity
        overlap = velocity[:, :-shift].lerp(previous[:, shift:].to(velocity.dtype), ema)
        return torch.cat([overlap, velocity[:, -shift:]], dim=1)

    def stream_step_from_prefix(
        self,
        prefix_cache: dict[str, Any],
        *,
        tactile_batch=None,
        noise: Tensor | None = None,
        ema: float = 0.0,
        observation_delay_chunks=None,
        observation_delay_tokens=None,
    ) -> Tensor:
        """Advance the diffusion-forcing window by one execution chunk.

        The first call performs a normal full-horizon FM sample, then assigns
        the deterministic chunk-wise timestep schedule to the future window.
        Each later call cleans and returns one whole streaming chunk, shifts the
        window by that chunk, injects a fresh noisy chunk, and transports the
        remaining chunks. The internal window has ``horizon + block`` tokens:
        the leading block is ready for execution, while the FM model receives
        the following full horizon without that already-clean block.
        """
        prefix_pad_masks = prefix_cache["prefix_pad_masks"]
        bsize = prefix_pad_masks.shape[0]
        device = prefix_pad_masks.device
        horizon = self.config.chunk_size
        block = self.config.streaming_chunk_size if self.config.streaming else horizon
        if horizon % block:
            raise ValueError("chunk_size must be divisible by streaming_chunk_size")
        state = self._stream_state
        valid_state = (
            state is not None
            and state["action_window"].shape[:2] == (bsize, horizon + block)
            and state["action_window"].device == device
        )
        tactile_embedding = self._encode_tactile(tactile_batch) if tactile_batch is not None else None
        tactile_kv_cache: TactileKVCache = {}
        tactile_condition = self._encode_tactile_adarms(tactile_batch, tactile_embedding)
        next_state = {}
        if not valid_state:
            if noise is None:
                noise = self.sample_noise((bsize, horizon, self.config.action_dim), device)
            else:
                noise = noise.to(device=device, dtype=torch.float32).clone()
            clean_actions = euler_integrate(
                lambda input_x_t, current_timestep: self.denoise_step(
                    x_t=input_x_t,
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=prefix_cache["past_key_values"],
                    timestep=current_timestep,
                    observation_delay_chunks=observation_delay_chunks,
                    observation_delay_tokens=observation_delay_tokens,
                    tactile_embedding=tactile_embedding,
                    tactile_kv_cache=tactile_kv_cache,
                    tactile_condition=tactile_condition,
                    inference_mode="stream",
                ),
                noise,
                self.config.num_steps,
                **({"velocity_ema": ema} if ema else {}),
            )
            timestep_window = self._streaming_timestep_schedule(device=device, dtype=torch.float32)
            # Keep the first execution chunk clean. The model-facing future
            # window uses the complete H-token schedule; the trailing block is
            # fresh noise that will enter after the next shift.
            if horizon < block:
                raise ValueError("Streaming action horizon must be at least 2")
            future = (
                timestep_window[:-block][None, :, None] * noise[:, :-block]
                + (1.0 - timestep_window[:-block][None, :, None]) * clean_actions[:, block:]
            )
            action_window = torch.cat([clean_actions[:, :block], future, noise[:, -block:]], dim=1)
        else:
            action_window = state["action_window"]
            # Match Master_Research: remove the already-ready chunk before the
            # FM call, so the model always sees exactly H future tokens.
            model_actions = action_window[:, block:]
            timestep_window = self._streaming_timestep_schedule(device=device, dtype=action_window.dtype)
            velocity = self.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=prefix_cache["past_key_values"],
                x_t=model_actions,
                timestep=timestep_window[None, :].expand(bsize, -1),
                observation_delay_chunks=observation_delay_chunks,
                observation_delay_tokens=observation_delay_tokens,
                tactile_embedding=tactile_embedding,
                tactile_kv_cache=tactile_kv_cache,
                tactile_condition=tactile_condition,
                inference_mode="stream",
                apply_head_guidance=False,
            )
            if ema:
                velocity = self._smooth_stream_velocity(velocity, state.get("ema_velocity"), block, ema)
                next_state["ema_velocity"] = velocity.detach()
            # Clean the complete outgoing chunk, then transport each future
            # chunk by the timestep difference caused by the block shift.
            outgoing = model_actions[:, :block] - timestep_window[:block][None, :, None] * velocity[:, :block]
            future = (
                model_actions[:, block:]
                + (timestep_window[:-block][None, :, None] - timestep_window[block:][None, :, None])
                * velocity[:, block:]
            )
            fresh_noise = self.sample_noise((bsize, block, self.config.action_dim), device)
            action_window = torch.cat([outgoing, future, fresh_noise], dim=1)
        next_state["action_window"] = action_window.detach()
        self._stream_state = next_state
        # Return the prediction horizon without the extra internal block. The
        # Runtime consumes only the first execution chunk and queues its
        # remaining actions; future positions stay internal diffusion state.
        return action_window[:, :horizon]

    def _streaming_timestep_schedule(self, *, device, dtype) -> Tensor:
        """Return the deterministic equal-width token-wise stream schedule."""
        horizon = self.config.chunk_size
        block = self.config.streaming_chunk_size if self.config.streaming else horizon
        num_chunks, remainder = divmod(horizon, block)
        if remainder:
            raise ValueError("chunk_size must be divisible by streaming_chunk_size for head streaming")
        chunk_time = (torch.arange(num_chunks, device=device, dtype=dtype) + 1.0) / num_chunks
        return torch.repeat_interleave(chunk_time, block)

    def stream_head_step_from_prefix(
        self,
        prefix_cache: dict[str, Any],
        *,
        tactile_batch=None,
        noise: Tensor | None = None,
        inference_mode: str = "stream-head",
        context_cfg_lambda: float = 0.1,
        tactile_cfg_lambda: float = 1.5,
        cache_delay: int = 1,
        ema: float = 0.0,
        streaming_window_size: int | None = None,
        observation_delay_chunks=None,
        observation_delay_tokens=None,
    ) -> Tensor:
        """Advance the first group of each chunk while carrying field history with tokens.

        The action window is indexed by position (``v0``, ``v1``, ...), while
        ``history`` is attached to the action token currently occupying that
        position. Each call shifts by the number of actions returned for execution,
        so a token's saved fields move with it. The cache mode selects a
        field from exactly ``cache_delay`` steps ago, falling back to the
        current field until that token has enough history. The head-tail mean
        uses the current field and the field recorded at the tail of the current
        chunk. Mean and context CFG use all available preceding positions in
        that chunk.

        Tactile modes change only position zero using the current CA0 field.
        History always stores raw A fields, before either mean or CFG guidance.
        """
        if inference_mode not in (
            "stream-head",
            "stream-head-cache",
            "stream-head-context-cfg",
            "stream-head-mean",
            "stream-head-mean-ht",
            "stream-head-tactile",
            "stream-head-tactile-cfg",
            "stream-head-mean-tactile-cfg",
        ):
            raise ValueError(f"Unsupported stream-head mode: {inference_mode}")
        if context_cfg_lambda < 0 or not math.isfinite(context_cfg_lambda):
            raise ValueError("context_cfg_lambda must be finite and non-negative")
        if tactile_cfg_lambda < 0 or not math.isfinite(tactile_cfg_lambda):
            raise ValueError("tactile_cfg_lambda must be finite and non-negative")
        tactile_mode = inference_mode in (
            "stream-head-tactile",
            "stream-head-tactile-cfg",
            "stream-head-mean-tactile-cfg",
        )
        adarms_ca0 = getattr(self.config, "tactile_adarms_uses_ca0", False)
        kv_ca0 = getattr(self.config, "fm_tactile_kv_uses_ca0", False)
        if tactile_mode and not (self.config.use_fm_tactile_token or kv_ca0 or adarms_ca0):
            raise ValueError(
                f"{inference_mode} requires use_fm_tactile_token=True, tactile K/V CA0, or tactile AdaLN-Zero CA0"
            )
        if tactile_mode and not (self._use_tactile_ca0() or kv_ca0 or adarms_ca0):
            raise ValueError(
                f"{inference_mode} requires use_tactile_ca0=True; use stream or stream-head without CA0"
            )
        if tactile_mode and tactile_batch is None:
            raise ValueError(f"{inference_mode} requires a tactile observation")
        learned_cfg = getattr(self.config, "use_tactile_cfg_gate", False) and inference_mode in (
            "stream-head-tactile-cfg",
            "stream-head-mean-tactile-cfg",
        )

        prefix_pad_masks = prefix_cache["prefix_pad_masks"]
        bsize = prefix_pad_masks.shape[0]
        device = prefix_pad_masks.device
        horizon = self.config.chunk_size
        block = self.config.streaming_chunk_size if self.config.streaming else horizon
        shift = 1 if streaming_window_size is None else streaming_window_size
        if streaming_window_size is not None:
            if not self.config.streaming:
                raise ValueError("streaming_window_size requires streaming inference")
            validate_streaming_window_size(shift, block)
            if inference_mode == "stream-head" and shift == block:
                return self.stream_step_from_prefix(
                    prefix_cache,
                    tactile_batch=tactile_batch,
                    noise=noise,
                    ema=ema,
                    observation_delay_chunks=observation_delay_chunks,
                    observation_delay_tokens=observation_delay_tokens,
                )
        if inference_mode == "stream-head-cache":
            if type(cache_delay) is not int or not 0 <= cache_delay < horizon:
                raise ValueError(f"cache_delay must be an integer in [0, {horizon})")
        else:
            cache_delay = 0
        history_length = max(block - 1, cache_delay)
        state = self._stream_head_state
        valid_state = (
            state is not None
            and state["action_window"].shape[:2] == (bsize, horizon)
            and state["action_window"].device == device
        )
        tactile_kv_cache: TactileKVCache = {}
        if not valid_state:
            if noise is None:
                noise = self.sample_noise((bsize, horizon, self.config.action_dim), device)
            else:
                noise = noise.to(device=device, dtype=torch.float32).clone()
            tactile_embedding = self._encode_tactile(tactile_batch) if tactile_batch is not None else None
            tactile_condition = self._encode_tactile_adarms(tactile_batch, tactile_embedding)
            clean_actions = euler_integrate(
                lambda input_x_t, current_timestep: self.denoise_step(
                    x_t=input_x_t,
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=prefix_cache["past_key_values"],
                    timestep=current_timestep,
                    observation_delay_chunks=observation_delay_chunks,
                    observation_delay_tokens=observation_delay_tokens,
                    tactile_embedding=tactile_embedding,
                    tactile_kv_cache=tactile_kv_cache,
                    tactile_condition=tactile_condition,
                    inference_mode="stream",
                    context_cfg_lambda=context_cfg_lambda,
                    apply_head_guidance=False,
                ),
                noise,
                self.config.num_steps,
                **({"velocity_ema": ema} if ema else {}),
            )
            schedule = self._streaming_timestep_schedule(device=device, dtype=torch.float32)
            timestep_window = schedule[None, :].expand(bsize, -1).clone()
            action_window = (
                timestep_window[..., None] * noise + (1.0 - timestep_window[..., None]) * clean_actions
            )
            history = torch.zeros(
                (bsize, horizon, history_length, action_window.shape[-1]),
                dtype=action_window.dtype,
                device=device,
            )
            history_valid = torch.zeros((bsize, horizon, history_length), dtype=torch.bool, device=device)
        else:
            action_window = state["action_window"][:, shift:]
            timestep_window = state["timestep_window"][:, shift:]
            history = state["history"][:, :, :0]
            history_valid = state["history_valid"][:, :, :0]
            fresh_noise = self.sample_noise((bsize, shift, self.config.action_dim), device)
            action_window = torch.cat([action_window, fresh_noise], dim=1)
            timestep_window = torch.cat(
                [timestep_window, torch.ones((bsize, shift), dtype=timestep_window.dtype, device=device)],
                dim=1,
            )
            if history_length:
                # Each prior FM field ages by `shift` control steps. Stub out
                # the skipped steps and the newly injected tokens as invalid.
                gap = shift - 1
                history_pad = history_length - state["history"].shape[2] - gap
                history = F.pad(state["history"][:, shift:], (0, 0, history_pad, gap, 0, shift))
                history_valid = F.pad(state["history_valid"][:, shift:], (history_pad, gap, 0, shift))

        if valid_state:
            tactile_embedding = self._encode_tactile(tactile_batch) if tactile_batch is not None else None
            tactile_condition = self._encode_tactile_adarms(tactile_batch, tactile_embedding)
        denoise_result = self.denoise_step(
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=prefix_cache["past_key_values"],
            x_t=action_window,
            timestep=timestep_window,
            observation_delay_chunks=observation_delay_chunks,
            observation_delay_tokens=observation_delay_tokens,
            tactile_embedding=tactile_embedding,
            tactile_kv_cache=tactile_kv_cache,
            tactile_condition=tactile_condition,
            inference_mode="stream",
            context_cfg_lambda=context_cfg_lambda,
            apply_head_guidance=False,
            return_tactile_copy=tactile_mode,
            **({"return_tactile_lambda": True} if learned_cfg else {}),
        )
        cfg_strength: float | Tensor = tactile_cfg_lambda
        if learned_cfg:
            raw_velocity, tactile_velocity, learned_strength = denoise_result
            cfg_strength = learned_strength[:, None, :]
        elif tactile_mode:
            raw_velocity, tactile_velocity = denoise_result
        else:
            raw_velocity = denoise_result
            tactile_velocity = None

        heads = torch.arange(0, horizon, block, device=device)
        head_indices = (heads[:, None] + torch.arange(shift, device=device)).flatten()
        current_heads = raw_velocity[:, head_indices]
        tactile_head = tactile_velocity[:, None, :] if tactile_velocity is not None else None
        guided_heads = current_heads.clone()
        mean_mode = inference_mode in ("stream-head-mean", "stream-head-mean-tactile-cfg")
        head_tail_mean = inference_mode == "stream-head-mean-ht"
        tail_delay = block - 1 - head_indices.remainder(block)
        if cache_delay or (head_tail_mean and history_length):
            delay = tail_delay if head_tail_mean else torch.full_like(head_indices, cache_delay)
            history_index = -delay.clamp(min=1)
            cached_heads = history[:, head_indices, history_index]
            cached_valid = history_valid[:, head_indices, history_index] & (delay > 0)
            if head_tail_mean:
                cached_heads = 0.5 * (current_heads + cached_heads)
            guided_heads = torch.where(cached_valid.unsqueeze(-1), cached_heads, current_heads)
        elif history_length and (mean_mode or inference_mode == "stream-head-context-cfg"):
            head_history = history[:, head_indices]
            ages = torch.arange(history_length, 0, -1, device=device)
            head_valid = history_valid[:, head_indices] & (ages <= tail_delay[:, None])
            history_sum = (head_history * head_valid.unsqueeze(-1).to(head_history.dtype)).sum(dim=2)
            history_count = head_valid.sum(dim=2, keepdim=True).to(current_heads.dtype)
            if mean_mode:
                guided_heads = (history_sum + current_heads) / (history_count + 1.0)
            else:
                guided_heads = current_heads + context_cfg_lambda * (
                    history_sum - history_count * current_heads
                )

        if tactile_mode:
            assert tactile_head is not None
            if inference_mode == "stream-head-tactile":
                guided_heads[:, :1] = tactile_head
            else:
                guided_heads[:, :1] += cfg_strength * (tactile_head - current_heads[:, :1])

        next_state = {}
        if ema:
            velocity = raw_velocity.clone()
            velocity[:, head_indices] = guided_heads
            previous = state.get("ema_velocity") if valid_state else None
            velocity = self._smooth_stream_velocity(velocity, previous, shift, ema)
            guided_heads = velocity[:, head_indices]
            next_state["ema_velocity"] = velocity.detach()

        num_chunks = max(1, math.ceil(horizon / block))
        head_timesteps = timestep_window[:, head_indices]
        head_dt = -torch.minimum(
            head_timesteps,
            torch.full_like(head_timesteps, 1.0 / num_chunks),
        )
        action_window[:, head_indices] = action_window[:, head_indices] + head_dt[..., None] * guided_heads
        timestep_window[:, head_indices] = torch.clamp(
            timestep_window[:, head_indices] - 1.0 / num_chunks,
            min=0.0,
        )
        if history_length:
            history = torch.cat([history[:, :, 1:], raw_velocity[:, :, None, :]], dim=2)
            history_valid = torch.cat(
                [history_valid[:, :, 1:], torch.ones((bsize, horizon, 1), dtype=torch.bool, device=device)],
                dim=2,
            )
        self._stream_head_state = {
            **next_state,
            "action_window": action_window.detach(),
            "timestep_window": timestep_window.detach(),
            "history": history.detach(),
            "history_valid": history_valid.detach(),
        }
        if inference_mode in ("stream-head-tactile-cfg", "stream-head-mean-tactile-cfg"):
            lambda_logger = getattr(self, "_tactile_cfg_lambda_logger", None)
            if lambda_logger is not None:
                strengths = (
                    cfg_strength.detach().reshape(-1)
                    if isinstance(cfg_strength, Tensor)
                    else torch.full((bsize,), cfg_strength, device=device)
                )
                # Compare the two position-zero velocity fields in normalized
                # action space, excluding any padded action dimensions.
                action_feature = getattr(self.config, "action_feature", None)
                width = action_feature.shape[0] if action_feature is not None else self.config.action_dim
                raw_head = raw_velocity[:, 0, :width].detach().float()
                tactile_head_field = tactile_velocity[:, :width].detach().float()
                branch_mse = (tactile_head_field - raw_head).square().mean(dim=-1)
                raw_rms = raw_head.square().mean(dim=-1).sqrt()
                tactile_rms = tactile_head_field.square().mean(dim=-1).sqrt()
                cosine = F.cosine_similarity(raw_head, tactile_head_field, dim=-1, eps=1e-8).clamp(-1, 1)
                # Near-zero fields have no meaningful direction. The CSV
                # writes these undefined cosine values as empty cells.
                cosine = torch.where((raw_rms > 1e-8) & (tactile_rms > 1e-8), cosine, torch.nan)
                # Transfer all diagnostics together, once per applied CFG step.
                samples = (
                    torch.stack(
                        (
                            strengths,
                            head_timesteps[:, 0],
                            branch_mse,
                            raw_rms,
                            tactile_rms,
                            cosine,
                        ),
                        dim=1,
                    )
                    .float()
                    .cpu()
                )
                lambda_logger.record(
                    inference_mode=inference_mode,
                    source="learned" if learned_cfg else "fixed",
                    lambda_values=samples[:, 0].tolist(),
                    timesteps=samples[:, 1].tolist(),
                    branch_mse=samples[:, 2].tolist(),
                    a0_rms=samples[:, 3].tolist(),
                    ca0_rms=samples[:, 4].tolist(),
                    cosine_similarity=samples[:, 5].tolist(),
                    exp_random_tactile=getattr(self, "_exp_random_tactile", False),
                )
        return action_window

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        *,
        ema: float = 0.0,
        **kwargs: Unpack[RTCActionSelectKwargs],
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)
        else:
            noise = noise.to(device=device, dtype=torch.float32)

        observation_delay_chunks = kwargs.get("observation_delay_chunks")
        observation_delay_tokens = kwargs.get("observation_delay_tokens")
        # ``tactile_batch`` is an internal condition, not an RTC kwarg. Pop it
        # before forwarding the remaining kwargs, otherwise the explicit
        # argument below is passed twice to ``sample_actions_from_prefix``.
        tactile_batch = kwargs.pop("tactile_batch", None)
        prefix_cache = self.encode_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
            observation_delay_chunks=observation_delay_chunks,
            observation_delay_tokens=observation_delay_tokens,
            tactile_batch=tactile_batch,
        )
        return self.sample_actions_from_prefix(
            prefix_cache, noise=noise, tactile_batch=tactile_batch, ema=ema, **kwargs
        )

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        observation_delay_chunks=None,
        observation_delay_tokens=None,
        tactile_batch=None,
        tactile_embedding=None,
        tactile_condition=None,
        inference_mode="stream",
        context_cfg_lambda=0.1,
        apply_head_guidance=True,
        return_tactile_copy: bool = False,
        return_tactile_lambda: bool = False,
        tactile_kv_cache: TactileKVCache | None = None,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        if tactile_embedding is None and tactile_batch is not None:
            tactile_embedding = self._encode_tactile(tactile_batch)
        if tactile_condition is None and (tactile_batch is not None or tactile_embedding is not None):
            tactile_condition = self._encode_tactile_adarms(tactile_batch, tactile_embedding)
        suffix_tactile = self._fm_tactile_suffix_embedding(tactile_embedding)
        tactile_count = self._tactile_token_count(suffix_tactile)
        has_ca0 = self._has_tactile_ca0(tactile_count, tactile_condition)
        if return_tactile_copy and not has_ca0:
            raise ValueError(
                "return_tactile_copy requires use_tactile_ca0=True with FM tactile tokens "
                "or tactile_adarms_target='ca0' with a tactile observation, or FM tactile K/V CA0"
            )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            x_t,
            timestep,
            observation_delay_chunks=observation_delay_chunks,
            observation_delay_tokens=observation_delay_tokens,
            tactile_embedding=suffix_tactile,
            has_ca0=has_ca0,
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        delay_token_count = self._delay_token_count(x_t.shape[1])
        has_summary = bool(tactile_count and self._use_tactile_summary())
        tactile_block_count = tactile_count + int(has_summary)
        if self.observation_delay_token_embedding is not None:
            full_att_2d_masks = self._apply_delay_token_mask(
                full_att_2d_masks,
                prefix_len=prefix_len,
                action_count=x_t.shape[1],
                action_start_offset=delay_token_count + tactile_block_count + int(has_ca0),
                query_offset=prefix_len,
                delay_token_count=delay_token_count,
            )
        if tactile_count:
            full_att_2d_masks = self._apply_tactile_token_mask(
                full_att_2d_masks,
                prefix_len=prefix_len,
                action_count=x_t.shape[1],
                query_offset=prefix_len,
                delay_token=delay_token_count,
                tactile_token_count=tactile_count,
                tactile_frame_size=self._fm_tactile_suffix_frame_size(),
                causal=getattr(self.config, "use_tactile_causal_attention", False),
                read_prefix=not getattr(self.config, "tactile_no_vlm_attention", False),
                read_vlm_tactile=getattr(self.config, "fm_tactile_reads_vlm_tactile", True),
                use_ca0=has_ca0,
                ca0_reads_tactile=self._use_tactile_ca0(),
                tactile_action_count=getattr(self.config, "streaming_chunk_size", self.config.chunk_size),
                prefix_tactile_mask=self._prefix_tactile_keys(prefix_pad_masks),
                has_summary=has_summary,
                summary_only=getattr(self.config, "fm_tactile_summary_only", True),
                all_actions=self._fm_tactile_suffix_all_actions(),
            )
        elif has_ca0:
            self._isolate_ca0(
                full_att_2d_masks, prefix_len + suffix_pad_masks.shape[1] - x_t.shape[1], prefix_len
            )
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        prefix_tactile_count = self._prefix_tactile_keys(prefix_pad_masks).sum(-1, keepdim=True)
        stride = 5 if getattr(self.config, "use_tactile_tcn", False) else 1
        prefix_frame_size = self._tactile_tokens_per_frame(vlm=True)
        prefix_offsets = (
            prefix_offsets + prefix_tactile_count // prefix_frame_size * stride - prefix_tactile_count
        )
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        position_tactile_mask = torch.zeros_like(suffix_pad_masks)
        if tactile_count:
            position_tactile_mask[:, delay_token_count : delay_token_count + tactile_count] = True
        position_ids = self._fm_tactile_position_ids(
            position_ids, position_tactile_mask, delay_token_count, tactile_count, has_ca0
        )
        tactile_kv_cache, tactile_kv_receivers = self._prepare_tactile_kv(
            tactile_embedding,
            position_ids,
            x_t.shape[1],
            tactile_kv_cache,
            suffix_tactile_count=tactile_count,
        )

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            auxiliary_token_count=delay_token_count + tactile_block_count,
            tactile_token_index=delay_token_count if tactile_count else None,
            tactile_token_count=tactile_block_count,
            tactile_kv_cache=tactile_kv_cache,
            tactile_kv_receivers=tactile_kv_receivers,
            tactile_condition=self._tactile_adarms_condition(tactile_condition, suffix_len, x_t.shape[1]),
            tactile_modulation_mask=self._tactile_adarms_mask(
                tactile_condition, suffix_pad_masks, x_t.shape[1]
            ),
            use_cache=self.config.use_cache,
            noise_condition=self._noise_condition(
                timestep,
                x_t.shape[1],
                tactile_token=tactile_block_count,
                has_ca0=has_ca0,
            ),
            delay_modulation_mask=self._observation_delay_modulation_mask(
                batch_size, x_t.device, observation_delay_chunks, observation_delay_tokens
            ),
            expert_condition=self._observation_delay_condition(
                batch_size,
                x_t.device,
                observation_delay_chunks,
                observation_delay_tokens,
                action_count=x_t.shape[1],
                tactile_token=tactile_block_count,
                has_ca0=has_ca0,
            ),
        )
        if past_key_values is not None:
            # Self-attention layers append suffix K/V in place; restore the prefix for the next step.
            for layer in past_key_values.layers:
                layer.crop(prefix_len - layer.get_seq_length())
        suffix_out = outputs_embeds[1]
        if return_tactile_lambda and (
            not return_tactile_copy or not getattr(self.config, "use_tactile_cfg_gate", False)
        ):
            raise ValueError("return_tactile_lambda requires the tactile CFG gate and return_tactile_copy")
        tactile_strength = (
            self._tactile_cfg_strength(suffix_out, x_t.shape[1]) if return_tactile_lambda else None
        )
        tactile_copy_out = None
        if return_tactile_copy:
            tactile_copy_out = suffix_out[:, -(x_t.shape[1] + 1)]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        if tactile_copy_out is not None:
            tactile_copy_out = self.action_out_proj(tactile_copy_out.to(dtype=torch.float32))
        if not apply_head_guidance:
            guided = v_t
        else:
            guided = self._apply_head_guidance(
                v_t,
                inference_mode=inference_mode,
                context_cfg_lambda=context_cfg_lambda,
                chunk_size=self.config.chunk_size,
                streaming_chunk_size=(
                    self.config.streaming_chunk_size if self.config.streaming else self.config.chunk_size
                ),
            )
        if return_tactile_lambda:
            return guided, tactile_copy_out, tactile_strength
        if return_tactile_copy:
            return guided, tactile_copy_out
        return guided
