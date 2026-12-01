# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

"""Exclusive worker boundary for snapshot preparation, chunk prediction and text generation."""

from __future__ import annotations

import inspect
import time
from copy import copy, deepcopy
from dataclasses import replace
from typing import Any

import numpy as np
import torch

from lerobot.policies import ChunkPolicySpec, PreTrainedPolicy, validate_trained_rtc_horizon
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    NormalizerProcessorStep,
    PolicyProcessorPipeline,
    RelativeActionsProcessorStep,
    RenameObservationsProcessorStep,
)
from lerobot.utils import OBS_STATE, QUERY_KIND, QUERY_TEXT

from .contracts import (
    DEFAULT_MAX_TEXT_INPUT_CHARS,
    DEFAULT_MAX_TEXT_OUTPUT_CHARS,
    ActionChunk,
    ActionProvenance,
    ExecutionMode,
    FeatureSpec,
    ObservationSnapshot,
    PolicyCapabilities,
    QueryKind,
)
from .prediction import chunk_inference_context, predict_chunk


class PolicyRunner:
    """Default current-observation runner; its processor pair is session owned.

    Features have already been mapped into checkpoint names and component order.
    Semantic conventions come from verified checkpoint metadata or explicit
    deployment configuration; dimensions alone are never claimed as compatibility.
    """

    def __init__(
        self,
        policy: PreTrainedPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        *,
        action_interval: float,
        features: tuple[FeatureSpec, ...],
        action_feature: FeatureSpec,
        modes: tuple[ExecutionMode, ...] = (ExecutionMode.CHUNK,),
        language_processors: tuple[PolicyProcessorPipeline, PolicyProcessorPipeline] | None = None,
        robot_type: str = "",
        max_text_input: int = DEFAULT_MAX_TEXT_INPUT_CHARS,
        max_text_output: int = DEFAULT_MAX_TEXT_OUTPUT_CHARS,
        language_enabled: bool | None = None,
    ) -> None:
        """Validate a deployment and own its canonical processor pairs."""
        self.policy = policy
        self.preprocessor = preprocessor
        self._prefix_preprocessor: PolicyProcessorPipeline | None = None
        self.postprocessor = postprocessor
        self.robot_type = robot_type
        self.max_text_input = max_text_input
        self.max_text_output = max_text_output
        self._model_action_dim: int | None = None
        if max_text_input <= 0 or max_text_output <= 0:
            raise ValueError("Text input and output bounds must be positive.")
        supports_language = policy.supports_text_generation()
        if language_enabled is True and not supports_language:
            raise ValueError("Language is enabled but this policy has no text capability.")
        spec = self._policy_spec = policy.chunk_inference_spec()
        if not spec.current_observation_only:
            raise ValueError("The default runner does not implement temporal observation sampling.")
        modes = tuple(ExecutionMode(mode) for mode in modes)
        if any(mode not in spec.modes for mode in modes):
            raise ValueError(f"Unsupported execution mode; policy declares {spec.modes!r}.")
        rtc_config = getattr(policy.config, "rtc_config", None)
        rtc_modes = tuple(mode for mode in modes if mode != ExecutionMode.CHUNK)
        if rtc_modes:
            if rtc_config is None or not rtc_config.enabled:
                raise ValueError("RTC serving requires deployment-owned enabled RTC configuration.")
            resolved_rtc = ExecutionMode(f"rtc_{rtc_config.mode}")
            if any(mode != resolved_rtc for mode in rtc_modes):
                raise ValueError("Requested RTC mode differs from the deployment's effective RTC mode.")
            if not 0 < rtc_config.execution_horizon <= spec.prediction_steps:
                raise ValueError("RTC execution_horizon must fit the policy prediction horizon.")
            if ExecutionMode.RTC_TRAINED in rtc_modes:
                validate_trained_rtc_horizon(
                    rtc_config.execution_horizon, spec.prediction_steps, spec.training_max_delay
                )
            try:
                inspect.signature(policy.predict_action_chunk).bind(
                    {}, inference_delay=0, prev_chunk_left_over=None
                )
            except (TypeError, ValueError) as exc:
                raise ValueError("Declared RTC support requires the RTC chunk call interface.") from exc
        self.capabilities = PolicyCapabilities(
            modes=modes,
            prediction_steps=spec.prediction_steps,
            execution_steps=spec.execution_steps,
            action_interval=action_interval,
            features=tuple(features),
            action_feature=action_feature,
            language=supports_language and language_enabled is not False,
            training_max_delay=spec.training_max_delay,
            rtc_horizon=rtc_config.execution_horizon if rtc_modes and rtc_config is not None else 0,
            retains_session_state=spec.retains_session_state,
        )
        self._validate_feature_contract()
        self._validate_processor_pair(preprocessor, postprocessor)
        self._relative_step = next(
            (
                step
                for step in preprocessor.steps
                if isinstance(step, RelativeActionsProcessorStep) and step.enabled
            ),
            None,
        )
        self._normalizer_step = next(
            (step for step in preprocessor.steps if isinstance(step, NormalizerProcessorStep)), None
        )
        # Chunk callers never use select_action's private playback queue. A prior
        # sync binding must not hold an old anchor across complete chunk calls.
        if self._relative_step is not None:
            self._relative_step.bind_action_queue(None)
            action_names = self.capabilities.action_feature.names
            if action_names:
                if (
                    self._relative_step.action_names
                    and tuple(self._relative_step.action_names) != action_names
                ):
                    raise ValueError(
                        "Relative-action processor names differ from the canonical action order."
                    )
                self._relative_step.action_names = list(action_names)
            elif self._relative_step.exclude_joints:
                raise ValueError("Relative joint exclusions require ordered canonical action names.")
        self.language_processors = language_processors
        if self.capabilities.language and language_processors is None:
            # Copy the PAIR at once: AbsoluteActions must still point to its own
            # RelativeActions step, not the action pipeline's mutable anchor.
            self.language_processors = deepcopy((preprocessor, postprocessor))
        if self.language_processors is not None:
            self._validate_processor_pair(*self.language_processors)
            if any(
                step is other for step in preprocessor.steps for other in self.language_processors[0].steps
            ):
                raise ValueError("Language and action processors must have isolated step instances.")

    @staticmethod
    def _validate_processor_pair(
        preprocessor: PolicyProcessorPipeline, postprocessor: PolicyProcessorPipeline
    ) -> None:
        for step in preprocessor.steps:
            if isinstance(step, RenameObservationsProcessorStep) and step.rename_map:
                raise ValueError(
                    "Canonical features are already mapped; the runner rename_map must be empty."
                )
        for step in postprocessor.steps:
            if (
                isinstance(step, AbsoluteActionsProcessorStep)
                and step.enabled
                and not any(step.relative_step is candidate for candidate in preprocessor.steps)
            ):
                raise ValueError("Relative action postprocessor must be paired with its preprocessor.")

    def _validate_feature_contract(self) -> None:
        self.policy.validate_chunk_input_features(self.capabilities.features)
        output = self.policy.config.action_feature
        action = self.capabilities.action_feature
        if output is None or action.name != "action" or action.shape != tuple(output.shape):
            raise ValueError("Canonical action feature differs from policy output_features.")
        if action.kind != "tensor" or len(action.shape) != 1 or action.dtype != "float32":
            raise ValueError("The default runner requires a one-dimensional float32 action representation.")
        checkpoint_names = getattr(self.policy.config, "action_feature_names", None)
        if checkpoint_names and tuple(checkpoint_names) != action.names:
            raise ValueError("Canonical action component order differs from checkpoint action_feature_names.")
        state = next((feature for feature in self.capabilities.features if feature.name == OBS_STATE), None)
        if (
            state is not None
            and state.names
            and action.names
            and set(state.names) == set(action.names)
            and state.names != action.names
        ):
            raise ValueError("State and action component order must be aligned.")

    def _batch(self, observation: ObservationSnapshot) -> dict[str, Any]:
        expected_names = {feature.name for feature in self.capabilities.features}
        received_names = set(observation.features)
        if received_names != expected_names:
            missing = sorted(expected_names - received_names)
            unexpected = sorted(received_names - expected_names)
            raise ValueError(
                "Observation feature names differ from the serving contract: "
                f"missing={missing}, unexpected={unexpected}, expected={sorted(expected_names)}"
            )
        if len(observation.task) > self.max_text_input:
            raise ValueError("Instruction exceeds the configured text-input limit.")
        batch: dict[str, Any] = {}
        for feature in self.capabilities.features:
            array = observation.features[feature.name]
            if array.shape != feature.shape or array.dtype != np.dtype(feature.dtype):
                raise ValueError(
                    f"Observation shape/dtype differs from the serving contract: {feature.name}."
                )
            if array.dtype.kind == "f" and not np.isfinite(array).all():
                raise ValueError(f"Observation contains non-finite values: {feature.name}.")
            tensor = torch.from_numpy(array.copy())
            if feature.kind == "rgb":
                tensor = tensor.permute(2, 0, 1).contiguous().to(torch.float32).div_(255)
            batch[feature.name] = tensor.unsqueeze(0)
        if observation.tactile_history is not None:
            specifications = {feature.name: feature for feature in self.capabilities.features}
            for name, history in observation.tactile_history.items():
                feature = specifications.get(name)
                if feature is None or "tactile" not in name.lower() or feature.kind != "tensor":
                    raise ValueError(f"Unknown tactile history feature {name!r}")
                if (
                    history.shape[1:] != feature.shape
                    or history.dtype != np.dtype(feature.dtype)
                    or not np.isfinite(history).all()
                ):
                    raise ValueError(
                        f"Tactile history shape/dtype/value differs from the serving contract: {name}"
                    )
                # Use the original feature key so saved normalization applies to
                # every frame, rather than treating history as an unnormalized extra.
                batch[name] = torch.from_numpy(history.copy()).unsqueeze(0)
        batch["task"] = [observation.task]
        batch["robot_type"] = self.robot_type
        if observation.tactile_hmm_state is not None:
            from lerobot.policies.smolvla.tactile_hmm import TACTILE_HMM_STATE

            batch[TACTILE_HMM_STATE] = torch.tensor([observation.tactile_hmm_state], dtype=torch.long)
        return batch

    def _prepare_observation(
        self, observation: ObservationSnapshot, preprocessor: PolicyProcessorPipeline | None = None
    ) -> dict[str, Any]:
        processor = self.preprocessor if preprocessor is None else preprocessor
        prepared = processor(self._batch(observation))
        if observation.tactile_history is not None:
            prepared["_runtime_tactile_history"] = True
        return prepared

    def predict(
        self,
        observation: ObservationSnapshot,
        *,
        mode: ExecutionMode = ExecutionMode.CHUNK,
        inference_delay: int = 0,
        model_continuation: torch.Tensor | None = None,
        canonical_continuation: torch.Tensor | None = None,
        provenance: ActionProvenance | None = None,
        inference_mode: str | None = None,
        ema: float = 0.0,
    ) -> ActionChunk:
        """Preprocess a fresh snapshot and return a validated canonical action chunk."""
        mode = ExecutionMode(mode)
        if mode not in self.capabilities.modes:
            raise ValueError(f"Execution mode {mode.value!r} was not enabled by this deployment.")
        prepared = self._prepare_observation(observation)
        policy_kwargs: dict[str, Any] = {}
        if inference_mode is not None:
            policy_kwargs["inference_mode"] = inference_mode
        if ema:
            policy_kwargs["ema"] = ema
        return self._predict_prepared(
            prepared,
            observation=observation,
            mode=mode,
            inference_delay=inference_delay,
            model_continuation=model_continuation,
            canonical_continuation=canonical_continuation,
            provenance=provenance,
            policy_kwargs=policy_kwargs or None,
        )

    def encode_prefix(self, observation: ObservationSnapshot) -> tuple[dict[str, Any], Any]:
        """Prepare one observation and encode a policy-specific VLM prefix."""
        encoder = getattr(self.policy, "encode_prefix", None)
        if not callable(encoder):
            raise ValueError("The loaded policy does not expose split prefix encoding.")
        prepared = self._prepare_observation(observation, self._prefix_preprocessor)
        return prepared, encoder(prepared)

    def predict_from_prefix(
        self,
        prepared: dict[str, Any],
        prefix_cache: Any,
        *,
        observation: ObservationSnapshot,
        provenance: ActionProvenance | None = None,
        inference_mode: str = "stream",
        context_cfg_lambda: float = 0.1,
        tactile_cfg_lambda: float = 1.5,
        cache_delay: int = 1,
        ema: float = 0.0,
        streaming_window_size: int | None = None,
        observation_delay_tokens: int | None = None,
        observation_delay_chunks: int | None = None,
    ) -> ActionChunk:
        """Run the FM/action stage against an already encoded VLM prefix."""
        predictor = getattr(self.policy, "predict_action_chunk_from_prefix", None)
        if not callable(predictor):
            raise ValueError("The loaded policy does not expose split prefix inference.")
        # The VLM cache may intentionally lag behind the control stream. Build
        # a fresh FM batch from the current observation so dynamic conditions
        # such as tactile tokens are refreshed for every denoising invocation.
        fm_prepared = self._prepare_observation(observation)
        if observation_delay_tokens is not None:
            fm_prepared["observation_delay_tokens"] = torch.tensor(
                [observation_delay_tokens], dtype=torch.long
            )
        if observation_delay_chunks is not None:
            fm_prepared["observation_delay_chunks"] = torch.tensor(
                [observation_delay_chunks], dtype=torch.long
            )
        spec = self._policy_spec
        window_kwargs = {}
        if streaming_window_size is not None:
            window_kwargs["streaming_window_size"] = streaming_window_size
            spec = replace(spec, execution_steps=streaming_window_size)
        elif (
            inference_mode == "stream"
            and self.policy.config.type == "smolvla"
            and self.policy.config.streaming
        ):
            spec = replace(spec, execution_steps=self.policy.config.streaming_chunk_size)
        return self._predict_prepared(
            fm_prepared,
            observation=observation,
            mode=ExecutionMode.CHUNK,
            provenance=provenance,
            spec=spec,
            predictor=lambda batch: predictor(
                batch,
                prefix_cache,
                inference_mode=inference_mode,
                context_cfg_lambda=context_cfg_lambda,
                tactile_cfg_lambda=tactile_cfg_lambda,
                **({"cache_delay": cache_delay} if inference_mode == "stream-head-cache" else {}),
                **({"ema": ema} if ema else {}),
                **window_kwargs,
            ),
        )

    def _predict_prepared(
        self,
        prepared: dict[str, Any],
        *,
        observation: ObservationSnapshot,
        mode: ExecutionMode,
        inference_delay: int = 0,
        model_continuation: torch.Tensor | None = None,
        canonical_continuation: torch.Tensor | None = None,
        provenance: ActionProvenance | None = None,
        predictor=None,
        policy_kwargs: dict[str, Any] | None = None,
        spec: ChunkPolicySpec | None = None,
    ) -> ActionChunk:
        started = time.perf_counter()
        with chunk_inference_context(mode):
            preprocessed_at = time.perf_counter()
            prediction = predict_chunk(
                self.policy,
                self.postprocessor,
                prepared,
                spec=self._policy_spec if spec is None else spec,
                mode=mode,
                canonical_action_dim=self.capabilities.action_feature.shape[0],
                model_action_dim=self._model_action_dim,
                device=self.policy.config.device or "cpu",
                rtc_horizon=self.capabilities.rtc_horizon,
                inference_delay=inference_delay,
                model_continuation=model_continuation,
                canonical_continuation=canonical_continuation,
                relative_step=self._relative_step,
                normalizer_step=self._normalizer_step,
                predictor=predictor,
                policy_kwargs=policy_kwargs,
            )
            self._model_action_dim = prediction.model_actions.shape[1]
            self.capabilities = replace(self.capabilities, model_action_dim=self._model_action_dim)
            canonical = prediction.canonical_actions.to(device="cpu", dtype=torch.float32).clone()
            model = (
                prediction.model_actions.to(device="cpu", dtype=torch.float32).clone()
                if mode != ExecutionMode.CHUNK
                else None
            )
        finished = time.perf_counter()
        return ActionChunk(
            model_actions=model,
            canonical_actions=canonical,
            provenance=provenance
            or ActionProvenance(
                capture_time=observation.capture_time,
                task=observation.task,
                task_version=observation.task_version,
                observation_id=observation.observation_id,
            ),
            execution_steps=len(canonical),
            server_durations={
                "preprocessing": preprocessed_at - started,
                "policy": prediction.predicted_at - preprocessed_at,
                "postprocessing": finished - prediction.predicted_at,
            },
        )

    def query(self, observation: ObservationSnapshot, *, kind: str, text: str) -> str:
        """Use isolated processors for one bounded language request."""
        if not self.capabilities.language or self.language_processors is None:
            raise ValueError("This policy does not support text queries.")
        try:
            query_kind = QueryKind(kind)
        except (ValueError, TypeError) as exc:
            raise ValueError("Unsupported language query kind.") from exc
        if not text.strip() or len(text) > self.max_text_input:
            raise ValueError("Query text is empty or exceeds the configured input limit.")
        batch = self._batch(observation)
        batch[QUERY_KIND] = query_kind.value
        batch[QUERY_TEXT] = text
        with torch.inference_mode():
            prepared = self.language_processors[0](batch)
            answer = self.policy.generate_text(prepared)
        if not isinstance(answer, str) or not answer.strip() or len(answer) > self.max_text_output:
            raise ValueError("Text generation returned an empty, invalid, or oversized answer.")
        return answer.strip()

    def for_session(self, _session_id: str) -> PolicyRunner:
        """Give a Runtime session its own policy state and paired processors."""
        fork_policy = getattr(self.policy, "fork_runtime_session", None)
        if not callable(fork_policy):
            shared_weights = {id(parameter): parameter for parameter in self.policy.parameters()}
            runner = deepcopy(self, shared_weights)
        else:
            runner = copy(self)
            runner.policy = fork_policy()
            (
                runner.preprocessor,
                runner.postprocessor,
                runner._relative_step,
                runner._normalizer_step,
                runner.language_processors,
            ) = deepcopy(
                (
                    self.preprocessor,
                    self.postprocessor,
                    self._relative_step,
                    self._normalizer_step,
                    self.language_processors,
                )
            )
        # Async prefix refresh must not change the FM postprocessor's action anchor.
        if callable(getattr(runner.policy, "encode_prefix", None)):
            runner._prefix_preprocessor = deepcopy(runner.preprocessor)
        return runner

    def reset(self, *, full: bool = True) -> None:
        """Full run reset clears state; motion invalidation preserves planner memory."""
        if not full:
            self.policy.drop_queued_actions()
            return
        self.policy.reset()
        self.preprocessor.reset()
        if self._prefix_preprocessor is not None:
            self._prefix_preprocessor.reset()
        self.postprocessor.reset()
        if self.language_processors is not None:
            self.language_processors[0].reset()
            self.language_processors[1].reset()
