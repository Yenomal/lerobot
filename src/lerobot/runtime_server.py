"""Standalone server-side Runtime for observation/action control streams."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import logging
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from huggingface_hub import snapshot_download

from lerobot.configs import PreTrainedConfig
from lerobot.configs.types import FeatureType
from lerobot.inference import ExecutionMode, FeatureSpec, ObservationSnapshot, PolicyRunner
from lerobot.policies import get_policy_class, make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import validate_streaming_window_size
from lerobot.policies.smolvla.tactile_hmm import TactileHMM
from lerobot.runtime_protocol import PROTOCOL_VERSION, read_message, write_message
from lerobot.transport.protocol import Envelope, ErrorCode, MessageType

if TYPE_CHECKING:
    from lerobot.runtime_workers import ProcessStreamingRunner

logger = logging.getLogger(__name__)


def _resolve_device(device: str) -> str:
    """Validate requested accelerator and explain CUDA build/driver mismatches early."""
    try:
        torch_device = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid torch device {device!r}") from exc
    if torch_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested {device}, but CUDA is unavailable to torch {torch.__version__} "
                f"(CUDA build {torch.version.cuda!r}). Check that the container can access the GPU and "
                "that the PyTorch CUDA build is supported by the host driver. On Linux x86_64, "
                "recreate the environment with `uv sync --locked --extra remote --extra smolvla`; "
                "this project lock uses CUDA 12.6 wheels for drivers supporting CUDA 12.x."
            )
        if torch_device.index is not None and torch_device.index >= torch.cuda.device_count():
            raise ValueError(
                f"Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible"
            )
    return str(torch_device)


def _feature_specs(config: PreTrainedConfig) -> tuple[tuple[FeatureSpec, ...], FeatureSpec]:
    if not config.input_features or not config.output_features:
        raise ValueError("Checkpoint config must contain input_features and output_features")
    features = []
    for name, feature in config.input_features.items():
        visual = feature.type is FeatureType.VISUAL
        shape = tuple(feature.shape)
        if visual:
            if len(shape) != 3 or shape[0] != 3:
                raise ValueError(f"Checkpoint visual feature {name!r} must use CHW shape with three channels")
            shape = (shape[1], shape[2], shape[0])
        features.append(
            FeatureSpec(
                name,
                shape,
                "uint8" if visual else "float32",
                kind="rgb" if visual else "tensor",
                semantics="checkpoint",
            )
        )
    output = config.action_feature
    if output is None:
        raise ValueError("Checkpoint config must contain an action output feature")
    action_names = tuple(getattr(config, "action_feature_names", ()) or ())
    action = FeatureSpec(
        "action",
        tuple(output.shape),
        "float32",
        names=action_names,
        semantics="checkpoint",
    )
    return tuple(features), action


def load_runtime_runner(checkpoint: str, device: str, *, exp_random_tactile: bool = False) -> PolicyRunner:
    """Load a checkpoint using only its saved model and processor configuration."""
    device = _resolve_device(device)
    path = Path(checkpoint)
    resolved = path.resolve() if path.is_dir() else Path(snapshot_download(checkpoint))
    config = PreTrainedConfig.from_pretrained(resolved)
    config.pretrained_path = resolved
    config.device = device
    policy_class = get_policy_class(config.type)
    policy = policy_class.from_pretrained(resolved, config=config)
    policy.to(device).eval()
    if exp_random_tactile:
        enable_experiment = getattr(policy, "enable_random_tactile_experiment", None)
        if not callable(enable_experiment):
            raise ValueError("--exp-random-tactile requires a SmolVLA tactile-token policy")
        enable_experiment()
        logger.info("Random tactile experiment enabled: normalized N(0,1), independent RNG seed=0")
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=resolved,
        preprocessor_overrides={
            "device_processor": {"device": device},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    features, action = _feature_specs(config)
    return PolicyRunner(
        policy,
        preprocessor,
        postprocessor,
        action_interval=1.0,
        features=features,
        action_feature=action,
        modes=(ExecutionMode.CHUNK,),
    )


def _validate_tactile_mode(runner: PolicyRunner | ProcessStreamingRunner, inference_mode: str) -> None:
    if inference_mode not in (
        "stream-head-tactile",
        "stream-head-tactile-cfg",
        "stream-head-mean-tactile-cfg",
    ):
        return
    config = runner.policy.config
    adarms_ca0 = getattr(config, "tactile_adarms_uses_ca0", False)
    kv_ca0 = getattr(config, "fm_tactile_kv_uses_ca0", False)
    if not (getattr(config, "use_fm_tactile_token", False) or kv_ca0 or adarms_ca0):
        raise ValueError(
            f"{inference_mode} requires use_fm_tactile_token=True, tactile K/V CA0, or tactile AdaLN-Zero CA0"
        )
    if not (getattr(config, "use_tactile_ca0", True) or kv_ca0 or adarms_ca0):
        raise ValueError(
            f"{inference_mode} requires use_tactile_ca0=True; use stream or stream-head without CA0"
        )
    if not getattr(config, "streaming", False) or not all(
        callable(getattr(runner, method, None)) for method in ("encode_prefix", "predict_from_prefix")
    ):
        raise ValueError(f"{inference_mode} requires split streaming inference")


def _validate_streaming_options(
    runner: PolicyRunner | ProcessStreamingRunner,
    inference_mode: str,
    cache_delay: int,
    streaming_window_size: int | None,
) -> None:
    if streaming_window_size is None and inference_mode not in ("stream-head-cache", "stream-head-mean-ht"):
        return
    config = runner.policy.config
    if not getattr(config, "streaming", False) or not all(
        callable(getattr(runner, method, None)) for method in ("encode_prefix", "predict_from_prefix")
    ):
        option = "--streaming-window-size" if streaming_window_size is not None else inference_mode
        raise ValueError(f"{option} requires split streaming inference")
    if streaming_window_size is not None:
        if not inference_mode.startswith("stream-head") or getattr(config, "type", None) != "smolvla":
            raise ValueError("--streaming-window-size requires a SmolVLA stream-head inference mode")
        validate_streaming_window_size(streaming_window_size, config.streaming_chunk_size)
    if inference_mode == "stream-head-cache":
        horizon = config.chunk_size
        if type(cache_delay) is not int or not 0 <= cache_delay < horizon:
            raise ValueError(f"cache_delay must be an integer in [0, {horizon})")


def _validate_ema(runner: PolicyRunner | ProcessStreamingRunner, ema: float) -> None:
    if not 0.0 <= ema < 1.0:
        raise ValueError("ema must be in [0, 1)")
    if ema and getattr(runner.policy.config, "type", None) != "smolvla":
        raise ValueError("ema requires a SmolVLA checkpoint")


class RuntimeSession:
    """Server-owned action queue and at-least-once action delivery."""

    def __init__(
        self,
        runner: PolicyRunner | ProcessStreamingRunner,
        queue_size: int,
        *,
        streaming_horizon: int | None = None,
        streaming_watermark: int | None = None,
        streaming_window_size: int | None = None,
        inference_mode: str = "stream",
        context_cfg_lambda: float = 0.1,
        tactile_cfg_lambda: float = 1.5,
        cache_delay: int = 1,
        ema: float = 0.0,
    ) -> None:
        if queue_size <= 0:
            raise ValueError("runtime_queue_size must be positive")
        _validate_tactile_mode(runner, inference_mode)
        _validate_streaming_options(runner, inference_mode, cache_delay, streaming_window_size)
        _validate_ema(runner, ema)
        self.runner = runner
        self.queue_size = queue_size
        self.actions: deque[np.ndarray] = deque()
        self.pending: dict[str, Any] | None = None
        self.next_action_id = 0
        self.last_acknowledged_id: int | None = None
        self.task: str | None = None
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
            raise ValueError(
                "inference_mode must be one of: diffusion, stream, stream-head, stream-head-cache, "
                "stream-head-context-cfg, stream-head-mean, stream-head-mean-ht, stream-head-tactile, "
                "stream-head-tactile-cfg, stream-head-mean-tactile-cfg"
            )
        if context_cfg_lambda < 0 or not np.isfinite(context_cfg_lambda):
            raise ValueError("context_cfg_lambda must be finite and non-negative")
        if tactile_cfg_lambda < 0 or not np.isfinite(tactile_cfg_lambda):
            raise ValueError("tactile_cfg_lambda must be finite and non-negative")
        self.inference_mode = inference_mode
        self.context_cfg_lambda = float(context_cfg_lambda)
        self.tactile_cfg_lambda = float(tactile_cfg_lambda)
        self.cache_delay = cache_delay
        self.ema = ema
        self.streaming_window_size = streaming_window_size
        self.execution_id = 0
        config = runner.policy.config
        self._tactile_hmm = None
        self._tactile_hmm_posterior = None
        if getattr(config, "use_tactile_hmm", False):
            if config.tactile_hmm_metadata is None:
                raise ValueError("The checkpoint is missing tactile PCA/HMM parameters")
            self._tactile_hmm = TactileHMM(config.tactile_hmm_metadata)
        lengths = [1]
        fm_history = getattr(config, "use_fm_tactile_token", False) or getattr(
            config, "use_fm_tactile_kv_cache", False
        )
        for branch, enabled in (("fm", fm_history), ("vlm", getattr(config, "use_vlm_tactile_token", False))):
            if enabled:
                value = getattr(config, f"{branch}_tactile_token_history_length", None)
                length = int(getattr(config, "tactile_token_history_length", 1) if value is None else value)
                stride = getattr(config, "fm_tactile_token_history_stride", 1) if branch == "fm" else 1
                lengths.append(1 + (length - 1) * stride)
        self._tactile_history_length = max(lengths)
        self._tactile_history: deque[tuple[float, dict[str, np.ndarray]]] = deque(
            maxlen=self._tactile_history_length
        )
        self._prefix_bundle: tuple[dict[str, Any], Any] | None = None
        self._prefix_future = None
        self._prefix_execution_id: int | None = None
        self._prefix_executor = None
        self._streaming_enabled = (
            inference_mode != "diffusion"
            and bool(getattr(runner.policy.config, "streaming", False))
            and callable(getattr(runner, "encode_prefix", None))
            and callable(getattr(runner, "predict_from_prefix", None))
        )
        if self._streaming_enabled:
            horizon = int(streaming_horizon or getattr(runner.policy.config, "chunk_size", queue_size))
            watermark = (
                int(streaming_watermark)
                if streaming_watermark is not None
                else max(0, horizon - int(getattr(runner.policy.config, "streaming_chunk_size", 1)))
            )
            if horizon <= 0 or watermark < 0 or watermark >= horizon:
                raise ValueError("streaming_watermark must be in [0, streaming_horizon)")
            self.streaming_horizon = horizon
            self.streaming_watermark = watermark
            self._refresh_after = horizon - watermark
            self._prefix_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="lerobot-runtime-vlm-refresh",
            )
        else:
            self.streaming_horizon = 0
            self.streaming_watermark = 0
            self._refresh_after = 0

    def _collect_prefix(self, *, wait: bool = False) -> None:
        if self._prefix_future is None:
            return
        if not wait and not self._prefix_future.done():
            return
        prepared, cache = self._prefix_future.result()
        self._prefix_bundle = (prepared, cache)
        self._prefix_execution_id = self._prefix_future_execution_id
        self._prefix_future = None

    def _schedule_prefix(self, observation: ObservationSnapshot, execution_id: int) -> None:
        if not self._streaming_enabled or self._prefix_future is not None:
            return
        self._prefix_future_execution_id = execution_id
        self._prefix_future = self._prefix_executor.submit(self.runner.encode_prefix, observation)

    def _infer_streaming(self, observation: ObservationSnapshot, sequence: int) -> dict[str, Any]:
        self._collect_prefix()
        if self._prefix_bundle is None:
            self._schedule_prefix(observation, self.execution_id)
            self._collect_prefix(wait=True)
        elif self.execution_id - (self._prefix_execution_id or 0) >= self._refresh_after:
            self._schedule_prefix(observation, self.execution_id)

        # Advance the FM window after all actions from the previous group are consumed.
        if not self.actions:
            self._collect_prefix()
            if self._prefix_bundle is None:
                self._collect_prefix(wait=True)
            prepared, prefix_cache = self._prefix_bundle
            streaming_kwargs: dict[str, Any] = {**self._prefix_delay_kwargs()}
            if self.inference_mode == "stream-head-cache":
                streaming_kwargs["cache_delay"] = self.cache_delay
            if self.ema:
                streaming_kwargs["ema"] = self.ema
            if self.streaming_window_size is not None:
                streaming_kwargs["streaming_window_size"] = self.streaming_window_size
            chunk = self.runner.predict_from_prefix(
                prepared,
                prefix_cache,
                observation=observation,
                inference_mode=self.inference_mode,
                context_cfg_lambda=self.context_cfg_lambda,
                tactile_cfg_lambda=self.tactile_cfg_lambda,
                **streaming_kwargs,
            )
            actions = chunk.canonical_actions.detach().cpu().numpy().astype(np.float32, copy=True)
            if actions.ndim != 2 or len(actions) == 0:
                raise ValueError("Streaming policy returned an empty action horizon")
            if self.inference_mode == "stream":
                execution_steps = int(
                    getattr(self.runner.policy.config, "streaming_chunk_size", len(actions))
                )
            else:
                execution_steps = self.streaming_window_size or 1
            self.actions.extend(actions[1:execution_steps])
            action = actions[0]
        else:
            action = self.actions.popleft()

        self.execution_id += 1
        response = {
            "op": "action",
            "protocol_version": PROTOCOL_VERSION,
            "action_id": self.next_action_id,
            "sequence": sequence,
            "action": np.asarray(action, dtype=np.float32),
            "queue_size": len(self.actions),
            "streaming": {
                "execution_id": self.execution_id,
                "prefix_execution_id": self._prefix_execution_id,
                "refresh_after": self._refresh_after,
            },
        }
        self.next_action_id += 1
        self.pending = response
        return response

    def _prefix_delay_kwargs(self) -> dict[str, int]:
        """Condition FM on how far execution has advanced beyond its VLM prefix."""
        config = self.runner.policy.config
        if getattr(config, "observation_delay_max_tokens", 0) > 0:
            delay = min(
                max(0, self.execution_id - (self._prefix_execution_id or 0)),
                int(config.observation_delay_max_tokens),
            )
            return {"observation_delay_tokens": delay}
        if getattr(config, "observation_delay_max_chunks", 0) > 0:
            chunk_size = max(1, int(getattr(config, "streaming_chunk_size", 1)))
            delay = min(
                max(0, self.execution_id - (self._prefix_execution_id or 0)) // chunk_size,
                int(config.observation_delay_max_chunks),
            )
            return {"observation_delay_chunks": delay}
        return {}

    def _discard_prefix(self) -> None:
        if self._prefix_future is not None and not self._prefix_future.cancel():
            concurrent.futures.wait((self._prefix_future,))
        self._prefix_future = None
        self._prefix_bundle = None
        self._prefix_execution_id = None

    def reset(self) -> None:
        self.actions.clear()
        self.pending = None
        self.next_action_id = 0
        self.last_acknowledged_id = None
        self.task = None
        self.execution_id = 0
        self._tactile_history.clear()
        self._tactile_hmm_posterior = None
        self._discard_prefix()
        self.runner.reset(full=True)

    def close(self) -> None:
        if self._prefix_executor is not None:
            self._prefix_executor.shutdown(wait=True, cancel_futures=True)

    def acknowledge(self, action_id: int) -> None:
        if action_id == self.last_acknowledged_id:
            return
        if self.pending is None or action_id != self.pending["action_id"]:
            raise ValueError("Action acknowledgement does not match the pending action")
        self.last_acknowledged_id = action_id
        self.pending = None

    def infer(self, features: dict[str, np.ndarray], task: str, sequence: int) -> dict[str, Any]:
        if self.pending is not None:
            # The client may have lost the response. Replaying the exact action
            # is safer than advancing the queue without confirmation.
            return {**self.pending, "replayed": True, "sequence": sequence}
        if self.task is not None and task != self.task:
            # Never execute a queued plan conditioned on an earlier instruction.
            self.actions.clear()
            self._discard_prefix()
            self.runner.reset(full=True)
            self.execution_id = 0
            self._tactile_history.clear()
            self._tactile_hmm_posterior = None
        self.task = task
        observation = self._observation(features, task, sequence)
        if self._streaming_enabled:
            return self._infer_streaming(observation, sequence)
        if not self.actions:
            # SmolVLA's direct chunk API defaults to its stateful streaming
            # window. Explicitly select full-chunk diffusion here; the split
            # streaming path above already passes its own mode explicitly.
            inference_mode = (
                "diffusion"
                if self.inference_mode == "diffusion"
                and getattr(self.runner.policy.config, "type", None) == "smolvla"
                else None
            )
            chunk = self.runner.predict(
                observation,
                mode=ExecutionMode.CHUNK,
                inference_mode=inference_mode,
                **({"ema": self.ema} if self.ema else {}),
            )
            actions = chunk.canonical_actions.detach().cpu().numpy().astype(np.float32, copy=True)
            if actions.ndim != 2 or len(actions) == 0:
                raise ValueError("Policy returned an empty action horizon")
            self.actions.extend(actions[1 : self.queue_size])
            action = actions[0]
        else:
            action = self.actions.popleft()
        response = {
            "op": "action",
            "protocol_version": PROTOCOL_VERSION,
            "action_id": self.next_action_id,
            "sequence": sequence,
            "action": np.asarray(action, dtype=np.float32),
            "queue_size": len(self.actions),
        }
        self.next_action_id += 1
        self.pending = response
        return response

    def _observation(self, features: dict[str, np.ndarray], task: str, sequence: int) -> ObservationSnapshot:
        """Append each accepted control observation, even while actions play back.

        Every submitted prefix/FM snapshot owns its history; background VLM
        work cannot observe later appends or a reset of the session's pool.
        """
        now = time.monotonic()
        config = self.runner.policy.config
        hmm_state = None
        if self._tactile_hmm is not None:
            emission = self._tactile_hmm.log_emissions(
                *(features[key] for key in self._tactile_hmm.policy_features)
            )
            self._tactile_hmm_posterior = self._tactile_hmm.update(emission, self._tactile_hmm_posterior)
            hmm_state = int(self._tactile_hmm_posterior.argmax())
        enabled = (
            getattr(config, "use_fm_tactile_token", False)
            or getattr(config, "use_fm_tactile_kv_cache", False)
            or getattr(config, "use_vlm_tactile_token", False)
        )
        tactile = {
            name: np.array(value, copy=True)
            for name, value in features.items()
            if enabled and "tactile" in name.lower()
        }
        history = None
        times = ()
        if tactile:
            self._tactile_history.append((now, tactile))
            frames = list(self._tactile_history)
            frames = [frames[0]] * (self._tactile_history_length - len(frames)) + frames
            history = {name: np.stack([values[name] for _, values in frames]) for name in tactile}
            times = tuple(timestamp for timestamp, _ in frames)
        return ObservationSnapshot(
            features,
            now,
            task,
            observation_id=str(sequence),
            tactile_history=history,
            tactile_history_times=times,
            tactile_hmm_state=hmm_state,
        )


class RuntimeServer:
    def __init__(
        self,
        runner: PolicyRunner | ProcessStreamingRunner,
        host: str,
        port: int,
        queue_size: int,
        *,
        streaming_horizon: int | None = None,
        streaming_watermark: int | None = None,
        streaming_window_size: int | None = None,
        inference_mode: str = "stream",
        context_cfg_lambda: float = 0.1,
        tactile_cfg_lambda: float = 1.5,
        cache_delay: int = 1,
        ema: float = 0.0,
    ) -> None:
        _validate_tactile_mode(runner, inference_mode)
        _validate_streaming_options(runner, inference_mode, cache_delay, streaming_window_size)
        _validate_ema(runner, ema)
        if tactile_cfg_lambda < 0 or not np.isfinite(tactile_cfg_lambda):
            raise ValueError("tactile_cfg_lambda must be finite and non-negative")
        self.runner = runner
        self.host = host
        self.port = port
        self.queue_size = queue_size
        self.streaming_horizon = streaming_horizon
        self.streaming_watermark = streaming_watermark
        self.streaming_window_size = streaming_window_size
        self.inference_mode = inference_mode
        self.context_cfg_lambda = context_cfg_lambda
        self.tactile_cfg_lambda = tactile_cfg_lambda
        self.cache_delay = cache_delay
        self.ema = ema
        self._active_sessions: set[str] = set()
        self._connections: dict[asyncio.StreamWriter, asyncio.Task[Any]] = {}

    async def serve(self) -> None:
        server = await asyncio.start_server(self._connection, self.host, self.port)
        sockets = ", ".join(str(sock.getsockname()) for sock in server.sockets or ())
        logger.info("Runtime server listening on %s", sockets)
        # Keep a direct terminal signal after the socket bind. This remains
        # visible even when a caller's logging configuration filters INFO logs.
        print(f"Runtime server ready on {sockets}; workers initialized", flush=True)
        try:
            await asyncio.Event().wait()
        finally:
            server.close()
            connections = list(self._connections.items())
            for writer, _ in connections:
                writer.close()
            await asyncio.gather(*(task for _, task in connections), return_exceptions=True)
            await server.wait_closed()
            close_runner = getattr(self.runner, "close", None)
            if callable(close_runner):
                await asyncio.to_thread(close_runner)

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connection = asyncio.current_task()
        assert connection is not None
        self._connections[writer] = connection
        session_id: str | None = None
        session: RuntimeSession | None = None
        request: Envelope | None = None
        last_sequence = -1
        try:
            while True:
                request = await read_message(reader)
                if request.body.get("protocol_version") != PROTOCOL_VERSION:
                    raise ValueError("Unsupported Runtime protocol version")
                if session_id is None:
                    if request.session_id in self._active_sessions:
                        await write_message(
                            writer,
                            request.error(ErrorCode.BUSY, "Runtime session already has an active client"),
                        )
                        return
                    session_id = request.session_id
                    self._active_sessions.add(session_id)
                    runner = await asyncio.to_thread(self.runner.for_session, session_id)
                    session = RuntimeSession(
                        runner,
                        self.queue_size,
                        streaming_horizon=self.streaming_horizon,
                        streaming_watermark=self.streaming_watermark,
                        streaming_window_size=self.streaming_window_size,
                        inference_mode=self.inference_mode,
                        context_cfg_lambda=self.context_cfg_lambda,
                        tactile_cfg_lambda=self.tactile_cfg_lambda,
                        cache_delay=self.cache_delay,
                        ema=self.ema,
                    )
                elif request.session_id != session_id:
                    raise ValueError("Runtime session ID changed on an active connection")
                assert session is not None
                if request.message_type is MessageType.CONTROL:
                    op = request.body.get("op")
                    if op == "reset":
                        await asyncio.to_thread(session.reset)
                        last_sequence = -1
                        await write_message(writer, request.reply(MessageType.ACK, {"op": "reset"}))
                    elif op == "ack":
                        session.acknowledge(request.body.get("action_id"))
                        await write_message(writer, request.reply(MessageType.ACK, {"op": "ack"}))
                    else:
                        raise ValueError(f"Unknown Runtime control operation: {op!r}")
                    continue
                if request.message_type is not MessageType.OBSERVATION or request.body.get("op") != "observe":
                    raise ValueError("Runtime expects observation or control messages")
                features = request.body.get("features")
                task = request.body.get("task", "")
                sequence = request.body.get("sequence")
                if not isinstance(features, dict) or not isinstance(task, str) or type(sequence) is not int:
                    raise ValueError("Malformed Runtime observation")
                if sequence < last_sequence or (sequence == last_sequence and session.pending is None):
                    raise ValueError("Observation sequence must increase monotonically")
                last_sequence = max(last_sequence, sequence)
                result = await asyncio.to_thread(session.infer, features, task, sequence)
                await write_message(writer, request.reply(MessageType.ACTION, result))
        except (asyncio.IncompleteReadError, ConnectionError):
            logger.info("Runtime client disconnected")
        except Exception as exc:
            logger.exception("Runtime session failed")
            try:
                if request is not None:
                    await write_message(writer, request.error(ErrorCode.EXECUTION, str(exc)[:2048]))
            except Exception:
                pass
        finally:
            try:
                if session is not None:
                    await asyncio.to_thread(session.close)
                    release = getattr(session.runner, "release", None)
                    if callable(release):
                        await asyncio.to_thread(release)
            except Exception:
                logger.exception("Runtime session cleanup failed for %s", session_id)
            finally:
                if session_id is not None:
                    self._active_sessions.discard(session_id)
                self._connections.pop(writer)
                writer.close()
                with suppress(ConnectionError):
                    await writer.wait_closed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a LeRobot policy behind a server-owned Runtime queue")
    parser.add_argument("--checkpoint", required=True, help="Local checkpoint directory or Hub repository")
    parser.add_argument("--device", default="cuda", help="Torch device used to load the policy")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--runtime-queue-size", type=int, default=64)
    parser.add_argument(
        "--mode",
        choices=("local", "process"),
        default="local",
        help="Run the policy in this process or split VLM/FM across worker processes.",
    )
    parser.add_argument("--vlm-device", default=None, help="Torch device for the VLM worker in process mode.")
    parser.add_argument("--fm-device", default=None, help="Torch device for the FM worker in process mode.")
    parser.add_argument(
        "--streaming-horizon",
        type=int,
        default=None,
        help="Horizon used to schedule VLM prefix refresh; defaults to policy.chunk_size.",
    )
    parser.add_argument(
        "--streaming-watermark",
        type=int,
        default=None,
        help="Refresh the VLM prefix after horizon-watermark actions; defaults to horizon-policy.streaming_chunk_size.",
    )
    parser.add_argument(
        "--streaming-window-size",
        type=int,
        default=None,
        help="Actions executed and positions shifted per stream-head FM step (1 to streaming_chunk_size, default 1).",
    )
    parser.add_argument(
        "--inference-mode",
        choices=(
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
        ),
        default="stream",
        help="Runtime action integration mode; diffusion forces ordinary full-chunk inference.",
    )
    parser.add_argument(
        "--cache-delay",
        type=int,
        default=1,
        help="Age of the same action token's cached vector field in control steps for stream-head-cache.",
    )
    parser.add_argument(
        "--ema",
        type=float,
        default=0.0,
        help="SmolVLA vector-field EMA decay in [0, 1). Defaults to 0 (disabled).",
    )
    parser.add_argument(
        "--context-cfg-lambda",
        type=float,
        default=0.1,
        help="Guidance strength for stream-head-context-cfg; stream-head-mean derives 1/chunk_size.",
    )
    parser.add_argument(
        "--tactile-cfg-lambda",
        type=float,
        default=1.5,
        help="Guidance strength for tactile stream-head modes; defaults to 1.5.",
    )
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument(
        "--exp-random-tactile",
        action="store_true",
        help="Experiment: replace normalized tactile inputs with N(0,1) samples before FM encoding.",
    )
    args = parser.parse_args()
    if not 0.0 <= args.ema < 1.0:
        parser.error("--ema must be in [0, 1)")
    logging.basicConfig(
        level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s"
    )
    device = _resolve_device(args.device)
    if args.mode == "process":
        from lerobot.runtime_workers import ProcessStreamingRunner

        runner = ProcessStreamingRunner(
            args.checkpoint,
            args.vlm_device or device,
            args.fm_device or device,
            exp_random_tactile=args.exp_random_tactile,
        )
    else:
        runner = load_runtime_runner(args.checkpoint, device, exp_random_tactile=args.exp_random_tactile)
    asyncio.run(
        RuntimeServer(
            runner,
            args.host,
            args.port,
            args.runtime_queue_size,
            streaming_horizon=args.streaming_horizon,
            streaming_watermark=args.streaming_watermark,
            streaming_window_size=args.streaming_window_size,
            inference_mode=args.inference_mode,
            context_cfg_lambda=args.context_cfg_lambda,
            tactile_cfg_lambda=args.tactile_cfg_lambda,
            cache_delay=args.cache_delay,
            ema=args.ema,
        ).serve()
    )


if __name__ == "__main__":
    main()
