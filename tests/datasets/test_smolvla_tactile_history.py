"""Tactile history is loaded independently of camera/state observation delay."""

from types import SimpleNamespace

import pytest

from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("tcn", [False, True])
@pytest.mark.parametrize("predict", [False, True])
@pytest.mark.parametrize("fm_stride", [1, 5])
def test_tactile_delta_indices_match_configured_length_in_both_modes(tcn, predict, fm_stride):
    config = SmolVLAConfig(
        use_tactile=True,
        use_fm_tactile_token=True,
        use_fm_tactile_summary_token=predict,
        use_fm_tactile_summary_aux_loss=predict,
        fm_tactile_summary_aux_weight=float(predict),
        use_tactile_tcn=tcn,
        tactile_token_history_length=10,
        fm_tactile_token_history_stride=fm_stride,
        n_obs_steps=1,
    )
    metadata = SimpleNamespace(
        fps=30,
        features={
            "observation.state": {},
            "observation.images.head": {},
            "observation.markers.left": {},
            "observation.tactile.right_marker": {},
            "action": {},
        },
    )
    timestamps = resolve_delta_timestamps(
        config, metadata, {"observation.markers.left": "observation.tactile.left_marker"}
    )
    assert timestamps["observation.state"] == timestamps["observation.images.head"] == [0.0]
    expected = [i * fm_stride / 30 for i in range(-9, 1)]
    if predict:
        expected.extend(i / 30 for i in (5, 10, 15))
    assert (
        timestamps["observation.markers.left"] == timestamps["observation.tactile.right_marker"] == expected
    )


@pytest.mark.parametrize("fm,vlm", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("fm_length,vlm_length", [(2, 7), (12, 2)])
@pytest.mark.parametrize("delay_unit", ["tokens", "chunks"])
@pytest.mark.parametrize("fm_stride", [1, 5])
def test_separate_history_window_covers_enabled_branches_and_vlm_delay(
    fm, vlm, fm_length, vlm_length, delay_unit, fm_stride
):
    config = SmolVLAConfig(
        use_tactile=True,
        use_fm_tactile_token=fm,
        use_vlm_tactile_token=vlm,
        fm_tactile_token_history_length=fm_length,
        fm_tactile_token_history_stride=fm_stride,
        vlm_tactile_token_history_length=vlm_length,
        streaming=True,
        observation_delay_max_tokens=3 if delay_unit == "tokens" else 0,
        observation_delay_max_chunks=2 if delay_unit == "chunks" else 0,
    )
    delay = 3 if delay_unit == "tokens" else 2 * config.streaming_chunk_size
    fm_offsets = {i * fm_stride for i in range(1 - fm_length, 1)} if fm else {0}
    vlm_offsets = set(range(1 - vlm_length - delay, 1)) if vlm else {0}
    metadata = SimpleNamespace(
        fps=30, features={"observation.tactile.left_marker": {}, "observation.state": {}}
    )
    timestamps = resolve_delta_timestamps(config, metadata)
    assert timestamps["observation.tactile.left_marker"] == [i / 30 for i in sorted(fm_offsets | vlm_offsets)]
    assert timestamps["observation.state"] == [0.0]
