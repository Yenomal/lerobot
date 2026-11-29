import pytest
import torch

from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
from tests.policies.smolvla import test_delay_adarms

make_model = test_delay_adarms.make_model


@pytest.mark.parametrize(
    ("scope", "receivers"),
    [("ca0", [4]), ("first_chunk", [4, 5]), ("all_actions", [4, 5, 6, 7])],
)
@pytest.mark.parametrize("self_attention", [False, True])
def test_tactile_kv_training_and_cached_attention(make_model, monkeypatch, scope, receivers, self_attention):
    model = make_model(
        enabled=False,
        delay_token=True,
        sincos=True,
        use_fm_tactile_kv_cache=True,
        use_fm_tactile_kv_self_attention=self_attention,
        fm_tactile_kv_scope=scope,
        fm_tactile_token_history_length=10,
        use_tactile_tcn=True,
        use_tactile_finger_tokens=True,
        modality_count_bias=True,
    )
    assert model.config.tactile_observation_delta_indices == list(range(-9, 1))
    expert = model.vlm_with_expert
    expected_layer_ids = {0, 1} if self_attention else {1}
    assert hasattr(expert.lm_expert.layers[0], "tactile_kv_k") == self_attention
    tactile = {
        f"observation.tactile.{side}_marker": torch.randn(1, 10, 2, 3, 2) for side in ("left", "right")
    }
    lang = torch.tensor([[1, 2, 0]])
    prefix = ([], [], lang, lang != 0, torch.randn(1, model.config.state_dim))
    actions = torch.randn(1, 4, model.config.action_dim)
    noise = torch.randn_like(actions)
    time = torch.tensor([0.3])
    x_t = time * noise + (1 - time) * actions
    delay = {"observation_delay_tokens": torch.tensor([1])}

    calls = []
    original_project = expert.project_tactile_kv

    def project(tokens, *, cross_position_ids, self_position_ids):
        calls.append((cross_position_ids.clone(), self_position_ids.clone()))
        return original_project(
            tokens, cross_position_ids=cross_position_ids, self_position_ids=self_position_ids
        )

    monkeypatch.setattr(expert, "project_tactile_kv", project)
    attention = expert.get_attention_interface()
    cross_masks, self_masks = [], []
    prefix_width, delay_width, tactile_width = 4, 4, 4
    suffix_width = delay_width + 4 + int(scope == "ca0")

    def capture(mask, batch_size, head_dim, queries, keys, values, bias):
        if keys.shape[1] == prefix_width + tactile_width and queries.shape[1] == suffix_width:
            cross_masks.append(mask[0, :, -tactile_width:].clone())
        if keys.shape[1] == prefix_width + suffix_width + tactile_width:
            tactile_start = prefix_width + delay_width
            tactile_columns = slice(tactile_start, tactile_start + tactile_width)
            assert not mask[0, :-suffix_width, tactile_columns].any()
            assert mask[0, -4:, 0].all()  # Actions still read valid VLM keys.
            assert not mask[0, -4:, 2].any()
            self_masks.append(mask[0, -suffix_width:, tactile_columns].clone())
            torch.testing.assert_close(
                bias[0, -suffix_width:, tactile_columns][mask[0, -suffix_width:, tactile_columns]],
                bias.new_full((len(receivers) * tactile_width,), -torch.log(torch.tensor(5.0)).item()),
            )
        return attention(mask, batch_size, head_dim, queries, keys, values, bias)

    monkeypatch.setattr(expert, "get_attention_interface", lambda: capture)
    cross_positions = torch.tensor([[-1, -1, 4, 4]])
    self_positions = torch.tensor([[2, 2, 7, 7]])
    model.train()
    losses = model(*prefix, actions, noise=noise, time=time, tactile_batch=tactile, **delay)
    losses.mean().backward()
    for layer_idx in expected_layer_ids:
        layer = expert.lm_expert.layers[layer_idx]
        for projection in (layer.tactile_kv_k, layer.tactile_kv_v):
            assert torch.count_nonzero(projection.weight.grad)
    assert torch.count_nonzero(model.tactile_encoder[0].weight.grad)

    model.eval()
    with torch.no_grad():
        prefix_cache = model.encode_prefix(*prefix, **delay)
        kv = prefix_cache["past_key_values"]
        lengths = [layer.get_seq_length() for layer in kv.layers]
        embedding = model._encode_tactile(tactile)
        local_cache = {}
        outputs = []
        for _ in range(2):
            outputs.append(
                model.denoise_step(
                    prefix_cache["prefix_pad_masks"],
                    kv,
                    x_t,
                    time,
                    tactile_embedding=embedding,
                    tactile_kv_cache=local_cache,
                    return_tactile_copy=scope == "ca0",
                    **delay,
                )
            )
        assert [layer.get_seq_length() for layer in kv.layers] == lengths
        assert set(local_cache) == expected_layer_ids
        for layer_idx, (keys, values) in local_cache.items():
            layer = expert.lm_expert.layers[layer_idx]
            positions = self_positions if layer_idx == 0 else cross_positions
            torch.testing.assert_close(
                keys, apply_rope(layer.tactile_kv_k(embedding).view_as(keys), positions)
            )
            torch.testing.assert_close(values, layer.tactile_kv_v(embedding).view_as(values))

    torch.testing.assert_close(outputs[0], outputs[1])
    assert len(calls) == 2
    for observed_cross, observed_self in calls:
        torch.testing.assert_close(observed_cross, cross_positions)
        torch.testing.assert_close(observed_self, self_positions)
    assert len(cross_masks) == 3
    assert len(self_masks) == (3 if self_attention else 0)
    for mask in cross_masks + self_masks:
        assert torch.where(mask[:, 0])[0].tolist() == receivers
        assert torch.equal(mask, mask[:, :1].expand_as(mask))
    raw, copy = outputs[0] if scope == "ca0" else (outputs[0], None)
    expected_losses = (noise - actions - raw).square()
    if copy is not None:
        expected_losses[:, 0] = (expected_losses[:, 0] + (noise[:, 0] - actions[:, 0] - copy).square()) / 2
    torch.testing.assert_close(losses, expected_losses)


def test_action_sampling_reuses_tactile_kv_and_refreshes_on_new_observation(make_model, monkeypatch):
    model = make_model(
        enabled=False,
        use_fm_tactile_kv_cache=True,
        use_fm_tactile_kv_self_attention=True,
        fm_tactile_token_history_length=3,
        num_steps=3,
    ).eval()
    expert = model.vlm_with_expert
    observations = []
    original_project = expert.project_tactile_kv

    def project(tokens, *, cross_position_ids, self_position_ids):
        torch.testing.assert_close(cross_position_ids, torch.tensor([[-2, -1, 0]]))
        torch.testing.assert_close(self_position_ids, torch.tensor([[1, 2, 3]]))
        observations.append(tokens.clone())
        return original_project(
            tokens, cross_position_ids=cross_position_ids, self_position_ids=self_position_ids
        )

    monkeypatch.setattr(expert, "project_tactile_kv", project)
    tactile = {f"observation.tactile.{side}_marker": torch.randn(1, 3, 2, 3, 2) for side in ("left", "right")}
    lang = torch.tensor([[1, 2]])
    with torch.no_grad():
        prefix = model.encode_prefix([], [], lang, lang != 0, torch.randn(1, model.config.state_dim))
        for observation in (tactile, {key: value + 1 for key, value in tactile.items()}):
            actions = model.sample_actions_from_prefix(
                prefix, inference_mode="stream-head-tactile-cfg", tactile_batch=observation
            )
            assert actions.shape == (1, 4, model.config.action_dim)

    assert len(observations) == 2
    assert not torch.equal(*observations)


@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize("encoder", ["patch", "global_mlp", "transformer"])
def test_fm_tactile_patch_layout_positions_and_cached_inference(make_model, monkeypatch, serial, encoder):
    global_token = encoder == "global_mlp"
    transformer = encoder == "transformer"
    transformer_layers = 2 if serial else 1
    model = make_model(
        enabled=False,
        use_fm_tactile_kv_cache=True,
        use_fm_tactile_kv_self_attention=not serial,
        use_fm_tactile_serial_attention=serial,
        fm_tactile_kv_scope="all_actions",
        tactile_normalization="image_size",
        use_tactile_mirror=True,
        use_tactile_current_only=True,
        use_fm_tactile_patch_tokens=True,
        use_fm_tactile_global_token=global_token,
        use_fm_tactile_transformer=transformer,
        fm_tactile_transformer_num_layers=transformer_layers,
        fm_tactile_token_history_length=2,
    )
    grid = torch.arange(252).reshape(1, 2, 7, 9, 2).float() / 256
    right = (grid / 2).flip(3)
    right[..., 0] = 1 - right[..., 0]
    tactile = {
        f"observation.tactile.{side}_marker": torch.stack(
            (torch.zeros_like(markers), markers), dim=2
        ).flatten(3, 4)
        for side, markers in (("left", grid), ("right", right))
    }
    aligned = torch.cat((grid, grid / 2), dim=-1)
    windows = [(0, 0), (0, 3), (0, 6), (3, 0), (3, 3), (3, 6)]
    expected_patches = torch.stack(
        [aligned[:, :, r : r + 4, c : c + 3].reshape(1, 2, 48) for r, c in windows], dim=2
    )
    assert model.tactile_encoder[0].in_features == 48
    encoded = model._encode_tactile(tactile)
    width = model.vlm_with_expert.expert_hidden_size
    frame_size = 7 if global_token or transformer else 6
    token_count = 2 * frame_size
    assert encoded.shape == (1, token_count, width)
    expected = model.tactile_encoder(expected_patches) + model.tactile_patch_position_embedding.weight
    if global_token:
        assert model.tactile_global_encoder[0].in_features == 252
        global_input = torch.cat((grid.flatten(2), (grid / 2).flatten(2)), dim=-1)
        expected_global = model.tactile_global_encoder(global_input)
        expected = torch.cat((expected_global.unsqueeze(2), expected), dim=2)
    expert = model.vlm_with_expert
    if transformer:
        assert len(expert.tactile_transformer_layers) == transformer_layers
        cls = model.tactile_cls_token.weight.expand(1, 2, 1, width)
        expected = torch.cat((cls, expected), dim=2)
        expected = expert.fuse_tactile_tokens(expected.flatten(0, 1)).reshape_as(expected)
        changed = {key: value.clone() for key, value in tactile.items()}
        changed["observation.tactile.left_marker"][:, 1, 1, -1] += 0.2
        updated = model._encode_tactile(changed)
        torch.testing.assert_close(updated[:, :frame_size], encoded[:, :frame_size])
        # CLS must read the last patch of its own frame through bidirectional attention.
        assert not torch.allclose(updated[:, frame_size], encoded[:, frame_size])
    torch.testing.assert_close(encoded, expected.flatten(1, 2))

    project_kv = expert.project_tactile_kv
    projections = []

    def project(tokens, *, cross_position_ids, self_position_ids):
        offsets = torch.tensor([[-1] * frame_size + [0] * frame_size])
        torch.testing.assert_close(cross_position_ids - cross_position_ids[:, -1:], offsets)
        torch.testing.assert_close(self_position_ids - self_position_ids[:, -1:], offsets)
        assert tokens.shape == (1, token_count, width)
        projections.append(tokens)
        return project_kv(tokens, cross_position_ids=cross_position_ids, self_position_ids=self_position_ids)

    monkeypatch.setattr(expert, "project_tactile_kv", project)
    lang = torch.tensor([[1, 2]])
    inputs = ([], [], lang, lang.bool(), torch.randn(1, model.config.state_dim))
    actions = torch.randn(1, 4, model.config.action_dim)
    noise = torch.randn_like(actions)
    timestep = torch.tensor([0.5])

    if serial:
        # Both a self-attention layer and a cross-attention layer use serial tactile K/V.
        layers = expert.lm_expert.layers
        assert all(torch.count_nonzero(layer.tactile_serial_o.weight) == 0 for layer in layers)
        assert all(
            layer.tactile_serial_q.out_features == layer.self_attn.q_proj.out_features for layer in layers
        )
        attention = expert.get_attention_interface()
        key_counts = []

        def observe(mask, batch_size, head_dim, queries, keys, values, bias):
            key_counts.append(keys.shape[1])
            if keys.shape[1] == token_count:
                assert mask.all()
                assert bias is None
            return attention(mask, batch_size, head_dim, queries, keys, values, bias)

        with monkeypatch.context() as context, torch.no_grad():
            context.setattr(expert, "get_attention_interface", lambda: observe)
            initial = model(*inputs, actions, noise=noise, time=timestep, tactile_batch=tactile)
            assert key_counts == [7, token_count, 3, 3, token_count]
            model.config.use_fm_tactile_kv_cache = False
            try:
                text_only = model(*inputs, actions, noise=noise, time=timestep)
            finally:
                model.config.use_fm_tactile_kv_cache = True
            torch.testing.assert_close(initial, text_only, rtol=0, atol=0)
            # Activate the residual to exercise gradient flow through Q and tactile K/V.
            for layer in layers:
                torch.nn.init.normal_(layer.tactile_serial_o.weight, std=0.1)
        projections.clear()

    losses = model(*inputs, actions, noise=noise, time=timestep, tactile_batch=tactile)
    losses.mean().backward()
    assert model.tactile_patch_position_embedding.weight.grad.abs().sum(dim=-1).gt(0).all()
    if global_token:
        assert torch.count_nonzero(model.tactile_global_encoder[0].weight.grad)
    if transformer:
        assert torch.count_nonzero(model.tactile_cls_token.weight.grad)
        for layer in expert.tactile_transformer_layers:
            assert torch.count_nonzero(layer.self_attn.q_proj.weight.grad)
            assert torch.count_nonzero(layer.mlp.down_proj.weight.grad)
    if serial:
        for layer in expert.lm_expert.layers:
            assert torch.count_nonzero(layer.tactile_serial_q.weight.grad)
            assert torch.count_nonzero(layer.tactile_serial_o.weight.grad)

    model.eval()
    with torch.no_grad():
        prefix = model.encode_prefix(*inputs)
        cache = {}
        for _ in range(2):
            velocity = model.denoise_step(
                prefix["prefix_pad_masks"],
                prefix["past_key_values"],
                0.5 * (actions + noise),
                timestep,
                tactile_batch=tactile,
                tactile_kv_cache=cache,
                apply_head_guidance=False,
            )
            torch.testing.assert_close(losses, (velocity - (noise - actions)).square())
    assert len(projections) == 2
    assert len(cache) == 2 and all(keys.shape[1] == token_count for keys, _ in cache.values())


@pytest.mark.parametrize(
    ("route", "cls_attention", "all_layers", "kv_counts"),
    [
        ("token", "bidirectional", False, (12, 12)),
        ("token", "bidirectional", True, (12, 12)),
        ("cross_attention", "bidirectional", False, (12, 14)),
        ("cross_attention", "bidirectional", True, (14, 14)),
        ("adaln", "bidirectional", False, (12, 12)),
        ("cross_attention", "cls_reads_patches", False, (12, 14)),
    ],
)
def test_tactile_cls_routes_match_training_and_cached_denoising(
    make_model, monkeypatch, route, cls_attention, all_layers, kv_counts
):
    torch.manual_seed(11)
    live_cls_cross_attention = route == "token" and all_layers
    model = make_model(
        enabled=False,
        tactile_adarms=route == "adaln",
        tactile_adarms_target="all_actions",
        use_noise_adarms=True,
        use_fm_tactile_kv_cache=True,
        use_fm_tactile_kv_self_attention=True,
        tactile_cross_attention=live_cls_cross_attention,
        use_fm_tactile_cls_kv_self_attention=route == "cross_attention" and all_layers,
        fm_tactile_kv_scope="all_actions",
        tactile_normalization="image_size",
        use_tactile_mirror=True,
        use_tactile_current_only=True,
        use_fm_tactile_patch_tokens=True,
        use_fm_tactile_transformer=True,
        fm_tactile_token_history_length=2,
        fm_tactile_cls_injection=route,
        fm_tactile_cls_attention=cls_attention,
    )
    expert = model.vlm_with_expert
    width = expert.expert_hidden_size
    # Simulate the learned FM gates so the action loss reaches the tactile encoder.
    with torch.no_grad():
        for layer in expert.lm_expert.layers:
            layer.noise_adarms["attention"].projection.bias[2 * width :].fill_(0.2)
    tactile = {f"observation.tactile.{side}_marker": torch.rand(1, 2, 2, 63, 2) for side in ("left", "right")}
    if cls_attention == "cls_reads_patches":
        tokens = torch.randn(1, 7, width)
        changed_cls = tokens.clone()
        changed_cls[:, 0] = torch.randn(1, width)
        original, changed = (expert.fuse_tactile_tokens(value) for value in (tokens, changed_cls))
        torch.testing.assert_close(original[:, 1:], changed[:, 1:], rtol=0, atol=0)
        changed_patch = tokens.clone()
        changed_patch[:, -1] = torch.randn(1, width)
        updated = expert.fuse_tactile_tokens(changed_patch)
        assert not torch.allclose(original[:, 0], updated[:, 0])
        assert not torch.allclose(original[:, 1], updated[:, 1])

    calls = []
    original_forward = expert.forward

    def capture(**kwargs):
        if kwargs["inputs_embeds"][1] is not None:
            calls.append(kwargs)
        return original_forward(**kwargs)

    monkeypatch.setattr(expert, "forward", capture)
    lang = torch.tensor([[1, 2]])
    inputs = ([], [], lang, lang.bool(), torch.randn(1, model.config.state_dim))
    actions = torch.randn(1, 4, model.config.action_dim)
    noise = torch.randn_like(actions)
    timestep = torch.tensor([0.5])
    losses = model(*inputs, actions, noise=noise, time=timestep, tactile_batch=tactile)
    losses.mean().backward()
    assert torch.count_nonzero(model.tactile_cls_token.weight.grad)
    if live_cls_cross_attention:
        cross_layer = expert.lm_expert.layers[1]
        assert torch.count_nonzero(cross_layer.tactile_cross_k.weight.grad)
        assert torch.count_nonzero(cross_layer.tactile_cross_v.weight.grad)
    if route == "adaln":
        assert model.tactile_adarms[0].in_features == 2 * width
        assert torch.count_nonzero(
            expert.lm_expert.layers[0].tactile_adaln_zero["attention"].projection.weight.grad
        )

    model.eval()
    with torch.no_grad():
        prefix = model.encode_prefix(*inputs)
        cache = {}
        velocity = model.denoise_step(
            prefix["prefix_pad_masks"],
            prefix["past_key_values"],
            0.5 * (actions + noise),
            timestep,
            tactile_embedding=model._encode_tactile(tactile),
            tactile_kv_cache=cache,
            apply_head_guidance=False,
        )
        torch.testing.assert_close(losses, (velocity - (noise - actions)).square())

    assert tuple(k.shape[1] for k, _ in cache.values()) == kv_counts
    for call in calls:
        suffix = call["inputs_embeds"][1]
        assert suffix.shape[1] == (6 if route == "token" else 4)
        assert (call["tactile_condition"] is not None) == (route == "adaln")
        torch.testing.assert_close(call["position_ids"][0, -4:], torch.arange(3, 7))
        if route == "token":
            assert call["attention_mask"][:, -4:, 3:5].all()
