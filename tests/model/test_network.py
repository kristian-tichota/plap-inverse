import math

import torch
from torch import nn

from plap_inverse import data, evaluate
from plap_inverse.model import (AXES, FIELD, LEGACY, LOGIT_LIMIT, MULTIPLIER, SHARED_AXES, SHARED_BINS, SPREAD, Block,
                                HeadNorm, Network, Product, cdf, deviations, fault_losses, growth, grown, log_density,
                                packing, quality_losses, quantiles, shared_losses, slot_values, soft_targets)


def test_median_of_a_soft_target_recovers_the_value():
    for axis in [*AXES.values(), *LEGACY.values(), FIELD, SPREAD, *SHARED_AXES.values(), MULTIPLIER]:
        y = axis.unwarp(torch.linspace(*axis.span, 9)[1:-1])
        median = quantiles(soft_targets(y, axis).clamp_min(1e-30).log(), axis)[:, 1]
        width = axis.unwarp(axis.warp(y) + axis.width) - y
        assert ((median - y).abs() <= 0.05 * width).all()


def test_fine_h_bins_resolve_a_thousandth_of_a_decade():
    axis = AXES["h"]
    y = torch.tensor([0.0, 0.003, 0.05])
    assert (axis.unwarp(axis.warp(y) + axis.width) - y < 2e-4 + 0.035 * y).all()


def test_histogram_density_integrates_to_one_and_matches_the_cdf():
    torch.manual_seed(1)
    for axis in (AXES["h"], FIELD):
        logits = torch.randn(axis.bins)
        y = axis.unwarp(torch.linspace(*axis.span, 200_001, dtype=torch.float64)).float()
        density = log_density(logits.expand(len(y), -1), axis, y).exp()
        assert abs(float(torch.trapezoid(density, y)) - 1) < 3e-3
        q = quantiles(logits[None], axis, (0.1, 0.5, 0.9))[0]
        assert torch.allclose(cdf(logits.expand(3, -1), axis, q), torch.tensor([0.1, 0.5, 0.9]), atol=1e-4)


def test_joint_samples_carry_their_teacher_forced_density():
    torch.manual_seed(2)
    net = Network(width=16, depth=1, heads=2, decoder=1).eval()
    x, v = torch.rand(2, 12), torch.rand(2, 12)
    mask = torch.ones(2, 12, dtype=torch.bool)
    memory = net.encode(x, v, mask, torch.ones(2))
    values, log_q = net.sample(memory, mask, 20, torch.Generator().manual_seed(3))
    again = net.log_q(memory.repeat_interleave(20, 0), mask.repeat_interleave(20, 0), values.flatten(0, 1))
    assert torch.allclose(again, log_q.flatten(), atol=1e-4) and torch.isfinite(log_q).all()
    given, log_given = net.sample(memory, mask, 5, torch.Generator().manual_seed(4), jumps=2)
    assert (given[..., 0] == 2).all() and torch.isfinite(given[..., 1:3]).all() and given[..., 3].isnan().all()


def test_noise_head_scores_the_local_noise_level_and_the_noise_type():
    torch.manual_seed(3)
    bank = data.make_bank(data.TRAIN, 2, 16, seed=5)
    batch = data.observe(bank, data.TRAIN, 6, torch.Generator().manual_seed(6))
    net = Network(width=16, depth=1, heads=2, decoder=1)
    out = net(batch["x"], batch["v"], batch["mask"], batch["scale"], time=batch["time"])
    assert out["sigma"].shape == (6, 64, SPREAD.bins) and out["kind"].shape == (6, len(data.CLASSES))
    parts = net.losses(out, batch["targets"])
    assert torch.isfinite(parts["sigma"]) and torch.isfinite(parts["kind"])
    joint = Network(width=16, depth=1, heads=2, head="joint")
    loaded = Network.load({"model": joint.state_dict(), "config": {"width": 16, "depth": 1, "heads": 2, "head": "joint"}})
    assert loaded.joint is not None and loaded.sigma is None and "sigma" not in loaded(batch["x"], batch["v"], batch["mask"], batch["scale"])


def test_legacy_checkpoints_load_with_their_own_bins():
    net = Network(width=16, depth=1, heads=2, head="legacy", normed=False)
    loaded = Network.load({"model": net.state_dict(), "config": {"width": 16, "depth": 1, "heads": 2}})
    assert loaded.joint is None and "noise" not in loaded.heads and loaded.axes["h"].bins == 448
    assert loaded.blocks.layers[0].self_attn.q_norm is None


def test_normalized_attention_ignores_the_scale_of_queries_and_keys():
    torch.manual_seed(3)
    net = Network(width=16, depth=1, heads=2, decoder=1).eval()
    x, v, mask = torch.rand(2, 12), torch.rand(2, 12), torch.ones(2, 12, dtype=torch.bool)
    before = net(x, v, mask, torch.ones(2))["field"]
    attention = net.blocks.layers[0].self_attn
    with torch.no_grad():
        attention.in_proj_weight[:32] *= 1e4
        attention.in_proj_bias[:32] *= 1e4
    assert torch.allclose(net(x, v, mask, torch.ones(2))["field"], before, atol=1e-4)
    batch = {"x": x, "v": v, "mask": mask, "scale": torch.ones(2)}
    assert set(evaluate.attention_peaks(net, batch)) == {"0", "max"} and evaluate.attention_peaks(net, batch)["max"] <= 8 ** 0.5 + 1e-4
    plain = Network(width=16, depth=1, heads=2, decoder=1, normed=False).eval()
    with torch.no_grad():
        plain.blocks.layers[0].self_attn.in_proj_weight[:32] *= 1e3
    assert evaluate.attention_peaks(plain, batch)["0"] > 1e3


def test_weak_noise_keeps_its_shape_through_bfloat16():
    torch.manual_seed(4)
    x, noise, mask = torch.rand(2, 64), torch.randn(2, 64), torch.ones(2, 64, dtype=torch.bool)
    (weak, low), (strong, high) = (deviations(x, 0.2 + 0.5 * x + s * noise, mask) for s in (1e-4, 1e-2))
    assert torch.allclose(weak.bfloat16().float(), strong.bfloat16().float(), atol=0.02)
    assert torch.allclose((high / low).log10(), torch.full((2,), 2.0), atol=0.01)


def test_checkpoints_without_the_deviation_or_reading_inputs_load_unchanged():
    torch.manual_seed(5)
    x = torch.tensor([[0.5, 0.5, 0.5, 0.2, 0.9, 0.0], [0.1, 0.4, 0.6, 0.8, 0.3, 0.7]])
    v = torch.tensor([[0.3, 0.3, 0.3, 0.6, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[True] * 5 + [False], [True] * 6])
    for added in ({"embed.0.weight": 2}, {"embed.0.weight": 37, "context.0.weight": 2},
                  {"embed.0.weight": 38, "context.0.weight": 3}):
        net = Network(width=16, depth=1, heads=2).eval()
        for name, count in added.items():
            net.get_parameter(name).data[:, -count:] = 0
        old = {name: value[:, :-added[name]] if name in added else value for name, value in net.state_dict().items()}
        loaded = Network.load({"model": old, "config": {"width": 16, "depth": 1, "heads": 2, "head": "noise"}})
        with torch.no_grad():
            a, b = net(x, v, mask, torch.ones(2), time=torch.zeros(2, 6, 3)), loaded(x, v, mask, torch.ones(2))
        assert all(torch.isfinite(a[key]).all() and torch.equal(a[key], b[key]) for key in a)


def test_a_checkpoint_without_fact_inputs_loads_unchanged_and_stated_facts_reach_the_context():
    torch.manual_seed(6)
    net = Network(width=16, depth=1, heads=2).eval()
    net.get_parameter("context.0.weight").data[:, -data.FACT_COLUMNS:] = 0
    old = {k: v[:, :-data.FACT_COLUMNS] if k == "context.0.weight" else v for k, v in net.state_dict().items()
           if not k.startswith("fact_")}
    loaded = Network.load({"model": old, "config": {"width": 16, "depth": 1, "heads": 2, "head": "noise"}})
    x, v = torch.rand(2, 8), torch.rand(2, 8)
    mask, facts = torch.ones(2, 8, dtype=torch.bool), torch.ones(2, data.FACT_COLUMNS)
    with torch.no_grad():
        a, b = net(x, v, mask, torch.ones(2)), loaded(x, v, mask, torch.ones(2), facts=facts)
        assert all(torch.equal(a[key], b[key]) for key in a)
        fresh = Network(width=16, depth=1, heads=2).eval()
        assert not torch.equal(fresh(x, v, mask, torch.ones(2))["t"], fresh(x, v, mask, torch.ones(2), facts=facts)["t"])
    fresh.zero_grad()
    fresh(x, v, mask, torch.ones(2), facts=facts)["t"].logsumexp(-1).sum().backward()
    assert fresh.fact_in.weight.grad.abs().sum() > 0 and fresh.fact_out.weight.grad.abs().sum() > 0
    fresh.zero_grad()
    fresh(x, v, mask, torch.ones(2), facts=facts)["field"].logsumexp(-1).sum().backward()
    assert fresh.fact_query.weight.grad.abs().sum() > 0
    assert [name for name, _ in fresh.named_parameters()][-2:] == ["fact_query.weight", "fact_query.bias"]
    without = {k: v for k, v in net.state_dict().items() if not k.startswith("fact_query")}
    again = Network.load({"model": without, "config": {"width": 16, "depth": 1, "heads": 2, "head": "noise"}})
    with torch.no_grad():
        c, d = net(x, v, mask, torch.ones(2), facts=facts), again(x, v, mask, torch.ones(2), facts=facts)
        assert all(torch.equal(c[key], d[key]) for key in a)
    stated = torch.zeros(2, data.FACT_COLUMNS)
    stated[:, data.VALUE_AT[-1]] = 1.0
    stated[:, data.VALUE_AT[-1] + 1] = torch.tensor([0.5, 0.501])
    waves = fresh.fact_features(stated)[:, data.FACT_COLUMNS:]
    assert waves.shape[1] == 6 * 14 and (waves[0] - waves[1]).abs().max() > 0.05


def test_deviations_and_medians_stay_within_each_reading():
    gen = torch.Generator().manual_seed(0)
    x, v = torch.rand(6, 40, generator=gen), torch.rand(6, 40, generator=gen)
    reading = torch.randint(0, 4, (6, 40), generator=gen)
    mask = torch.rand(6, 40, generator=gen) < 0.85
    shape, median = deviations(x, v, mask, reading)
    for b in range(6):
        logs = []
        for r in range(4):
            keep = mask[b] & (reading[b] == r)
            own, alone = deviations(x[b, keep][None], v[b, keep][None], torch.ones(1, int(keep.sum()), dtype=torch.bool))
            assert torch.allclose(own[0], shape[b, keep], atol=1e-6)
            logs += [math.log10(float(alone))] if keep.sum() >= 3 else []
        assert abs(10 ** (sum(logs) / len(logs)) / float(median[b]) - 1) < 1e-5


def test_range_guard_reads_the_latest_reading_and_counts_flags_by_the_truth():
    gen = torch.Generator().manual_seed(0)
    x, u = torch.rand(2, 12, generator=gen), torch.rand(2, 12, generator=gen) * torch.tensor([[0.01], [100.0]])
    reading = (torch.arange(12) % 3).expand(2, -1).float()
    time = torch.stack([reading, reading / 2, torch.zeros_like(x), torch.arange(12.0).expand(2, -1)], -1)
    one = evaluate.latest_reading(data.inputs(x, u, torch.ones_like(x, dtype=torch.bool), time))
    latest = reading == 0
    assert torch.equal(one["mask"], latest) and torch.allclose(one["scale"], torch.where(latest, u, 0).amax(1))
    assert torch.allclose(one["v"] * one["scale"][:, None], torch.where(latest, u, 0.0))
    field = torch.full((4, data.QUERIES), 5.0)
    field[1, 0], field[3, -1] = 2.1, 13.0
    batch = {"scale": torch.ones(4), "targets": {"h": torch.tensor([3.0, 0.0, 0.0, 0.0]), "field": field,
                                                 "front": torch.tensor([0.5, 0.5, 0.5, 0.5])}}
    scores = {"h": torch.tensor([0.99, 0.1, 0.1, 0.1]), "p": torch.tensor([0.1, 0.1, 0.1, 0.9])}
    shares = evaluate.range_metrics(scores, {"h": 0.95, "p": 0.8}, batch)
    assert shares == {"h": 0.25, "p": 0.25, "alarm": 0.5, "found": 0.5}
    limits = evaluate.range_limits({"h": torch.linspace(0, 1, 1001), "p": torch.zeros(1001)})
    assert abs(limits["h"] - 0.995) < 1e-6 and limits["p"] == 0.5


def test_output_ignores_padding_and_point_order():
    torch.manual_seed(0)
    net = Network(width=32, depth=1, heads=4, decoder=1).eval()
    x, v = torch.rand(1, 10), torch.rand(1, 10)
    x[0, 1] = x[0, 0]
    mask = torch.arange(10)[None] < 6
    scale = torch.ones(1)
    order = torch.tensor([[5, 2, 0, 4, 1, 3, 9, 8, 7, 6]])
    other = torch.where(mask, v, 7.0)
    with torch.no_grad():
        a = net(x, v, mask, scale)
        b = net(x.gather(1, order), other.gather(1, order), mask, scale)
    for key in a:
        assert torch.allclose(a[key], b[key], atol=1e-5)


def test_product_gradients_match_a_plain_linear_for_both_weight_layouts():
    torch.manual_seed(0)
    for rows, cols, count in ((8, 3, 5), (3, 8, 5), (3, 8, 4096)):
        x = torch.randn(count, cols, dtype=torch.float64, requires_grad=True)
        w = torch.randn(rows, cols, dtype=torch.float64, requires_grad=True)
        g = torch.randn(count, rows, dtype=torch.float64)
        want = torch.autograd.grad(x @ w.t(), (x, w), g)
        got = torch.autograd.grad(Product.apply(x, w), (x, w), g)
        assert all(torch.allclose(a, b) for a, b in zip(got, want))


def test_packed_encoding_matches_the_padded_encoding():
    torch.manual_seed(0)
    net = Network(16, 2, 2, head="physics").eval()
    x, v = torch.rand(3, 10), torch.randn(3, 10)
    mask = torch.arange(10)[None] < torch.tensor([[4], [10], [7]])
    mask[2, 1] = False
    keep = torch.cat([torch.ones(3, 1, dtype=torch.bool), mask], 1)
    with torch.no_grad():
        plain = net.encode(x, v, mask, torch.ones(3))
        packed = net.encode(x, v, mask, torch.ones(3), pack=packing(mask, int(keep.sum()) + 2))
    assert torch.allclose(plain[keep], packed[keep], atol=1e-5)


def test_blocks_match_torch_transformer_layers():
    torch.manual_seed(0)
    options = dict(dropout=0.0, activation="gelu", batch_first=True, norm_first=True, dtype=torch.float64)
    x, q = torch.randn(3, 7, 32, dtype=torch.float64), torch.randn(3, 5, 32, dtype=torch.float64)
    keep = torch.arange(7)[None] < torch.tensor([[7], [4], [1]])
    encoder, decoder = nn.TransformerEncoderLayer(32, 4, 128, **options), nn.TransformerDecoderLayer(32, 4, 128, **options)
    block, cross = Block(32, 4).double(), Block(32, 4, cross=True).double()
    assert [name for name, _ in block.named_parameters()] == [name for name, _ in encoder.named_parameters()]
    assert [name for name, _ in cross.named_parameters()] == [name for name, _ in decoder.named_parameters()]
    block.load_state_dict(encoder.state_dict())
    cross.load_state_dict(decoder.state_dict())
    assert torch.allclose(encoder(x, src_key_padding_mask=~keep)[keep], block(x, keep)[keep])
    assert torch.allclose(decoder(q, x, memory_key_padding_mask=~keep), cross(q, memory=x, memory_keep=keep))


def test_fault_outputs_belong_to_sensors_and_their_losses_train():
    torch.manual_seed(4)
    bank = data.make_bank(data.TRAIN, 4, 16, seed=7)
    batch = data.observe(bank, data.TESTS["faults"], 8, torch.Generator().manual_seed(8), torch.arange(8) % bank.h.shape[0])
    net = Network(width=16, depth=1, heads=2, decoder=1, head="faults").eval()
    order = torch.randperm(128)
    keys = ("x", "v", "mask", "time")
    with torch.no_grad():
        a = net(*(batch[k] for k in ("x", "v", "mask", "scale")), time=batch["time"])
        b = net(*(batch[k][:, order] if k in keys else batch[k] for k in ("x", "v", "mask", "scale")), time=batch["time"][:, order])
    used = batch["targets"]["fault"] >= 0
    assert torch.allclose(a["fault"][used], b["fault"][used], atol=1e-4) and a["fault_size"].shape[2:] == (len(data.SIZED), 64)
    parts = net.losses(a, batch["targets"])
    assert torch.isfinite(parts["fault"]) and torch.isfinite(parts["fault_size"]) and parts["fault_size"] > 0
    assert torch._dynamo.explain(fault_losses)(a, batch["targets"]).graph_break_count == 0


def test_growing_the_network_keeps_every_output_and_breaks_the_symmetry_of_copies():
    from plap_inverse import data

    torch.manual_seed(5)
    bank = data.make_bank(data.TRAIN, 4, 16, seed=5)
    batch = data.observe(bank, data.TRAIN, 8, torch.Generator().manual_seed(6), single=0.0)
    t = batch["targets"]
    slots = slot_values(t["theta"], t["h"], t["t"]).double()
    old = Network(16, 1, 2)
    for p in old.parameters():
        p.data += 0.05 * torch.randn_like(p)
    state = {"model": old.state_dict(), "config": {"width": 16, "depth": 1, "heads": 2, "head": "noise"}}
    new = Network(32, 3, 2, head="errors")
    new.load_state_dict(grown(state, 32, 3, "errors"))
    inputs = (batch["x"].double(), batch["v"].double(), batch["mask"], batch["scale"].double(), slots, batch["time"].double())
    a, b = old.double()(*inputs), new.double()(*inputs)
    assert {"fault", "present", "shared_size"} <= set(b) and "fault" not in a
    for key in a:
        pairs = a[key].items() if key == "joint" else [(key, a[key])]
        for name, value in pairs:
            assert torch.allclose(value, b["joint"][name] if key == "joint" else b[key], atol=1e-6), name
    sum(new.losses(b, {k: v.double() for k, v in t.items()}).values()).backward()
    grad = new.embed[2].weight.grad
    assert not torch.allclose(grad[:16], grad[16:])


def test_added_heads_and_decoder_layers_keep_every_output_but_the_sensor_heads():
    from plap_inverse import data

    torch.manual_seed(6)
    bank = data.make_bank(data.TRAIN, 2, 16, seed=5)
    batch = data.observe(bank, data.TRAIN, 8, torch.Generator().manual_seed(6), single=0.0, facts=1.0)
    t = batch["targets"]
    old = Network(16, 2, 2, decoder=1, head="physics")
    for p in old.parameters():
        p.data += 0.3 * torch.randn_like(p)
    config = {"width": 16, "depth": 2, "heads": 2, "decoder": 1, "head": "physics"}
    new = Network(24, 3, 3, decoder=2, head="physics")
    new.load_state_dict(grown({"model": old.state_dict(), "config": config}, 24, 3, "physics", heads=3, decoder=2))
    inputs = (batch["x"].double(), batch["v"].double(), batch["mask"], batch["scale"].double(),
              slot_values(t["theta"], t["h"], t["t"]).double(), batch["time"].double())
    a, b = old.double()(*inputs, facts=batch["facts"].double()), new.double()(*inputs, facts=batch["facts"].double())
    for key in set(a) - {"fault", "fault_size", "tier", "multiplier"}:
        for name, value in (a[key].items() if key == "joint" else [(key, a[key])]):
            assert torch.allclose(value, b["joint"][name] if key == "joint" else b[key], atol=1e-3), name
    sum(new.losses(b, {k: v.double() for k, v in t.items()}).values()).backward()
    layer = new.blocks.layers[0]
    assert layer.linear2.weight.grad[16:].abs().sum() > 0 and layer.self_attn.out_proj.weight.grad[:, 16:].abs().sum() > 0
    assert growth(config, config | {"width": 24, "heads": 3}) is None and growth(config, config | {"heads": 3})
    assert growth(config, config | {"decoder": 0})


def test_a_plain_checkpoint_gains_normalized_attention_and_keeps_its_other_weights():
    plain = Network(16, 1, 2, normed=False)
    state = {"model": plain.state_dict(), "config": {"width": 16, "depth": 1, "heads": 2, "head": "noise"}}
    weights = grown(state, 16, 1, "noise")
    Network(16, 1, 2).load_state_dict(weights)
    assert torch.equal(weights["blocks.layers.0.self_attn.q_norm.weight"], torch.ones(2, 8))
    assert all(torch.equal(weights[k], v) for k, v in state["model"].items())


def test_bounded_gains_cap_every_attention_logit():
    torch.manual_seed(4)
    net = Network(16, 2, 2, decoder=1).eval()
    for module in net.modules():
        if isinstance(module, HeadNorm):
            nn.init.constant_(module.weight, 100.0)
    batch = {"x": torch.rand(3, 12), "v": torch.rand(3, 12), "mask": torch.ones(3, 12, dtype=torch.bool),
             "scale": torch.ones(3)}
    assert evaluate.attention_peaks(net, batch)["max"] > LOGIT_LIMIT
    net.bound()
    assert evaluate.attention_peaks(net, batch)["max"] <= LOGIT_LIMIT * (1 + 1e-5)


def test_growth_commutes_with_weight_averaging():
    config = {"width": 8, "depth": 1, "heads": 2, "head": "noise"}
    a, b = (Network(8, 1, 2).state_dict() for _ in range(2))
    mean = {k: (a[k] + b[k]) / 2 if a[k].is_floating_point() else a[k] for k in a}
    grow = lambda weights: grown({"model": weights, "config": config}, 16, 2, "noise")
    ga, gb, gm = grow(a), grow(b), grow(mean)
    assert all(torch.allclose(gm[k], (ga[k] + gb[k]) / 2, atol=1e-6) for k in gm if gm[k].is_floating_point())


def test_error_outputs_score_presence_and_only_the_sizes_of_present_shared_errors():
    torch.manual_seed(6)
    bank = data.make_bank(data.TESTS["series"], 4, 16, seed=9)
    batch = data.observe(bank, data.TESTS["shared"], 16, torch.Generator().manual_seed(10), torch.arange(16) % bank.h.shape[0])
    net = Network(width=16, depth=1, heads=2, decoder=1, head="errors").eval()
    with torch.no_grad():
        out = net(batch["x"], batch["v"], batch["mask"], batch["scale"], time=batch["time"])
    assert out["present"].shape == (16, len(data.CLASSES)) and out["shared"].shape == (16, len(data.SHARED))
    assert out["shared_size"].shape == (16, len(data.SHARED), SHARED_BINS)
    t = batch["targets"]
    on = t["shared"] > 0.5
    assert on.any() and (~on).any()
    parts = net.losses(out, t)
    assert all(torch.isfinite(parts[k]) and parts[k] > 0 for k in ("present", "shared", "shared_size"))
    for absent in (torch.full_like(t["shared_size"], 0.1), torch.full_like(t["shared_size"], torch.nan)):
        moved = t | {"shared_size": torch.where(on, t["shared_size"], absent)}
        assert torch.equal(shared_losses(out, moved)[1], parts["shared_size"])
    shifted = t | {"shared_size": torch.where(on, t["shared_size"] * 0.5, t["shared_size"])}
    assert not torch.equal(shared_losses(out, shifted)[1], parts["shared_size"])
    none = t | {"shared": torch.zeros_like(t["shared"])}
    assert shared_losses(out, none)[1] == 0
    assert torch._dynamo.explain(shared_losses)(out, t).graph_break_count == 0
    faults = Network(width=16, depth=1, heads=2, decoder=1, head="faults")
    assert "present" not in faults(batch["x"], batch["v"], batch["mask"], batch["scale"], time=batch["time"])


def test_a_faults_checkpoint_grows_into_the_error_outputs_and_keeps_its_own():
    torch.manual_seed(7)
    bank = data.make_bank(data.TESTS["series"], 4, 16, seed=11)
    batch = data.observe(bank, data.TESTS["faults"], 8, torch.Generator().manual_seed(12), torch.arange(8) % bank.h.shape[0])
    t = batch["targets"]
    slots = slot_values(t["theta"], t["h"], t["t"])
    config = {"width": 16, "depth": 1, "heads": 2, "head": "faults"}
    assert growth(config, config | {"head": "errors"}) is None and growth(config | {"head": "noise"}, config | {"head": "errors"}) is None
    old = Network(16, 1, 2, head="faults")
    for p in old.parameters():
        p.data += 0.05 * torch.randn_like(p)
    new = Network(16, 1, 2, head="errors")
    new.load_state_dict(grown({"model": old.state_dict(), "config": config}, 16, 1, "errors"))
    inputs = (batch["x"], batch["v"], batch["mask"], batch["scale"], slots, batch["time"])
    with torch.no_grad():
        a, b = old.eval()(*inputs), new.eval()(*inputs)
    assert set(b) - set(a) == {"present", "shared", "shared_size"}
    for key in a:
        pairs = a[key].items() if key == "joint" else [(key, a[key])]
        for name, value in pairs:
            assert torch.equal(value, b["joint"][name] if key == "joint" else b[key]), name
    loaded = Network.load({"model": old.state_dict(), "config": config})
    assert loaded.present is None and loaded.fault is not None


def tier_batch(seed: int) -> dict:
    bank = data.make_bank(data.TESTS["series"], 4, 16, seed=seed)
    return data.observe(bank, data.TESTS["tiers"], 8, torch.Generator().manual_seed(seed + 1), torch.arange(8) % 4)


def test_tier_outputs_belong_to_sensors_use_labels_and_train_only_on_tiered_snapshots():
    torch.manual_seed(8)
    batch = tier_batch(13)
    net = Network(width=16, depth=1, heads=2, decoder=1, head="tiers").eval()
    order = torch.randperm(128)
    keys = ("x", "v", "mask", "time")
    with torch.no_grad():
        a = net(*(batch[k] for k in ("x", "v", "mask", "scale")), time=batch["time"])
        b = net(*(batch[k][:, order] if k in keys else batch[k] for k in ("x", "v", "mask", "scale")),
                time=batch["time"][:, order])
        blind = net(batch["x"], batch["v"], batch["mask"], batch["scale"], time=batch["time"][..., :4])
    t = batch["targets"]
    real = t["tier"] >= 0
    assert a["tier"].shape == (8, 128) and a["multiplier"].shape == (8, 128, MULTIPLIER.bins)
    assert torch.allclose(a["tier"][real], b["tier"][real], atol=1e-4) and not torch.allclose(a["tier"], blind["tier"])
    parts = net.losses(a, t)
    assert all(torch.isfinite(parts[k]) and parts[k] > 0 for k in ("tier", "multiplier"))
    plain = t | {"tier": torch.full_like(t["tier"], -1.0), "multiplier": torch.full_like(t["multiplier"], torch.nan)}
    assert all(value == 0 for value in quality_losses(a, plain))
    assert torch._dynamo.explain(quality_losses)(a, t).graph_break_count == 0
    _, pred = evaluate.predict(net, batch)
    quality = evaluate.sensor_quality(pred, batch)
    label = batch["labels"]
    assert torch.equal(quality["label"][real], label[real]) and quality["multiplier"].shape == (8, 128, 3)
    assert torch.allclose(quality["wrong"][label == 2], 1 - quality["expensive"][label == 2])
    assert quality["wrong"][label == 0].isnan().all()
    assert torch.allclose(quality["unreliable"], 1 - pred["fault"][..., 0])
    scores = evaluate.metrics(net, batch)["tier"]
    assert set(scores) == {"accuracy", "wrong", "doubted", "cover", "precision", "recall"} and 0 <= scores["accuracy"] <= 1
    assert "tier" not in evaluate.metrics(net, data.observe(data.make_bank(data.TESTS["series"], 4, 16, seed=13),
                                                            data.TESTS["series"], 4, torch.Generator().manual_seed(1)))
    errors = Network(width=16, depth=1, heads=2, decoder=1, head="errors")
    assert "tier" not in errors(batch["x"], batch["v"], batch["mask"], batch["scale"], time=batch["time"])


def test_an_errors_checkpoint_grows_into_the_tier_outputs_and_ignores_labels_until_trained():
    torch.manual_seed(9)
    batch = tier_batch(15)
    t = batch["targets"]
    slots = slot_values(t["theta"], t["h"], t["t"])
    config = {"width": 16, "depth": 1, "heads": 2, "head": "errors"}
    assert growth(config, config | {"head": "tiers"}) is None
    old = Network(16, 1, 2, head="errors")
    for p in old.parameters():
        p.data += 0.05 * torch.randn_like(p)
    state = {"model": {k: v[:, :-2] if k == "embed.0.weight" else v for k, v in old.state_dict().items()}, "config": config}
    old.embed[0].weight.data[:, -2:] = 0
    new = Network(16, 1, 2, head="tiers")
    new.load_state_dict(grown(state, 16, 1, "tiers"))
    inputs = (batch["x"], batch["v"], batch["mask"], batch["scale"], slots, batch["time"])
    with torch.no_grad():
        a, b = old.eval()(*inputs), new.eval()(*inputs)
    assert set(b) - set(a) == {"tier", "multiplier"} and torch.equal(new.embed[0].weight[:, -2:], torch.zeros(16, 2))
    for key in a:
        pairs = a[key].items() if key == "joint" else [(key, a[key])]
        for name, value in pairs:
            assert torch.equal(value, b["joint"][name] if key == "joint" else b[key]), name


def test_other_laws_train_only_the_law_and_observation_outputs_and_grow_from_tiers():
    torch.manual_seed(10)
    bank = data.make_bank(data.TESTS["series"], 4, 32, seed=17)
    others = data.make_bank(data.OTHERS, 4, 32, seed=18)
    batch = data.observe(bank, data.TRAIN, 16, torch.Generator().manual_seed(19), others=others, physics=0.5)
    t = batch["targets"]
    alien = t["law"] > 0
    assert alien.any() and (~alien).any() and (torch.tensor(data.LAW_CLASS)[t["law"].long()] >= 0).all()
    config = {"width": 16, "depth": 1, "heads": 2, "head": "tiers"}
    assert growth(config, config | {"head": "physics"}) is None
    old = Network(16, 1, 2, head="tiers")
    new = Network(16, 1, 2, head="physics")
    new.load_state_dict(grown({"model": old.state_dict(), "config": config}, 16, 1, "physics"))
    inputs = (batch["x"], batch["v"], batch["mask"], batch["scale"], slot_values(t["theta"], t["h"], t["t"]), batch["time"])
    with torch.no_grad():
        a, b = old.eval()(*inputs), new.eval()(*inputs)
    assert set(b) - set(a) == {"law"} and torch.equal(a["field"], b["field"])
    parts = new.losses(b, t)
    shifted = {name: torch.where(alien.view(-1, *[1] * (t[name].dim() - 1)), t[name] + 1, t[name])
               for name in ("h", "t", "front", "field", "jumps", "arrived")}
    again = new.losses(b, t | shifted)
    assert all(torch.equal(parts[k], again[k]) for k in ("h", "t", "front", "field", "jumps", "arrived", "joint"))
    assert parts["law"] > 0 and all(torch.isfinite(value) for value in parts.values())
    novel = new.losses(b, t | {"law": torch.where(alien, float(data.LAWS.index("bump")), t["law"])})
    assert torch.isfinite(novel["law"])


def test_a_checkpoint_with_fewer_law_classes_loads_with_silent_new_classes_and_moments():
    from plap_inverse.train import padded_moments
    torch.manual_seed(11)
    net = Network(16, 1, 2, head="physics")
    old = {k: v[:-1] if k in ("law.2.weight", "law.2.bias") else v for k, v in net.state_dict().items()}
    bank = data.make_bank(data.TESTS["standard"], 2, 1, seed=31)
    batch = data.observe(bank, data.TESTS["standard"], 2, torch.Generator().manual_seed(32), torch.arange(2))
    grown_net = Network(16, 1, 2, head="physics")
    grown_net.load_state_dict(grown_net.padded(old))
    with torch.no_grad():
        a = net.eval()(batch["x"], batch["v"], batch["mask"], batch["scale"])["law"]
        b = grown_net.eval()(batch["x"], batch["v"], batch["mask"], batch["scale"])["law"]
    assert torch.equal(a[:, :-1], b[:, :-1]) and (b[:, -1] == -30).all()
    small = Network(16, 1, 2, head="physics")
    small.law[2] = nn.Linear(16, len(data.PHYSICS) - 1)
    opt = torch.optim.AdamW(small.parameters())
    small.law[2].bias.sum().backward()
    opt.step()
    fresh = torch.optim.AdamW(grown_net.parameters())
    fresh.load_state_dict(padded_moments(grown_net, opt.state_dict()))
    grown_net.law[2].bias.sum().backward()
    fresh.step()
