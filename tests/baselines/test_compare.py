import math

import numpy as np
import plap
import torch

from plap_inverse import compare, data
from plap_inverse.compare import (PRIOR_P, BankPosterior, Fields, Knots, Posterior, Proposal, check, prior_row, ratios, sample,
                                  snapshot, stick, unstick)
from plap_inverse.model import Network


def test_jacobian_matches_differences_of_the_residual():
    x = np.linspace(0.0, 0.6, 12)
    theta = np.r_[stick(np.array([0.3])), 4.0, 5.0, 0.0, -0.3]
    u = Knots(x, np.zeros_like(x), 1.0, 2).predict(theta[None])[0][0] + 0.0005
    fit = Knots(x, u, 1.0, 2)
    jac, base = fit.jacobian(theta), fit.residual(theta)
    for k in range(len(theta)):
        step = np.zeros_like(theta)
        step[k] = Knots.steps(1)[k]
        assert np.allclose(fit.residual(theta + step) - base, jac[:, k] * step[k], rtol=0.05, atol=1e-6)


def test_breaks_survive_the_logit_round_trip():
    breaks = np.array([0.1, 0.45, 0.5, 0.93])
    assert np.allclose(unstick(stick(breaks)), breaks)


def test_free_breaks_recover_a_constant_exponent_and_order_their_ranges():
    x = np.linspace(0.0, 0.5, 30)
    theta = np.r_[4.0, 0.2, -0.4]
    u = Knots(x, np.zeros_like(x), 1.0, 2).predict(theta[None])[0][0]
    fit = Knots(x, u, 1e-4, 2, most=1)
    found = fit.run()
    assert abs(found[-3] - 4.0) < 0.05 and abs(found[-2] - 0.2) < 1e-3
    out = fit.summary(found)
    assert all(q[0] <= q[1] <= q[2] for q in out["field"]) and out["h"][0] <= out["h"][1] <= out["h"][2]
    assert out["t"][0] <= out["t"][1] <= out["t"][2] and len(out["jumps"]) == data.QUERIES and out["breaks"] == 0


def test_equal_predictions_give_a_ratio_of_one():
    targets = {"field": torch.full((4, data.QUERIES), 5.0), "front": torch.full((4,), 0.6), "arrived": torch.zeros(4)}
    guess = targets["field"] + torch.linspace(-1, 1, data.QUERIES)
    assert all(abs(q - 1.0) < 1e-6 for v in ratios(guess, guess, targets).values() for q in v)
    assert abs(prior_row(targets)["field"] - abs(PRIOR_P - 5.0)) < 1e-5


def test_prior_draws_with_filled_values_have_a_density():
    model = Fields(3)
    z = model.draw(np.random.default_rng(0), 200)
    assert np.isfinite(model.log_prior(z)).all() and np.isfinite(model.pseudo(z)).all()
    assert not np.isnan(z[:, model.moving[:-1]]).any()


def test_posterior_from_the_network_proposal_weights_its_jump_counts():
    bank = data.make_bank(data.TRAIN, 4, 16, seed=2, threads=2)
    batch = data.observe(bank, data.TRAIN, 1, torch.Generator().manual_seed(3), single=1.0)
    snap = snapshot(batch, 0)
    proposal = Proposal(Network(width=16, depth=1, heads=2, decoder=1).eval(), snap)
    result = Posterior(snap, 2, np.random.default_rng(1), particles=8, stages=1, proposal=proposal).run()
    assert abs(sum(result["models"]) - 1) < 3e-4 and 0 <= result["proposal"] <= 1 and len(result["field"]) == data.QUERIES
    scores = check(proposal, snap, 8, 2, np.random.default_rng(2))
    assert 0 <= scores["ess"] <= 1 and np.isfinite(scores["misfit"]) and proposal.spread.shape == (data.QUERIES,)
    proposal.spread = proposal.spread + 1.0
    assert check(proposal, snap, 8, 2, np.random.default_rng(2))["misfit"] < scores["misfit"] - 1.9


def test_uninformative_samples_leave_the_prior_weights_of_jump_counts():
    snap = {"x": np.array([1.0]), "u": np.zeros(1), "noise": 0.1388983}
    result = Posterior(snap, 2, np.random.default_rng(1), particles=8, stages=1).run()
    assert np.allclose(result["models"], np.array(data.TRAIN.jumps) / sum(data.TRAIN.jumps), atol=1e-3)
    assert 0 < result["unique"] <= 1
    assert result["h"][0] >= math.log10(snap["noise"] / data.TRAIN.sigma[1]) - 1e-5


def test_grid_time_masses_match_the_training_sampler():
    field = np.repeat([10.0, 3.0], 100)
    solved = data.solve_fields(field[None], np.array([0.05]), 1)
    grid, fronts = solved["grid"][0], solved["fronts"][0]
    rng = np.random.default_rng(451)
    selected, hit = data.select(rng, data.TRAIN, grid, fronts, 12000, earliest=solved["earliest"][0])
    mass = compare.time_mass(grid, fronts, hit)
    observed = np.bincount(selected, minlength=len(grid)) / len(selected)
    assert np.isclose(mass.sum(), 1) and np.all(mass >= 0)
    assert np.isclose(mass[grid < hit].sum(), data.TRAIN.pre)
    assert np.max(np.abs(np.cumsum(mass - observed))) < 0.02
    assert (mass[selected] > 0).all()


def test_particle_time_jitter_preserves_stored_profiles_and_mass():
    bank = data.make_bank(data.TESTS["standard"], 3, 1, 21, threads=1)
    fields = data.build_field(bank.theta.double().numpy())
    h = bank.h.numpy()
    grid = data.solve_fields(fields, h, 1)
    t = np.log10(grid["grid"])
    lt = np.array([t[i, np.argmax(grid["fronts"][i] >= 1)] for i in range(len(h))])
    jitter = 0.49 * (t[:, 1] - t[:, 0])
    left = compare.grid_profiles(fields, h, lt - jitter, 1)
    right = compare.grid_profiles(fields, h, lt + jitter, 1)
    assert np.isfinite(left[1]).all()
    for a, b in zip(left, right):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(left[-1], lt)


def test_gaussian_scale_restricts_prior_draws_and_proposals():
    lo, hi = compare.log_h_range(0.1388983)
    model = Fields(0, (lo, hi))
    z = model.draw(np.random.default_rng(3), 64)
    assert (10 ** z[:, -2] >= 1.388983).all() and np.isfinite(model.log_prior(z)).all()
    z[:, -2] = lo - 0.01
    assert np.isneginf(model.log_prior(z)).all()


def test_bank_posterior_recovers_a_stored_snapshot():
    series = data.make_bank(data.TRAIN, 12, 64, seed=0, threads=2)
    bank, j, k = series.latest(), 3, 2
    x = np.linspace(0.0, 1.0, 30)
    u = sample(data.decode(bank.u[j, k]).double().numpy() * float(bank.h[j]), x)
    result = BankPosterior(series, chunk=16).run(x, u, 1e-4 * float(bank.h[j]))
    assert result["ess"] < 1.5 and result["rows"] == bank.h.shape[0] * 4
    assert abs(result["h"][1] - math.log10(float(bank.h[j]))) < 1e-4 and abs(result["t"][1] - math.log10(float(bank.t[j, k]))) < 1e-4


def test_stored_results_with_missing_values_score_after_a_reload(tmp_path):
    from kit import read_json, write_json
    from plap_inverse.compare import as_point
    rows = [{"lh": 0.1, "t": -1.0, "front": 1.0, "remaining": math.nan, "arrived": 1.0, "field": [3.0] * 64, "jumps": [0.0] * 64}]
    write_json(tmp_path / "r.json", rows)
    point = as_point(read_json(tmp_path / "r.json"), {"scale": torch.ones(1)})
    assert torch.isnan(point["remaining"]).all() and point["field"].shape == (1, 64)


def test_exact_grid_posterior_covers_a_constant_exponent_and_narrows_with_stated_values():
    from plap_inverse import exact

    p, h = 6.0, 2.0
    row = exact.Grid({"x": np.zeros(1), "u": np.zeros(1), "noise": 1.0, "scale": 1.0}, {}, 2).dense(np.array([p]))[0]
    lt = float(np.interp(0.5, row["front"], row["lt"])) - (p - 2) * math.log10(h)
    out = plap.solve_batch([([p] * data.CELLS, h)], [[10 ** lt]], cells=data.CELLS, threads=2)
    x = np.linspace(0.02, 0.6, 40)
    clean = h * sample(exact.quantized(out["u"][0, -1] / h), x)
    noise = 0.003 * h
    u = clean + noise * np.random.default_rng(3).normal(size=len(x))
    snap = {"x": x, "u": u, "noise": noise, "scale": float(np.abs(u).max())}
    free = exact.Grid(snap, {}, 2).run()
    told = exact.Grid(snap, {"lh": math.log10(h), "lt": lt}, 2).run()
    unknown = exact.Grid(snap, {}, 2, level=False).run()
    for r in (free, told, unknown):
        q = r["quantiles"]["p"]
        assert r["converged"] and q[0] <= p <= q[2]
        assert r["extra"]["change"] < exact.TOLERANCE
        for key, actual in exact.Grid.quantiles(r["points"]).items():
            np.testing.assert_array_equal(r["quantiles"][key], actual)
    assert np.ptp(told["quantiles"]["p"]) < np.ptp(free["quantiles"]["p"])
    q = free["quantiles"]
    assert q["lh"][0] <= math.log10(h) <= q["lh"][2] and q["t"][0] <= lt <= q["t"][2]


def test_one_jump_profiles_ignore_the_second_exponent_until_the_front_reaches_the_break():
    from plap_inverse import exact

    times = [[10 ** -3.2, 10 ** -2.0]] * 2
    out = plap.solve_batch([(f.tolist(), 1.0) for f in exact.jump_fields([4.0, 4.0], [3.0, 11.0], [120, 120])], times,
                           cells=data.CELLS, threads=2)
    u, fronts = np.asarray(out["u"]), np.asarray(out["fronts"])
    assert fronts[0, 0] < 0.6 and np.array_equal(u[0, 0], u[1, 0])
    assert fronts[0, 1] > 0.6 and not np.array_equal(u[0, 1], u[1, 1])
    assert exact.beyond(np.array([0.0, 0.5, 0.95])).tolist() == [181, 90, 0]


def test_time_integration_steps_to_laplace_where_the_peak_is_narrower_than_the_spacing():
    from plap_inverse import exact

    lt = np.linspace(-1.0, 1.0, 41)
    for sd in (0.3, 0.004):
        y = -0.5 * ((lt - 0.0123) / sd) ** 2
        _, lp, _ = exact.integrate(lt, y)
        assert abs(np.logaddexp.reduce(lp) - math.log(sd * math.sqrt(2 * math.pi))) < 0.02


def test_one_jump_posterior_with_stated_h_and_t_covers_both_exponents_and_the_break():
    from plap_inverse import exact

    p1, p2, b, h = 4.0, 8.0, 80, 2.0
    field = exact.jump_fields([p1], [p2], [b])
    grid = data.solve_fields(field, np.array([h]), 2)
    lt = float(np.interp(0.7, grid["fronts"][0], np.log10(grid["grid"][0])))
    out = plap.solve_batch([(field[0].tolist(), h)], [[10 ** lt]], cells=data.CELLS, threads=2)
    x = np.sort(np.random.default_rng(3).uniform(0.02, 0.95, 40))
    u = h * sample(exact.quantized(np.asarray(out["u"])[0, -1] / h), x) + 0.003 * h * np.random.default_rng(4).normal(size=40)
    snap = {"x": x, "u": u, "noise": 0.003 * h, "scale": float(np.abs(u).max())}
    truth = {"field": np.where(data.QUERY_X < b / data.CELLS, p1, p2), "jumps": np.eye(data.QUERIES)[int(b / 200 * 64)],
             "h": math.log10(h / snap["scale"]), "t": lt, "front": 0.7, "lh": math.log10(h)}
    post = exact.Jump(snap, {"lh": math.log10(h), "lt": lt}, 2, first=(6, 6, 6), draws=200, rounds=2).run()
    r = exact.stored(post, snap, truth)
    q = np.array(r["field_q"])
    assert q[6, 0] <= p1 <= q[6, 2] and q[40, 0] <= p2 <= q[40, 2] and q[6, 2] - q[6, 0] < 0.05
    assert r["jumps"][int(b / 200 * 64)] > 0.5 and r["branch"] > 0.99


def test_height_bins_preserve_global_weights_across_unequal_batches():
    from plap_inverse import exact

    axis = exact.AXES["h"]
    values = np.linspace(-1.5, 12.5, exact.BIN_ROWS + 3)
    radii = np.linspace(0.0, 0.3, len(values))
    weights = np.ones_like(values)
    weights[-1] = len(values)
    mass = exact.binned_mass(values, radii, weights, axis)
    edges = np.sinh(np.linspace(*axis.span, axis.bins + 1)[1:-1]) * axis.scale
    expected = np.zeros_like(mass)
    for offset in np.linspace(-1, 1, exact.SPREAD):
        indices = np.searchsorted(edges, values + offset * radii, side="right")
        expected += np.bincount(indices, weights=weights, minlength=axis.bins)
    np.testing.assert_allclose(mass, expected / expected.sum(), rtol=1e-11)


def test_unknown_noise_covers_the_minimum_scale_at_a_near_exact_fit():
    from plap_inverse import exact

    m = np.array([0.8, 0.6, 0.4, 0.2])
    u = m + 1e-6 * np.array([1.0, -1.0, -1.0, 1.0])
    grid = exact.Grid({"x": np.arange(4) / 4, "u": u, "noise": 0.001}, {}, 1, level=False)
    score, _, _ = grid.unknown_level(m[None])
    sigma = np.geomspace(*data.TRAIN.sigma, 2049)
    integral = np.sqrt(2 * np.pi / (m @ m)) * sigma ** -3 * np.exp(-2e-12 / sigma ** 2)
    reference = np.trapezoid(integral, x=np.log(sigma))
    np.testing.assert_allclose(np.exp(score[0]), reference, rtol=0.005)


def test_absent_early_branch_requires_a_late_enough_disclosed_time():
    from plap_inverse import exact

    snap = {"x": np.zeros(1), "u": np.zeros(1), "noise": 0.01}
    jump = exact.Jump(snap, {"lh": 0.0, "lt": 0.0}, 1)
    assert jump.past_break()
    jump.lt = -3.0
    assert not jump.past_break()
    jump.lt = None
    assert not jump.past_break()


def test_duplicate_particle_rate_ignores_unused_parameters():
    model = Fields(0)
    rng = np.random.default_rng(42)
    z = np.repeat(model.draw(rng, 1), 8, axis=0)
    posterior = Posterior({"noise": 0.01}, 1, rng)
    result = posterior.summary([(model, z, np.ones(8), 0.0, None, {})])
    assert result["unique"] == 1 / 8
