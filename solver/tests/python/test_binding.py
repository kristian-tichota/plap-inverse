import math

import numpy as np
import pytest

import plap


def test_constant_exponent_matches_self_similar_solution():
    t = 0.05
    result = plap.solve(3.0, 1.0, [t], cells=200, start_front=0.1)
    exact = plap.self_similar(3.0, 1.0, t, result["x"])
    assert result["u"].shape == (1, 201)
    assert np.max(np.abs(result["u"][0] - exact)) < 1e-4
    assert plap.front_constant(3.0) == pytest.approx(18 ** (1 / 3), rel=1e-12)


def test_batch_reports_failures_without_dropping_rows():
    problems = [(([0.3], [3.0, 6.0]), 2.0), (np.full(100, 4.0), 0.5), (1.5, 1.0)]
    result = plap.solve_batch(problems, [[0.1, 1e4]] * 3, cells=100, stride=2, threads=2)
    assert result["u"].shape == (3, 2, 51)
    assert result["ok"].tolist() == [True, True, False]
    assert result["errors"][0] is None and "exponent" in result["errors"][2]
    assert np.isnan(result["u"][2]).all()
    _, steady = plap.steady_state(([0.3], [3.0, 6.0]), 2.0, result["x"])
    assert np.max(np.abs(result["u"][0, 1] - steady)) < 1e-9


def test_terms_of_other_laws_change_the_solution_and_unknown_terms_fail():
    result = plap.solve_batch([(4.0, 1.0, {}), (4.0, 1.0, {"absorption": 30.0})], [0.1], cells=100, threads=1)
    plain, decay = result["u"][:, 0]
    assert result["ok"].all() and (decay <= plain + 1e-6).all() and decay.sum() < 0.9 * plain.sum()
    with pytest.raises(ValueError, match="unknown term"):
        plap.solve(4.0, 1.0, [0.1], terms={"wind": 1.0})


def test_batch_continues_from_given_states():
    first = plap.solve_batch([(3.5, 1.0), (5.0, 2.0)], [0.02, 0.2], cells=100, threads=1)
    starts = [(0.02, row[0]) for row in first["u"]]
    later = plap.solve_batch([(3.5, 1.0), (5.0, 2.0)], [[0.02, 0.2]] * 2, cells=100, threads=1, starts=starts)
    assert np.array_equal(later["u"][:, 0], first["u"][:, 0])
    assert np.max(np.abs(later["u"] - first["u"])) < 1e-5
    with pytest.raises(ValueError, match="starts"):
        plap.solve_batch([(3.5, 1.0)], [0.2], cells=100, starts=starts)


@pytest.mark.parametrize("drift", [-1.1, 0.0, 0.8])
def test_two_cell_reaction_transport(drift):
    h, k, growth = 1.7, 0.6, 2.4
    times = np.array([0.0, 0.02, 0.19, 0.83])
    terms = {"absorption": k, "growth": growth, "drift": drift}
    result = plap.solve(2.0, h, times, terms=terms, zero_start=True, cells=2, rtol=1e-10, atol=1e-12)
    source = 4.0 + 2.0 * max(drift, 0.0)
    loss = 8.0 + k + 2.0 * abs(drift) - growth
    rate = math.sqrt(loss**2 + 4.0 * growth * source)
    decay = np.exp(-rate * times)
    exact = 2.0 * source * (1.0 - decay) / (loss + rate + (rate - loss) * decay)
    np.testing.assert_allclose(result["u"][:, 1], h * exact, atol=3e-9, rtol=0)


def test_two_cell_boundary_and_continuation():
    h, a, tau = 1.2, -0.5, 0.3
    times = np.array([0.05, 0.17, 0.31])
    items = [(2.0, h, {"rise": a, "delay": tau})]
    opts = dict(threads=1, cells=2, rtol=1e-10, atol=1e-12)
    whole = plap.solve_batch(items, times, zero_start=True, **opts)
    starts = [(times[0], whole["u"][0, 0])]
    resumed = plap.solve_batch(items, times, starts=starts, **opts)
    decay = np.exp(-8.0 * times)
    delay = np.exp(-times / tau)
    exact = h * ((1.0 + a) * (1.0 - decay) / 2.0 - 4.0 * a * (delay - decay) / (8.0 - 1.0 / tau))
    for result in (whole, resumed):
        assert result["ok"].all()
        np.testing.assert_allclose(result["u"][0, :, 0], h * (1.0 + a * (1.0 - delay)), atol=1e-14)
        np.testing.assert_allclose(result["u"][0, :, 1], exact, rtol=0, atol=3e-9)


@pytest.mark.parametrize("power", [1.0, 2.5, 4.0])
def test_porous_first_moment(power):
    h, d, t = 1.7, 0.9, 0.12
    terms = {"diffusivity": d, "power": power}
    result = plap.solve(4.0, h, [t], terms=terms, cells=100, rtol=1e-9, atol=1e-11)
    row = result["u"][0]
    assert row[-2] == 0.0
    moment = np.dot(result["x"], row) / 100
    assert moment == pytest.approx(d * h * t / (power + 1), abs=1e-8)


@pytest.mark.parametrize("power", [1.0, 2.5, 4.0])
def test_porous_steady_profile_all_nodes(power):
    h = 1.2
    result = plap.solve(4.0, h, [100.0], terms={"diffusivity": 1.0, "power": power}, cells=80)
    exact = h * (1.0 - result["x"]) ** (1.0 / (power + 1))
    np.testing.assert_allclose(result["u"][0], exact, rtol=0, atol=1e-7)


def test_repeated_output_uses_no_extra_steps():
    opts = dict(cells=32, zero_start=True, retries=0)
    single = plap.solve(2.0, 1.0, [0.1], **opts)
    duplicated = plap.solve(2.0, 1.0, [0.1, 0.1], max_steps=single["steps"], **opts)
    assert duplicated["steps"] == single["steps"]
    np.testing.assert_array_equal(duplicated["u"][0], duplicated["u"][1])


def test_batch_validates_stride_before_output():
    with pytest.raises(ValueError, match="stride"):
        plap.solve_batch([(3.0, 1.0)], [0.1], cells=32, stride=0, threads=1)


@pytest.mark.parametrize("key", ["rtol", "atol"])
def test_nonfinite_tolerances_are_rejected(key):
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        plap.solve(3.0, 1.0, [0.1], cells=32, zero_start=True, **{key: np.inf})


def test_batch_failure_accounting():
    results = plap.solve_batch([(2.0, 1.0), (1.5, 1.0)], [0.1], threads=1, cells=32, zero_start=True, max_steps=1)
    assert not results["ok"].any()
    assert np.isnan(results["u"]).all()
    assert all(f"attempt {k}:" in results["errors"][0] for k in (1, 2, 3))
    assert results["steps"].tolist() == [4, 0]
    assert results["attempts"].tolist() == [3, 0]


@pytest.mark.parametrize("kind", ["front", "shape", "state"])
def test_analytic_helpers_reject_invalid_data(kind):
    with pytest.raises(ValueError):
        if kind == "front":
            plap.front_constant(np.inf)
        elif kind == "shape":
            plap.self_similar(3.0, -1.0, 0.1, [0.2])
        else:
            plap.steady_state([], 1.0, [0.5])


def test_output_within_one_ulp_of_stop_time():
    times = [np.nextafter(0.1, 0.0), 0.1]
    result = plap.solve(2.0, 1.0, times, cells=32, zero_start=True)
    np.testing.assert_allclose(result["u"][0], result["u"][1], rtol=0, atol=1e-14)


def test_continuation_across_inverse_time_scales():
    p, cells = 12.0, 200
    heights = np.array([0.03, 1.0, 30.0])
    reference = plap.front_constant(p) ** (-p) * heights ** (2 - p)
    problems = [(p, h, {"absorption": 1.0 / t}) for h, t in zip(heights, reference)]
    times = reference[:, None] * [0.5, 1.0]
    whole = plap.solve_batch(problems, times, cells=cells, threads=2)
    assert whole["ok"].all()
    initial = (whole["u"][:, 0] / heights[:, None]).astype(np.float32)
    starts = [(row[0], state * float(h)) for row, state, h in zip(times, initial, heights)]
    continued = plap.solve_batch(problems, times, starts=starts, cells=cells, threads=2)
    assert continued["ok"].all()
    assert np.max(np.abs(continued["u"] - whole["u"]) / heights[:, None, None]) < 1e-6


@pytest.mark.parametrize("cut", [1, 10, 15, 16, 60])
def test_initialization_stops_at_first_change(cut):
    p, h, n = 10.0, 1.0, 200
    field = [p] * cut + [3.0] * (n - cut)
    start = (cut / n / plap.front_constant(p)) ** p
    times = start * np.geomspace(0.5, 2.0, 41)
    result = plap.solve(field, h, times, cells=n)
    assert result["t_start"] == pytest.approx(start, rel=1e-12, abs=0)
    assert np.min(np.diff(result["u"], axis=0)) > -1e-6
    assert np.max(np.diff(result["u"], axis=1)) < 1e-6
    np.testing.assert_allclose(result["fronts"][:20], (cut / n) * (times[:20] / start) ** (1 / p), atol=1e-12)
    with pytest.raises((ValueError, RuntimeError), match="front"):
        plap.solve(field, h, times, cells=n, start_front=(cut + 1) / n)


@pytest.mark.parametrize("p,q", [(10.0, 4.0), (3.0, 9.0)])
def test_front_respects_travel_time_across_interface(p, q):
    n, cut = 200, 60
    start = (cut / n / plap.front_constant(p)) ** p
    times = start * np.linspace(0.8, 2.0, 601)
    result = plap.solve([p] * cut + [q] * (n - cut), 1.0, times, cells=n)
    bound = cut / n + plap.front_constant(q) * np.maximum(times - start, 0) ** (1 / q)
    assert np.all(result["fronts"] <= bound + 2 / n)
    assert np.min(np.diff(result["fronts"])) >= -2 / n


def test_short_first_layer_converges_on_nested_grids():
    field = ([0.05], [10.0, 3.0])
    t = (0.08 / plap.front_constant(10.0)) ** 10
    coarse, middle, fine = [plap.solve(field, 1.0, [t], cells=n)["u"][0] for n in (200, 400, 800)]
    assert np.max(abs(coarse - fine[::4])) < 0.02
    assert np.max(abs(middle - fine[::2])) < np.max(abs(coarse - fine[::4]))


def test_nonzero_terms_act_from_the_initial_time():
    t = (0.02 / plap.front_constant(4.0)) ** 4
    result = plap.solve(4.0, 1.0, [0.0, t], cells=100, terms={"rise": 0.4, "delay": t})
    assert result["t_start"] == 0
    assert result["u"][1, 0] == pytest.approx(1.0 + 0.4 * (1.0 - math.exp(-1.0)))


def test_constant_front_at_the_boundary():
    t = (1.0 / plap.front_constant(6.0)) ** 6
    result = plap.solve(6.0, 1.0, [0, t / 64, t * (1 + 1e-12), 2 * t])
    np.testing.assert_allclose(result["fronts"], [0, 0.5, 1, 1], atol=1e-12)


def test_porous_front_is_independent_of_the_unused_exponent():
    times = np.geomspace(0.1, 1, 80)
    for m in (1.0, 3.0):
        terms = {"diffusivity": 1.0, "power": m}
        a, b = [plap.solve(p, 1.0, times, cells=100, terms=terms) for p in (2.3, 12.0)]
        np.testing.assert_array_equal(a["u"], b["u"])
        np.testing.assert_array_equal(a["fronts"], b["fronts"])


def test_restart_uses_prescribed_boundary_values_at_the_initial_time():
    result = plap.solve_batch([(4.0, 2.0)], [0.1, 0.2], starts=[(0.1, [1.0, 0.4, 0.1])], cells=2)
    np.testing.assert_array_equal(result["u"][0, 0], [2.0, 0.4, 0.0])
