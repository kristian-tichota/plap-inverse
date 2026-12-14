import math

import torch

from plap_inverse.data import CELLS, GAUSSIAN, QUERIES, TRAIN, decode, make_bank
from plap_inverse.evaluate import Sorted, errors, loss
from plap_inverse.headroom import NAMES, Posterior, cases, network
from plap_inverse.model import Network
from plap_inverse.train import bank_key


def test_weighted_quantiles_take_the_mass_points_per_column():
    values = Sorted(torch.tensor([[3.0, 0.0], [1.0, 5.0], [2.0, 9.0]]))
    weights = torch.tensor([0.2, 0.5, 0.3])
    assert values.quantiles(weights, (0.5,))[..., 0].tolist() == [1.0, 5.0]
    assert values.quantiles(weights, (0.1, 0.9)).tolist() == [[1.0, 3.0], [0.0, 9.0]]


def test_posterior_recovers_a_noise_free_bank_snapshot():
    bank = make_bank(TRAIN, 6, 32, seed=3).latest()
    j, k = 1, 1
    assert not torch.equal(bank.u[j, 0], bank.u[j, 1])
    x = torch.linspace(0.01, 0.99, 64, dtype=torch.float64)
    cell = torch.clamp((x * CELLS).long(), max=CELLS - 1)
    w = x * CELLS - cell
    profile = decode(bank.u[j, k]).double() * bank.h[j]
    u = profile[cell] * (1 - w) + profile[cell + 1] * w
    ess, med = Posterior(bank).case(x, u, u.abs().max())
    assert ess < 1.5
    assert abs(med[NAMES.index("front")] - float(bank.front[j, k])) < 1e-6
    assert abs(med[NAMES.index("t")] - math.log10(float(bank.t[j, k]))) < 1e-9


def test_front_errors_count_only_snapshots_before_arrival():
    targets = {"front": torch.tensor([0.5, 1.0, 1.0]), "arrived": torch.tensor([0.0, 1.0, 1.0]),
               "field": torch.zeros(3, QUERIES), "jumps": torch.zeros(3, QUERIES)}
    point = {"front": torch.tensor([0.3, 1.0, 1.0]), "arrived": targets["arrived"], "field": targets["field"],
             "jumps": targets["jumps"]}
    assert abs(errors(point, targets)["front"] - 0.2) < 1e-6


def test_network_reads_the_reading_times_of_cached_cases_and_leaves_out_extra_heads(tmp_path):
    bank = make_bank(GAUSSIAN, 4, 1, seed=10_000, threads=2)
    (tmp_path / ".bank").mkdir()
    torch.save(vars(bank), tmp_path / ".bank" / f"{bank_key(GAUSSIAN, 4, 1, 10_000)}.pt")
    batch = cases(tmp_path, "cpu", 2, count=4)
    config = {"width": 16, "depth": 1, "heads": 2, "head": "faults"}
    state = {"config": config, "model": Network(16, 1, 2, head="faults").state_dict()}
    medians, mean = network(state, batch, "cpu")
    assert medians.shape == (8, len(NAMES) + QUERIES) and torch.isfinite(medians[:, :2]).all()
    assert abs(mean - loss(Network.load(state), batch)) < 1e-4
