import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import plap
import torch
from kit import Progress, Stopped, write_json
from scipy.optimize import least_squares

from . import data, evaluate
from .data import CELLS, JUMP, MAX_JUMPS, PIECE, QUERIES, QUERY_X, THETA, decode, quantization
from .model import SPREAD, Network, deviations, quantiles
from .train import calibration_set, fixed_set, observation_key, set_seed

VERSION = 3
GAUSSIAN = replace(data.GAUSSIAN, clean=0.0)
KNOTS = 7
P_RANGE = (2.05, 16.0)
C_RANGE = (-2.0, 1.5)
LOGIT = 6.0
GRID_P = np.geomspace(2.1, 15.0, 14)
GRID_H = np.array([0.0, 0.15, 0.4, 0.8, 1.3, 2.0])
GRID_C = np.linspace(-1.6, 1.0, 120)
OFFSETS = (-0.7, 0.7)
CANDIDATES = 5
RIDGE = 1e-6
DRAWS = 400
PRIOR_P = float(np.mean(data.P_TRAIN[0]))
LOG_H = tuple(math.log10(v) for v in data.H_TRAIN[0])
LATE = data.TRAIN.late
SUPPORTS = (data.P_TRAIN[0], data.P_TRAIN[0], (0.3, 2.0), data.TRAIN.waves, (0.0, 2 * math.pi))
BENCH = ("standard", "many", "cauchy")
SECONDS = {"bench": 20.0, "checks": 2.0, "posterior": 600.0, "fit": 20.0}
PARTS = {"bench": "Fit without oracle knowledge", "posterior": "Posterior reference", "fit": "Fit with the true noise level",
         "checks": "Network checks"}


def sample(profiles: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Interpolate grid profiles (..., CELLS + 1) linearly at positions x."""
    cell = np.minimum((x * CELLS).astype(int), CELLS - 1)
    w = x * CELLS - cell
    return profiles[..., cell] * (1 - w) + profiles[..., cell + 1] * w


def penalty(r: np.ndarray) -> np.ndarray:
    """Return the soft-L1 loss sqrt(1 + r²) − 1 that least_squares sums as its cost."""
    return np.sqrt(1 + r * r) - 1


def noise_estimate(x: np.ndarray, u: np.ndarray) -> float:
    """Estimate the noise standard deviation from each sample's deviation from the line through its neighbours."""
    scale = max(float(np.abs(u).max()), 1e-12)
    v = torch.tensor(u / scale, dtype=torch.float32)[None]
    _, median = deviations(torch.tensor(x, dtype=torch.float32)[None], v, torch.ones_like(v, dtype=torch.bool))
    return max(float(median[0]) * scale, 1e-4 * scale)


def stick(breaks: np.ndarray) -> np.ndarray:
    """Return logits of sorted break positions, each a share of the room left after the previous break."""
    previous = np.r_[0.0, breaks[:-1]]
    share = np.clip((breaks - previous) / (1 - previous), 1e-9, 1 - 1e-9)
    return np.log(share / (1 - share))


def unstick(logits: np.ndarray) -> np.ndarray:
    out, left = np.empty(len(logits)), 0.0
    for i, s in enumerate(logits):
        left += (1 - left) / (1 + math.exp(-s))
        out[i] = left
    return out


class Knots:
    """Robust least squares for piecewise-constant p with free breaks, log10 h and the front position c of constant p(0)
    in log10; the jump count minimizes the Bayesian information criterion."""

    def __init__(self, x: np.ndarray, u: np.ndarray, noise: float, threads: int, report=None, most: int = KNOTS):
        self.x, self.u, self.noise, self.threads, self.most = x, u, noise, threads, most
        self.report = report or (lambda **_: None)
        self.solves, self.last = 0, None
        top = math.log10(max(float(np.abs(u).max()), noise, 1e-12))
        self.lh = (top - 0.3, top + 3.0)

    @staticmethod
    def split(theta: np.ndarray) -> tuple:
        k = (len(theta) - 3) // 2
        return unstick(theta[:k]), theta[k:2 * k + 1], theta[-2], theta[-1]

    @staticmethod
    def log_time(theta: np.ndarray) -> np.ndarray:
        """Return log10 t of parameters (..., 2K + 3) from c, the front position of constant p(0)."""
        p0 = theta[..., (theta.shape[-1] - 3) // 2]
        return data.log_hitting_time(p0, 10 ** theta[..., -2]) + p0 * theta[..., -1]

    def bounds(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        lower = np.r_[np.full(k, -LOGIT), np.full(k + 1, P_RANGE[0]), self.lh[0], C_RANGE[0]]
        upper = np.r_[np.full(k, LOGIT), np.full(k + 1, P_RANGE[1]), self.lh[1], C_RANGE[1]]
        return lower, upper

    @staticmethod
    def steps(k: int) -> np.ndarray:
        return np.r_[np.full(k, 0.02), np.full(k + 1, 0.01), 1e-3, 1e-3]

    @staticmethod
    def field(theta: np.ndarray, x: np.ndarray = QUERY_X) -> np.ndarray:
        breaks, p, _, _ = Knots.split(theta)
        return p[np.searchsorted(breaks, x, side="right")]

    def predict(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.report(solves=self.solves, theta=thetas[0])
        problems = [((list(b), list(p)), float(10 ** lh)) for b, p, lh, _ in map(self.split, thetas)]
        out = plap.solve_batch(problems, (10 ** self.log_time(thetas))[:, None].tolist(), cells=CELLS, threads=self.threads)
        self.solves += len(thetas)
        return sample(out["u"][:, 0], self.x), out["ok"]

    def base(self, theta: np.ndarray) -> tuple[np.ndarray, bool]:
        if self.last is None or not np.array_equal(self.last[0], theta):
            pred, ok = self.predict(theta[None])
            self.last = (theta.copy(), pred[0], bool(ok[0]))
        return self.last[1], self.last[2]

    def residual(self, theta: np.ndarray) -> np.ndarray:
        pred, ok = self.base(theta)
        return (pred - self.u) / self.noise if ok else np.full(len(self.u), 1e3)

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        steps = self.steps((len(theta) - 3) // 2)
        base, _ = self.base(theta)
        pred, ok = self.predict(theta + np.diag(steps))
        jac = (pred - base).T / steps / self.noise
        jac[:, ~ok] = 0.0
        return jac

    def refine(self, theta: np.ndarray, nfev: int) -> tuple[np.ndarray, float]:
        lower, upper = self.bounds((len(theta) - 3) // 2)
        result = least_squares(self.residual, np.clip(theta, lower, upper), jac=self.jacobian, bounds=(lower, upper),
                               loss="soft_l1", x_scale="jac", max_nfev=nfev)
        return result.x, float(penalty(self.residual(result.x)).sum())

    def start(self) -> tuple[np.ndarray, float]:
        """Search constant p and h on a grid with every time at once, then refine the best four exponents."""
        p, lh = (v.ravel() for v in np.meshgrid(GRID_P, self.lh[0] + 0.3 + GRID_H))
        lt = data.log_hitting_time(p, 10 ** lh)[:, None] + p[:, None] * GRID_C[None]
        out = plap.solve_batch([(float(a), float(10 ** b)) for a, b in zip(p, lh)], (10 ** lt).tolist(), cells=CELLS,
                               threads=self.threads)
        self.solves += len(p)
        cost = np.where(out["ok"][:, None], penalty((sample(out["u"], self.x) - self.u) / self.noise).sum(-1), np.inf)
        cost = np.nan_to_num(cost, nan=np.inf)
        best = cost.argmin(1)
        order = [i for i in np.argsort(cost[np.arange(len(p)), best]) if np.isfinite(cost[i, best[i]])]
        picks, seen = [], set()
        for i in order:
            if p[i] not in seen:
                seen.add(p[i])
                picks.append(np.r_[p[i], lh[i], GRID_C[best[i]]])
            if len(picks) == 4:
                break
        if not picks:
            raise RuntimeError("no constant exponent explains the samples")
        return min((self.refine(theta, 30) for theta in picks), key=lambda r: r[1])

    def reach(self) -> float:
        """Return the largest position whose sample exceeds three noise levels."""
        above = self.x[self.u > 3 * self.noise]
        return float(above.max()) if above.size else 1.0

    def grow(self, theta: np.ndarray) -> list[np.ndarray]:
        """Return the parameters with one more break at evenly spaced positions behind the reach of the samples."""
        breaks, p, lh, c = self.split(theta)
        out = []
        for b in np.linspace(0.03, min(0.97, self.reach() + 0.03), CANDIDATES + 2)[1:-1]:
            if breaks.size and np.abs(breaks - b).min() < 0.02:
                continue
            j = int(np.searchsorted(breaks, b))
            for offset in OFFSETS:
                values = np.insert(p, j + 1, np.clip(p[j] + offset, *P_RANGE))
                out.append(np.r_[stick(np.insert(breaks, j, b)), values, lh, c])
        return out

    def run(self) -> np.ndarray:
        """Fit 0 to KNOTS breaks greedily, each from the best short refinement of its candidates; stop after two worse ones."""
        n = len(self.u)
        current, cost = self.start()
        criterion = lambda theta, cost: 2 * cost + len(theta) * math.log(max(n, 2))
        best, worse = (criterion(current, cost), current), 0
        for k in range(1, self.most + 1):
            if 2 * k + 3 > n:
                break
            self.report(solves=self.solves, note=f"{k} breaks")
            children = sorted((self.refine(theta, 4) for theta in self.grow(current)), key=lambda r: r[1])
            if not children:
                break
            current, cost = min((self.refine(theta, 40) for theta, _ in children[:2]), key=lambda r: r[1])
            score = criterion(current, cost)
            best, worse = ((score, current), 0) if score < best[0] else (best, worse + 1)
            if worse == 2:
                break
        return best[1]

    def summary(self, theta: np.ndarray, rng=None) -> dict:
        """Return the fit in the playground format with 90 % ranges from Gaussian draws at the Gauss-Newton covariance."""
        rng = rng or np.random.default_rng(0)
        k = (len(theta) - 3) // 2
        r = self.residual(theta)
        jac = self.jacobian(theta)
        hessian = jac.T @ (jac / np.sqrt(1 + r * r)[:, None])
        cov = np.linalg.inv(hessian + RIDGE * np.eye(len(theta)))
        lower, upper = self.bounds(k)
        draws = np.clip(rng.multivariate_normal(theta, (cov + cov.T) / 2, DRAWS, check_valid="ignore"), lower, upper)
        band = lambda v, mid: [float(np.quantile(v, 0.05)), float(mid), float(np.quantile(v, 0.95))]
        fields = np.stack([self.field(d) for d in draws])
        point = describe(self.split(theta), float(self.log_time(theta)), self.threads)
        field = [band(fields[:, q], v) for q, v in enumerate(self.field(theta))]
        remaining = point["remaining"] if math.isfinite(point["remaining"]) else None
        return {"field": field, "jumps": point["jumps"], "h": band(draws[:, -2], theta[-2]),
                "t": band(self.log_time(draws), point["t"]), "front": [None, point["front"], None],
                "remaining": None if remaining is None else [None, remaining, None], "arrived": point["arrived"],
                "solves": self.solves, "breaks": k}


def describe(parts: tuple, lt: float, threads: int) -> dict:
    """Return the targets implied by a piecewise-constant fit, with the hit time from a full solve."""
    breaks, p, lh, _ = parts
    exponent = (list(breaks), list(p))
    h, t = 10 ** lh, 10 ** lt
    out = plap.solve_batch([(exponent, float(h))], [[float(t)]], cells=CELLS, threads=threads)
    cells = p[np.searchsorted(breaks, (np.arange(CELLS) + 0.5) / CELLS, side="right")]
    full = data.solve_fields(cells[None], np.array([h]), threads)
    hit = data.solved_hit(full, 0)
    marks = np.zeros(QUERIES)
    steps = breaks[np.abs(np.diff(p)) >= JUMP / 2]
    marks[np.minimum((steps * QUERIES).astype(int), QUERIES - 1)] = 1.0
    front = math.nan
    if out["ok"][0]:
        times = np.array([t])
        raw = out["fronts"][0]
        data.constrain_front(cells, h, times, raw)
        if math.isfinite(hit):
            raw = data.series_front(full["grid"][0], full["fronts"][0], times, hit, raw)
        front = float(raw[0])
    arrived = float(t >= hit) if math.isfinite(hit) else float(front >= 1.0)
    return {"lh": float(lh), "t": float(lt), "front": min(front, 1.0), "arrived": arrived, "jumps": marks.tolist(),
            "remaining": math.log10(hit - t) if math.isfinite(hit) and t < hit else math.nan}


def snapshot(batch: dict, i: int) -> dict:
    m = batch["mask"][i]
    scale = float(batch["scale"][i])
    return {"x": batch["x"][i, m].double().numpy(), "u": batch["v"][i, m].double().numpy() * scale,
            "noise": float(batch["level"][i]) or 1e-4 * scale, "scale": scale}


def subset(batch: dict, rows: list[int]) -> dict:
    idx = torch.tensor(rows, dtype=torch.long)
    return {key: ({k: v[idx] for k, v in value.items()} if isinstance(value, dict) else value[idx])
            for key, value in batch.items()}


def as_point(results: list[dict], batch: dict) -> dict:
    """Convert per-snapshot results to the tensors that evaluate.errors expects; h relative to the largest sample."""
    tensor = lambda key: torch.tensor([math.nan if r[key] is None else r[key] for r in results], dtype=torch.float32)
    point = {key: tensor(key) for key in ("t", "front", "remaining", "arrived", "field", "jumps")}
    point["h"] = tensor("lh") - torch.log10(batch["scale"].float())
    return point


def coverage(results: list[dict], targets: dict) -> dict:
    """Return 90 % interval coverage for the targets that carry quantiles."""
    seen = evaluate.seen(targets)
    out = {}
    for key, name in (("field_q", "field"), ("lh_q", "h"), ("t_q", "t"), ("front_q", "front")):
        if any(r.get(key) is None for r in results):
            continue
        q = torch.tensor([r[key] for r in results], dtype=torch.float32)
        y = targets[name]
        inside = (q[..., 0] <= y) & (y <= q[..., 2])
        keep = seen if name == "field" else (y < 1.0) if name == "front" else torch.ones_like(inside)
        out[name] = float(inside[keep].float().mean())
    return out


def regions(targets: dict) -> dict:
    """Mark the query points behind the true front, and those of snapshots before the front arrives."""
    behind = evaluate.seen(targets)
    return {"field": behind, "field_pre": behind & (targets["arrived"] < 0.5)[:, None]}


def prior_row(targets: dict) -> dict:
    """Return the p(x) errors of the prior median, which ignores the samples."""
    error = (PRIOR_P - targets["field"]).abs()
    out = {key: evaluate.median(error, keep) for key, keep in regions(targets).items()}
    return out | {"field_ahead": evaluate.median(error, ~evaluate.seen(targets)), "p": PRIOR_P}


def ratios(rival: torch.Tensor, network: torch.Tensor, targets: dict, seed: int = 0, draws: int = 2000) -> dict:
    """Return 5, 50 and 95 % bootstrap quantiles over resampled snapshots of the network's median p(x) error over a rival's."""
    rng = np.random.default_rng(seed)
    a, b = (network - targets["field"]).abs(), (rival - targets["field"]).abs()
    out = {}
    for key, keep in regions(targets).items():
        rows = torch.nonzero(keep.any(1))[:, 0]
        if len(rows) < 2:
            continue
        values = []
        for _ in range(draws):
            pick = rows[torch.from_numpy(rng.integers(0, len(rows), len(rows)))]
            mask = keep[pick]
            values.append(float(a[pick][mask].median() / b[pick][mask].median().clamp_min(1e-9)))
        out[key] = np.quantile(values, (0.05, 0.5, 0.95)).round(4).tolist()
    return out


class Cancelled(Exception):
    """Raised by a progress callback to abandon a computation."""


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, levels=(0.05, 0.5, 0.95)) -> np.ndarray:
    """Return weighted quantiles along the first axis, stacked on the last axis."""
    flat = values.reshape(len(values), -1)
    order = np.argsort(flat, axis=0)
    cum = np.cumsum(weights[order], axis=0)
    cum /= cum[-1]
    sorted_ = np.take_along_axis(flat, order, 0)
    picks = [np.take_along_axis(sorted_, np.minimum((cum < q).sum(0), len(flat) - 1)[None], 0)[0] for q in levels]
    return np.stack(picks, -1).reshape(*values.shape[1:], len(levels))


def summarize(weights: np.ndarray, field: np.ndarray, jumps: np.ndarray, lh: np.ndarray, lt: np.ndarray,
              front: np.ndarray, remaining: np.ndarray | None = None) -> dict:
    """Return weighted 90 % ranges and medians in the playground format; h and t in log10."""
    w = weights / weights.sum()
    q = lambda v: weighted_quantiles(v, w).round(5).tolist()
    arrived = front >= 1.0
    out = {"field": q(field), "jumps": (w @ jumps).round(4).tolist(), "h": q(lh), "t": q(lt), "front": q(np.minimum(front, 1.0)),
           "arrived": float(w[arrived].sum()), "remaining": None}
    if remaining is not None and (~arrived).any() and w[~arrived].sum() > 0:
        out["remaining"] = weighted_quantiles(remaining[~arrived], w[~arrived]).round(5).tolist()
    return out


def log_h_range(noise: float) -> tuple[float, float]:
    """Condition log boundary values on a disclosed Gaussian scale."""
    if not math.isfinite(noise) or noise <= 0:
        raise ValueError("expected positive Gaussian noise")
    lo, hi = data.TRAIN.sigma
    bounds = max(LOG_H[0], math.log10(noise / hi)), min(LOG_H[1], math.log10(noise / lo))
    if bounds[0] >= bounds[1]:
        raise ValueError("noise outside the training support")
    return bounds


def time_mass(grid: np.ndarray, fronts: np.ndarray, hit: float) -> np.ndarray:
    """Integrate the front and log time intervals assigned to each stored grid point."""
    s = data.TRAIN
    mass = np.zeros_like(grid)
    i = int(np.argmax(fronts >= 1))
    if i:
        front, first = np.unique(fronts[:i], return_index=True)
        mid = np.clip((front[1:] + front[:-1]) / 2, *s.zeta)
        mass[first] = s.pre * np.diff(np.r_[s.zeta[0], mid, s.zeta[1]]) / (s.zeta[1] - s.zeta[0])
    lo, hi = hit * np.array(s.late)
    begin = max(i, np.searchsorted(grid, lo))
    end = np.searchsorted(grid, hi, side="right")
    if begin >= end:
        raise ValueError("the time grid misses the late sampling window")
    lt = np.log(grid[begin:end])
    edges = np.r_[math.log(lo), (lt[1:] + lt[:-1]) / 2, math.log(hi)]
    mass[begin:end] = (1 - s.pre if i else 1.0) * np.diff(edges) / math.log(hi / lo)
    return mass


def grid_profiles(fields: np.ndarray, h: np.ndarray, lt: np.ndarray, threads: int) -> tuple:
    """Evaluate quantized profiles with uniform auxiliary log times inside each grid cell."""
    if len(h) > 32:
        blocks = [grid_profiles(fields[a:a + 32], h[a:a + 32], lt[a:a + 32], threads) for a in range(0, len(h), 32)]
        return tuple(np.concatenate(parts) for parts in zip(*blocks))
    out = data.solve_fields(fields, h, threads)
    index = np.zeros(len(h), int)
    density = np.full(len(h), -np.inf)
    for r in np.flatnonzero(out["ok"]):
        grid, fronts = out["grid"][r], out["fronts"][r]
        mass = time_mass(grid, fronts, data.solved_hit(out, r))
        start = math.log10(grid[0])
        width = (math.log10(grid[-1]) - start) / (len(grid) - 1)
        k = round((lt[r] - start) / width)
        index[r] = np.clip(k, 0, len(grid) - 1)
        if 0 <= k < len(grid) and mass[k] > 0:
            density[r] = math.log(mass[k] / width)
    rows = np.arange(len(h)), index
    u = decode(torch.from_numpy(data.encode(out["u"][rows]))).double().numpy() * h[:, None]
    return u, density, out["fronts"][rows], np.log10(np.where(out["ok"], out["grid"][rows], 1.0))


def piece_column(piece: int, field: int) -> int:
    return 1 + MAX_JUMPS + len(PIECE) * piece + field


def strip(theta: np.ndarray) -> np.ndarray:
    """Return field parameters without the values that each piece's kind does not use."""
    out = theta.copy()
    for j in range(MAX_JUMPS + 1):
        kind = out[..., piece_column(j, 0)]
        out[..., piece_column(j, 2)] = np.where(kind == 1, out[..., piece_column(j, 2)], np.nan)
        for f in (3, 4, 5):
            out[..., piece_column(j, f)] = np.where(kind == 2, out[..., piece_column(j, f)], np.nan)
    return out


class Fields:
    """Represent fixed-count particles with auxiliary values for inactive parameters."""

    def __init__(self, jumps: int, log_h: tuple[float, float] = LOG_H):
        self.log_h = log_h
        self.jumps = jumps
        self.weight = math.log(data.TRAIN.jumps[jumps] / sum(data.TRAIN.jumps))
        self.kinds = [piece_column(j, 0) for j in range(jumps + 1)]
        self.moving = [*range(1, 1 + jumps), *(piece_column(j, f) for j in range(jumps + 1) for f in range(1, len(PIECE))),
                       THETA, THETA + 1]

    def fill(self, rng, z: np.ndarray) -> np.ndarray:
        """Draw the unset values of used pieces from their prior."""
        for j in range(self.jumps + 1):
            for f, (a, b) in enumerate(SUPPORTS, start=1):
                c = piece_column(j, f)
                missing = np.isnan(z[:, c])
                z[missing, c] = rng.uniform(a, b, int(missing.sum()))
        return z

    def draw(self, rng, count: int) -> np.ndarray:
        """Draw fields and log10 h from the training prior with fractional break cells; log10 t is zero."""
        z = np.zeros((count, THETA + 2))
        z[:, :THETA] = [data.draw_field(rng, data.TRAIN, jumps=self.jumps)[2] for _ in range(count)]
        z[:, 1:1 + self.jumps] += rng.random((count, self.jumps))
        z[:, THETA] = rng.uniform(*self.log_h, count)
        return self.fill(rng, z)

    def field(self, z: np.ndarray, x: np.ndarray | None = None) -> np.ndarray:
        cells = data.build_field(z[:, :THETA])
        return cells if x is None else cells[:, np.minimum((x * CELLS).astype(int), CELLS - 1)]

    def marks(self, z: np.ndarray) -> np.ndarray:
        """Mark the query cells that contain a break."""
        out = np.zeros((len(z), QUERIES))
        for b in np.floor(z[:, 1:1 + self.jumps]).T:
            out[np.arange(len(z)), np.minimum((b / CELLS * QUERIES).astype(int), QUERIES - 1)] = 1.0
        return out

    def log_prior(self, z: np.ndarray) -> np.ndarray:
        """Return the prior log density of fields and log10 h without the time density."""
        inside = (z[:, THETA] >= self.log_h[0]) & (z[:, THETA] <= self.log_h[1])
        return np.where(inside, data.log_prior(z[:, :THETA]) - math.log(self.log_h[1] - self.log_h[0]), -np.inf)

    def pseudo(self, z: np.ndarray) -> np.ndarray:
        """Return the prior log density of the values that the pieces' kinds do not use."""
        full, used = data.log_prior(z[:, :THETA]), data.log_prior(strip(z[:, :THETA]))
        return np.subtract(full, used, out=np.full_like(full, -np.inf), where=np.isfinite(full) & np.isfinite(used))


class Proposal:
    """The network's joint density, samples and log10 σ(x)/h at the query points for one snapshot."""

    def __init__(self, net: Network, snap: dict):
        self.net = net
        x = torch.tensor(snap["x"][None])
        batch = data.inputs(x, torch.tensor(snap["u"][None]), torch.ones_like(x, dtype=torch.bool))
        self.log_scale = math.log10(float(batch["scale"][0]))
        self.mask = batch["mask"]
        with torch.no_grad():
            self.memory = net.encode(batch["x"], batch["v"], batch["mask"], batch["scale"])
            out = net(batch["x"], batch["v"], batch["mask"], batch["scale"])
        self.noise = float(quantiles(out["noise"].float(), net.axes["noise"])[0, 1]) if "noise" in out else None
        constant = np.full(QUERIES, -4.0 if self.noise is None else self.noise)
        self.spread = quantiles(out["sigma"].float(), SPREAD)[0, :, 1].double().numpy() if "sigma" in out else constant

    def draw(self, rng, count: int, jumps: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Draw particles and their network log densities, given the jump count when set."""
        gen = torch.Generator().manual_seed(int(rng.integers(1 << 62)))
        values, log_q = self.net.sample(self.memory, self.mask, count, gen, jumps)
        values = values[0].double().numpy()
        values[:, THETA] += self.log_scale
        return values, log_q[0].double().numpy()

    def log_density(self, z: np.ndarray, conditional: bool) -> np.ndarray:
        values = torch.tensor(z, dtype=torch.float32)
        values[:, 1:1 + MAX_JUMPS] = values[:, 1:1 + MAX_JUMPS].floor()
        values[:, THETA] -= self.log_scale
        n = len(z)
        with torch.no_grad():
            out = self.net.log_q(self.memory.expand(n, -1, -1), self.mask.expand(n, -1), values, conditional)
        return out.double().numpy()


def systematic(rng, w: np.ndarray) -> np.ndarray:
    """Return systematic resampling indices for normalized weights."""
    n = len(w)
    return np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n), n - 1)


class Posterior:
    """Temper the Gaussian likelihood across jump counts with a disclosed noise scale."""

    def __init__(self, snap: dict, threads: int, rng, particles: int = 128, moves: float = 3.0, stages: int = 250,
                 sweeps: int = 60, report=None, proposal: Proposal | None = None):
        self.snap, self.threads, self.rng = snap, threads, rng
        self.log_h = log_h_range(snap["noise"])
        self.particles, self.moves, self.stages, self.sweeps = particles, moves, stages, sweeps
        self.report = report or (lambda **_: None)
        self.proposal = proposal
        self.solves = 0
        self.counts = {name: [0, 0] for name in ("walk", "kind")}

    def evaluate(self, model: Fields, z: np.ndarray, network: bool = False) -> tuple:
        """Evaluate the likelihood and prior at discrete simulation times."""
        ll, prior = np.full(len(z), -np.inf), model.log_prior(z)
        net, front, lt = np.full_like(ll, -np.inf), np.zeros_like(ll), np.zeros_like(ll)
        valid = np.isfinite(prior) & np.isfinite(z[:, -1])
        prior[~valid] = -np.inf
        if valid.any():
            self.report(solves=self.solves)
            v = z[valid]
            u, density, front[valid], lt[valid] = grid_profiles(model.field(v), 10 ** v[:, THETA], v[:, -1], self.threads)
            self.solves += len(v)
            residual = (sample(u, self.snap["x"]) - self.snap["u"]) / self.snap["noise"]
            ll[valid] = -0.5 * (residual ** 2).sum(1)
            prior[valid] += density
            if network:
                net[valid] = self.proposal.log_density(v, True) + model.pseudo(v)
        ll[~np.isfinite(prior)] = -np.inf
        return ll, prior, net, front, lt

    def times(self, model: Fields, z: np.ndarray) -> np.ndarray:
        """Sample stored times with uniform jitter within each log time cell."""
        solved = data.solve_fields(model.field(z), 10 ** z[:, THETA], self.threads)
        self.solves += len(z)
        for r in np.flatnonzero(solved["ok"]):
            grid = solved["grid"][r]
            k, _ = data.select(self.rng, data.TRAIN, grid, solved["fronts"][r], 1, earliest=solved["earliest"][r])
            width = math.log10(grid[-1] / grid[0]) / (len(grid) - 1)
            z[r, -1] = math.log10(grid[k[0]]) + width * self.rng.uniform(-0.5, 0.5)
        return z[solved["ok"]]

    def network(self, model: Fields, count: int) -> np.ndarray:
        values, _ = self.proposal.draw(self.rng, count, model.jumps)
        values[:, 1:1 + model.jumps] += self.rng.random((count, model.jumps))
        return model.fill(self.rng, values)

    def initial(self, model: Fields) -> np.ndarray:
        """Draw particles from the prior."""
        out = np.empty((0, THETA + 2))
        while len(out) < self.particles:
            self.report(solves=self.solves)
            out = np.vstack([out, self.times(model, model.draw(self.rng, self.particles - len(out)))])
        return out

    def share(self, model: Fields) -> float | None:
        """Return the effective sample share of network draws weighted by prior times likelihood over their density."""
        if self.proposal is None:
            return None
        z = self.network(model, self.particles)
        ll, prior, net, _, _ = self.evaluate(model, z, network=True)
        with np.errstate(invalid="ignore", over="ignore"):
            logw = ll + prior - model.weight - net
            logw[~np.isfinite(logw)] = -np.inf
        if not np.isfinite(logw).any():
            return 0.0
        w = np.exp(logw - logw[np.isfinite(logw)].max())
        return float(w.sum() ** 2 / (w * w).sum() / len(w))

    def propose(self, model: Fields, z: np.ndarray, kind: str, cov: np.ndarray, scale: float) -> np.ndarray:
        n = len(z)
        proposal = z.copy()
        if kind == "kind":
            column = np.array(model.kinds)[self.rng.integers(len(model.kinds), size=n)]
            proposal[np.arange(n), column] = (z[np.arange(n), column] + self.rng.integers(1, 3, n)) % 3
            return proposal
        proposal[:, model.moving] += self.rng.multivariate_normal(np.zeros(len(model.moving)), cov * scale, n)
        for j in range(model.jumps + 1):
            proposal[:, piece_column(j, 5)] %= 2 * math.pi
        return proposal

    def mutate(self, model: Fields, state: list, beta: float, scale: float) -> float:
        """Move the particles with random walks and kind switches at a tempering exponent; return the walk scale."""
        z = state[0]
        n = len(z)
        cov = np.cov(z[:, model.moving].T) + np.diag(np.full(len(model.moving), 1e-10))
        moved = np.zeros(n)
        for i in range(self.sweeps):
            kind = "kind" if i % 4 == 3 else "walk"
            proposal = self.propose(model, z, kind, cov, scale)
            fresh = (proposal, *self.evaluate(model, proposal))
            with np.errstate(invalid="ignore", over="ignore"):
                log_ratio = fresh[2] + beta * fresh[1] - state[2] - beta * state[1]
                accept = np.log(self.rng.random(n)) < np.nan_to_num(log_ratio, nan=-np.inf)
            for current, new in zip(state, fresh):
                current[accept] = new[accept]
            self.counts[kind][0] += int(accept.sum())
            self.counts[kind][1] += n
            if kind == "walk":
                moved += accept
                rate = accept.mean()
                scale *= 1.3 if rate > 0.35 else 0.7 if rate < 0.15 else 1.0
            if moved.mean() >= self.moves and np.quantile(moved, 0.1) >= 1:
                break
        return scale

    def temper(self, model: Fields, done: list) -> tuple:
        """Return particles, their fronts, the log evidence of one jump count, the proposal's effective sample share and
        the stage count with the final tempering exponent."""
        share = self.share(model)
        z = self.initial(model)
        state = [z, *self.evaluate(model, z)]
        n, beta, log_z = len(z), 0.0, model.weight
        scale = 2.38 ** 2 / len(model.moving)

        def weights(b):
            w = (b - beta) * state[1]
            w = np.where(np.isfinite(w), w, -np.inf)
            top = w[np.isfinite(w)].max()
            return np.exp(w - top), top

        def ess(b):
            w, _ = weights(b)
            return w.sum() ** 2 / (w * w).sum()

        if not np.isfinite(state[1]).any():
            raise RuntimeError("no particle explains the samples")
        stage = 0
        while beta < 1.0 and stage < self.stages:
            stage += 1
            if ess(1.0) >= n / 2:
                nxt = 1.0
            else:
                lo, hi = beta, 1.0
                for _ in range(50):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if ess(mid) >= n / 2 else (lo, mid)
                nxt = max(lo, beta + 1e-12)
            w, top = weights(nxt)
            log_z += top + math.log(w.mean())
            pick = systematic(self.rng, w / w.sum())
            state, beta = [s[pick] for s in state], nxt
            scale = self.mutate(model, state, beta, scale)
            self.report(solves=self.solves, partial=self.summary([(model, self.centres(state), state[4], 0.0, share, {})]),
                        note=f"{len(done) + 1} of {MAX_JUMPS + 1} jump counts ({model.jumps} jumps), stage {stage}, "
                             f"tempering {beta:.3g}")
        if beta >= 1.0:
            self.moves *= 2
            self.mutate(model, state, beta, scale)
            self.moves /= 2
        return self.centres(state), state[4], log_z, share, {"stages": stage, "beta": beta}

    @staticmethod
    def centres(state: list) -> np.ndarray:
        z = state[0].copy()
        z[:, -1] = state[5]
        return z

    def summary(self, parts: list) -> dict:
        """Mix (model, particles, fronts, log evidence, share, info) entries by their posterior probabilities."""
        logs = np.array([z for _, _, _, z, _, _ in parts])
        probs = np.exp(logs - logs.max())
        probs /= probs.sum()
        w = np.concatenate([np.full(len(t), p / len(t)) for (_, t, *_), p in zip(parts, probs)])
        cat = lambda fn: np.concatenate([fn(m, t) for m, t, *_ in parts])
        out = summarize(w, cat(lambda m, t: m.field(t, QUERY_X)), cat(lambda m, t: m.marks(t)), cat(lambda m, t: t[:, THETA]),
                        cat(lambda m, t: t[:, THETA + 1]), np.concatenate([f for _, _, f, *_ in parts]))
        models = np.zeros(MAX_JUMPS + 1)
        for (m, *_), p in zip(parts, probs):
            models[m.jumps] = p
        unique = []
        for model, z, *_ in parts:
            active = strip(z[:, :THETA])
            active[:, 1:1 + model.jumps] = np.floor(active[:, 1:1 + model.jumps])
            rows = np.column_stack((np.nan_to_num(active, nan=-1.0), z[:, THETA:]))
            unique.append(len(np.unique(rows, axis=0)) / len(rows))
        infos = [info for *_, info in parts]
        shares = [s for *_, s, _ in parts]
        return out | {"models": models.round(4).tolist(), "proposal": None if None in shares else float(np.dot(probs, shares)),
                      "unique": float(np.dot(probs, unique)), "stages": [i.get("stages") for i in infos],
                      "converged": all(i.get("beta", 0.0) >= 1.0 for i in infos)}

    def run(self) -> dict:
        done = []
        for jumps in range(MAX_JUMPS + 1):
            model = Fields(jumps, self.log_h)
            done.append((model, *self.temper(model, done)))
        rates = {name: a / b if b else None for name, (a, b) in self.counts.items()}
        return self.summary(done) | {"solves": self.solves, "acceptance": rates["walk"], "rates": rates}


def check(proposal: Proposal, snap: dict, count: int, threads: int, rng) -> dict:
    """Score discrete-time weights and residuals at the proposed times."""
    values, log_q = proposal.draw(rng, count, None)
    theta, lh, lt = values[:, :THETA], values[:, THETA], values[:, THETA + 1]
    prior = data.log_prior(theta)
    try:
        lo, hi = log_h_range(snap["noise"])
    except ValueError:
        prior[:] = -np.inf
    else:
        prior += np.where((lh >= lo) & (lh <= hi), -math.log(hi - lo), -np.inf)
    fields, h = data.build_field(theta), 10 ** lh
    logw = np.full(count, -np.inf)
    valid = np.isfinite(prior) & np.isfinite(log_q)
    if valid.any():
        u, density, _, _ = grid_profiles(fields[valid], h[valid], lt[valid], threads)
        r = sample(u, snap["x"]) - snap["u"]
        ll = -0.5 * ((r / snap["noise"]) ** 2).sum(1)
        logw[valid] = prior[valid] + density + ll - log_q[valid]
        logw[~np.isfinite(logw)] = -np.inf
    share = 0.0
    if np.isfinite(logw).any():
        w = np.exp(logw - logw[np.isfinite(logw)].max())
        share = float(w.sum() ** 2 / (w * w).sum() / count)
    local = 10 ** np.maximum(np.interp(snap["x"], QUERY_X, proposal.spread), -4.0)
    out = plap.solve_batch(data.problems(fields, h), (10 ** lt[:, None]).tolist(), cells=CELLS, threads=threads)
    r = sample(out["u"][:, 0], snap["x"]) - snap["u"]
    sigma = local[None] * h[:, None]
    misfit = np.where(out["ok"], ((r / sigma) ** 2).mean(1), np.inf)
    return {"ess": share, "misfit": float(np.log10(max(np.median(misfit), 1e-12)))}


class BankPosterior:
    """Training bank as a prior sample: every stored profile weighted by its likelihood under known Gaussian noise."""

    def __init__(self, bank, chunk: int = 1 << 18):
        bank = bank.latest()
        self.bank, self.chunk = bank, chunk
        self.times = bank.t.shape[1]
        self.cells = bank.cells
        self.flat = bank.u.view(-1, self.cells + 1)
        self.quant = quantization(bank.u)
        self.h = bank.h.repeat_interleave(self.times).float()
        t, hit = bank.t.reshape(-1).double(), bank.hit.double().repeat_interleave(self.times)
        front = bank.front.reshape(-1).double().clamp(max=1.0)
        self.before, self.arrived = t < hit, front >= 1.0
        self.jumps = bank.jumps.double()
        self.values = {"h": evaluate.Sorted(torch.log10(bank.h.double())), "t": evaluate.Sorted(torch.log10(t)),
                       "front": evaluate.Sorted(front), "remaining": evaluate.Sorted(torch.log10((hit - t)[self.before].clamp_min(1e-300))),
                       "field": evaluate.Sorted(bank.field[:, bank.query_cells()].double())}

    def run(self, x: np.ndarray, u: np.ndarray, noise: float, report=None) -> dict:
        report = report or (lambda **_: None)
        n = len(x)
        cells = self.cells
        cell = np.minimum((x * cells).astype(int), cells - 1)
        cols, inverse = np.unique(np.r_[cell, cell + 1], return_inverse=True)
        mix = np.zeros((len(cols), n))
        np.add.at(mix, (inverse[:n], np.arange(n)), 1 - (x * cells - cell))
        np.add.at(mix, (inverse[n:], np.arange(n)), x * cells - cell)
        mix, cols, obs = torch.tensor(mix, dtype=torch.float32), torch.tensor(cols), torch.tensor(u, dtype=torch.float32)
        rows, parts = self.flat.shape[0], []
        for start in range(0, rows, self.chunk):
            report(note=f"{start / rows:.0%} of {rows:,} stored profiles")
            h = self.h[start:start + self.chunk]
            pred = (decode(self.flat[start:start + self.chunk].index_select(1, cols)) @ mix) * h[:, None]
            var = noise ** 2 + (self.quant * h.double()) ** 2
            parts.append(-0.5 * ((pred - obs) ** 2).sum(1).double() / var - 0.5 * n * torch.log(var))
        logw = torch.cat(parts)
        lo, hi = log_h_range(noise)
        lh = torch.log10(self.bank.h.double()).repeat_interleave(self.times)
        logw[(lh < lo) | (lh > hi)] = -torch.inf
        if not torch.isfinite(logw).any():
            raise ValueError("no stored boundary value supports this noise scale")
        w = torch.exp(logw - logw.logsumexp(0))
        fields = w.view(-1, self.times).sum(1)
        q = lambda name, by: self.values[name].quantiles(by).round(decimals=5).tolist()
        early = w[self.before]
        return {"field": q("field", fields), "jumps": (fields @ self.jumps).round(decimals=4).tolist(), "h": q("h", fields),
                "t": q("t", w), "front": q("front", w), "arrived": float(w[self.arrived].sum()),
                "remaining": q("remaining", early) if float(early.sum()) > 1e-12 else None,
                "ess": float(torch.exp(2 * logw.logsumexp(0) - (2 * logw).logsumexp(0))), "rows": rows}


def stored_form(summary: dict, scale: float) -> dict:
    """Convert a playground-format summary to the per-snapshot entries that as_point and coverage read."""
    remaining, front = summary.get("remaining"), summary["front"]
    keep = ("acceptance", "solves", "proposal", "unique", "converged", "stages", "breaks", "models")
    return {"lh": summary["h"][1], "t": summary["t"][1], "front": front[1],
            "remaining": remaining[1] if remaining and remaining[1] is not None else math.nan,
            "arrived": float(summary["arrived"] > 0.5), "field": [q[1] for q in summary["field"]], "jumps": summary["jumps"],
            "field_q": summary["field"], "lh_q": [v - math.log10(scale) for v in summary["h"]], "t_q": summary["t"],
            "front_q": None if front[0] is None else front} | {k: summary.get(k) for k in keep}


class Comparison:
    """Runs the solver references and the network checks on fixed snapshots and writes strong.json next to the run;
    results that do not depend on the network are cached for every run."""

    def __init__(self, args):
        self.args = args
        self.progress = Progress()
        self.progress.update(note="Loading the test sets and the checkpoint.")
        self.root = Path(args.runs) / args.run
        key = observation_key(GAUSSIAN, data.CALIBRATION)
        self.cache = self.root / "strong" / key
        self.shared = Path(args.runs) / ".reference" / key
        self.cache.mkdir(parents=True, exist_ok=True)
        self.shared.mkdir(parents=True, exist_ok=True)
        quiet = lambda *_: None
        self.sets = {key: fixed_set(Path(args.runs), scenario, 2048, set_seed(key), args.threads, "cpu", quiet)
                     for key, scenario in data.SINGLE.items()}
        self.calibration = calibration_set(Path(args.runs), 2048, args.threads, "cpu", quiet)
        self.gaussian = fixed_set(Path(args.runs), GAUSSIAN, 2048, 0, args.threads, "cpu", quiet)
        self.titles = {key: s.title for key, s in data.SINGLE.items()}
        self.report = {"started": time.time(), "status": "running", "version": VERSION, "threads": args.threads, "sets": {}}
        self.state = self.checkpoint()
        self.net = Network.load(self.state)
        self.plan = self.stages()
        self.timing = {kind: [] for kind in SECONDS}
        self.current, self.last = None, time.perf_counter()
        self.tick()

    def stages(self) -> dict[str, tuple[str, str, bool, int, str]]:
        """Map every cache name to its part, kind of work, sharing, snapshot count and set title."""
        title = lambda key: self.titles.get(key, "Calibration")
        plan = {f"bench-{VERSION}-{self.tag(key)}": ("bench", "bench", True, self.args.bench, title(key)) for key in BENCH}
        if self.net.joint is not None:
            plan |= {f"check-{VERSION}-{self.tag(key)}-{self.state['step']}": ("checks", "checks", False, self.args.checks, title(key))
                     for key in ("calibration", *self.sets)}
        plan |= {f"posterior-{VERSION}-{self.state['step']}": ("posterior", "posterior", False, self.args.mcmc, "Gaussian"),
                 f"fit-{VERSION}-gaussian": ("posterior", "fit", True, self.args.mcmc, "Gaussian, fit")}
        return plan | {f"fit-{VERSION}-{self.tag(key)}": ("fit", "fit", True, self.args.count, title(key)) for key in data.SINGLE}

    def begin(self, name: str) -> None:
        self.current = name
        self.last = time.perf_counter()
        self.tick()

    def tick(self, name: str | None = None) -> None:
        """Count the stored snapshots per part and set and estimate the time left from the seconds per snapshot."""
        if name in self.plan:
            now = time.perf_counter()
            self.timing[self.plan[name][1]].append(now - self.last)
            self.last = now
        done = {name: min(len(self.stored(name, shared)), count) for name, (_, _, shared, count, _) in self.plan.items()}
        cost = lambda kind: float(np.median(self.timing[kind])) if self.timing[kind] else SECONDS[kind] * 6 / self.args.threads
        parts = []
        for part, label in PARTS.items():
            names = [name for name, entry in self.plan.items() if entry[0] == part]
            if not names:
                continue
            own = [(self.plan[name], done[name]) for name in names]
            current = self.current in names
            sets = " · ".join(f"{entry[4]} {d}/{entry[3]}" for entry, d in own)
            open_sets = [f"{entry[4]} {d}/{entry[3]}" for entry, d in own if d < entry[3]]
            detail = (f"now: {self.plan[self.current][4]} {done[self.current]}/{self.plan[self.current][3]}" if current
                      else f"next: {open_sets[0]}" if open_sets else f"{len(names)} sets")
            parts.append({"name": label, "done": sum(d for _, d in own), "total": sum(e[3] for e, _ in own),
                          "eta": sum((e[3] - d) * cost(e[1]) for e, d in own), "current": current, "detail": detail,
                          "sets": sets})
        self.progress.update(done=sum(done.values()), total=sum(e[3] for e in self.plan.values()), unit="snapshots",
                             eta=sum(p["eta"] for p in parts), parts=parts)

    def stop_point(self, **_) -> None:
        self.progress.check()

    @staticmethod
    def tag(key: str) -> str:
        """Return a cache name part that changes with a test set's observations and seed."""
        return key if key not in data.TESTS else f"{key}-{observation_key(data.TESTS[key])}-{set_seed(key)}"

    def stored(self, name: str, shared: bool = False) -> list:
        path = (self.shared if shared else self.cache) / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else []

    def store(self, name: str, results: list, shared: bool = False):
        write_json((self.shared if shared else self.cache) / f"{name}.json", results)
        self.tick(name)

    def checkpoint(self) -> dict:
        for _ in range(5):
            try:
                return torch.load(self.root / "state.pt", map_location="cpu")
            except (RuntimeError, EOFError):
                time.sleep(3)
        return torch.load(self.root / "state.pt", map_location="cpu")

    def network(self, batch: dict) -> tuple[dict, torch.Tensor]:
        """Return the network's metrics on a batch and its median p(x) at the query points."""
        start = time.perf_counter()
        calibration = self.state.get("calibration") or {}
        result = evaluate.metrics(self.net, batch, calibration.get("curve"), calibration.get("threshold"))
        result["seconds"] = (time.perf_counter() - start) / batch["x"].shape[0]
        result["step"] = self.state["step"]
        _, pred = evaluate.predict(self.net, batch)
        return result, pred["field"][..., 1]

    def publish(self, note: str, status: str | None = None):
        self.report.update(note=note, updated=time.time(), **({"status": status} if status else {}))
        write_json(self.root / "strong.json", self.report)
        self.progress.update(note=note)
        if status is None:
            self.progress.check()

    def score(self, results: list, part: dict) -> dict:
        """Return a method's errors, coverage and cost, and the network's errors relative to it."""
        point = as_point(results, part)
        network, field = self.network(part)
        method = evaluate.finite(evaluate.errors(point, part["targets"])) | {"cover": coverage(results, part["targets"])}
        for key in ("seconds", "solves"):
            values = [r[key] for r in results if r.get(key) is not None]
            method[key] = float(np.mean(values)) if values else None
        return {"count": len(results), "method": method, "network": network, "prior": prior_row(part["targets"]),
                "ratio": ratios(point["field"], field, part["targets"])}

    def knots(self, key: str, count: int, estimated: bool) -> dict:
        """Fit free breaks to the first snapshots of a set, with the true noise level or one estimated from the samples."""
        batch, name = self.sets[key], f"{'bench' if estimated else 'fit'}-{VERSION}-{self.tag(key)}"
        self.begin(name)
        results = self.stored(name, shared=True)
        for i in range(len(results), count):
            self.publish(f"{'Fit without oracle knowledge' if estimated else 'Fit with the true noise level'} on "
                         f"{self.titles[key]}: snapshot {i + 1} of {count}.")
            snap = snapshot(batch, i)
            noise = noise_estimate(snap["x"], snap["u"]) if estimated else snap["noise"]
            start = time.perf_counter()
            fit = Knots(snap["x"], snap["u"], noise, self.args.threads, report=self.stop_point)
            summary = fit.summary(fit.run())
            results.append(stored_form(summary, snap["scale"]) | {"seconds": time.perf_counter() - start, "noise": noise})
            self.store(name, results, shared=True)
        return self.score(results, subset(batch, list(range(len(results)))))

    def sample_set(self):
        """Sample the posterior of the first Gaussian-noise snapshots, from the network's proposal if any."""
        batch = self.gaussian
        name = f"posterior-{VERSION}-{self.state['step']}"
        self.begin(name)
        results = self.stored(name)
        for i in range(len(results), self.args.mcmc):
            self.current = name
            snap = snapshot(batch, i)
            start = time.perf_counter()
            proposal = Proposal(self.net, snap) if self.net.joint is not None else None

            def report(note: str | None = None, **_):
                if note:
                    self.publish(f"Posterior reference: snapshot {i + 1} of {self.args.mcmc}; {note}.")
                self.progress.check()

            rng = np.random.default_rng((7, i))
            result = Posterior(snap, self.args.threads, rng, proposal=proposal, report=report).run()
            results.append(stored_form(result, snap["scale"]) | {"seconds": time.perf_counter() - start})
            self.store(name, results)
            self.score_posterior(results)
        self.score_posterior(results)

    def score_posterior(self, results: list):
        if not results:
            return
        rows = [i for i, r in enumerate(results) if r.get("converged")]
        if not rows:
            self.report["mcmc"] = {"count": 0, "attempts": len(results), "method": {"converged": 0.0}}
            return
        part = subset(self.gaussian, rows)
        self.begin(f"fit-{VERSION}-gaussian")
        fits = self.stored(f"fit-{VERSION}-gaussian", shared=True)
        for i in range(len(fits), len(results)):
            snap = snapshot(self.gaussian, i)
            fit = Knots(snap["x"], snap["u"], snap["noise"], self.args.threads, report=self.stop_point)
            fits.append(stored_form(fit.summary(fit.run()), snap["scale"]))
            self.store(f"fit-{VERSION}-gaussian", fits, shared=True)
        attempts = len(results)
        results = [results[i] for i in rows]
        entry = self.score(results, part)
        entry["attempts"] = attempts
        truth = data.truths(part)
        entry["told"], field = self.network(part | {"facts": data.fact_inputs(truth, data.reference_stated(truth))})
        entry["told_ratio"] = ratios(as_point(results, part)["field"], field, part["targets"])
        fit = as_point([fits[i] for i in rows], part)
        entry["method"] |= {k: float(np.median([r[k] for r in results if r.get(k) is not None]))
                            for k in ("proposal", "unique") if any(r.get(k) is not None for r in results)}
        entry["method"]["converged"] = len(rows) / attempts
        entry["fit"] = evaluate.finite(evaluate.errors(fit, part["targets"]))
        self.report["mcmc"] = entry

    def check_sets(self):
        """Score network samples on calibration and single-snapshot sets; flag misfits above calibration's 95 %."""
        if self.net.joint is None:
            return
        rng, rows = np.random.default_rng(11), range(self.args.checks)
        sets = {"calibration": self.calibration, **self.sets}
        found = {}
        for key, batch in sets.items():
            self.begin(f"check-{VERSION}-{self.tag(key)}-{self.state['step']}")
            results = self.stored(f"check-{VERSION}-{self.tag(key)}-{self.state['step']}")
            for i in rows[len(results):]:
                self.publish(f"Network checks on {self.titles.get(key, 'the calibration set')}: snapshot {len(results) + 1} of {len(rows)}.")
                snap = snapshot(batch, i)
                results.append(check(Proposal(self.net, snap), snap, self.args.samples, self.args.threads, rng))
                self.store(f"check-{VERSION}-{self.tag(key)}-{self.state['step']}", results)
            found[key] = results
        threshold = float(np.quantile([r["misfit"] for r in found["calibration"]], 0.95))
        self.report["checks"] = {"threshold": threshold, "samples": self.args.samples, "sets": {key: {
            "count": len(r), "ess": float(np.median([v["ess"] for v in r])),
            "flagged": float(np.mean([v["misfit"] > threshold for v in r]))} for key, r in found.items()}}

    def run(self):
        for key in BENCH:
            self.report.setdefault("bench", {})[key] = self.knots(key, self.args.bench, estimated=True)
        self.publish("Benchmark without oracle knowledge finished.")
        self.sample_set()
        self.publish("Posterior reference finished.")
        for key in data.SINGLE:
            self.report["sets"][key] = self.knots(key, self.args.count, estimated=False)
        self.check_sets()
        self.report["status"] = "finished"
        self.publish("All solver references finished.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare the network with solver-in-the-loop references.")
    parser.add_argument("run")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--count", type=int, default=32, help="snapshots per test set for the fit with the true noise level")
    parser.add_argument("--mcmc", type=int, default=32, help="Gaussian-noise snapshots for the posterior reference")
    parser.add_argument("--checks", type=int, default=64, help="snapshots per set for the network checks")
    parser.add_argument("--samples", type=int, default=32, help="network samples per snapshot for the checks")
    parser.add_argument("--bench", type=int, default=64, help="snapshots per set for the fit without oracle knowledge")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    comparison = None
    try:
        comparison = Comparison(args)
        comparison.run()
    except Stopped:
        if comparison is not None:
            done = comparison.progress.state.get("done", 0)
            comparison.publish(f"Stopped at {done:,} snapshots; every finished snapshot is saved and Continue resumes.", "stopped")
    except Exception as error:
        if comparison is not None:
            comparison.report["error"] = repr(error)
            comparison.publish(f"Failed: {error!r}; every finished snapshot is saved and Continue resumes.", "failed")
        raise


if __name__ == "__main__":
    main()
