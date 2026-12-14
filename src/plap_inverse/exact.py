import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import plap
from scipy import stats
from scipy.special import betaln, gammainc, gammaincc, gammaln, hyp1f1, logsumexp
import torch
import torch.nn.functional as F
from kit import Progress, Stopped, write_json

from . import data, evaluate
from .compare import as_point, coverage, ratios, sample, snapshot, subset, weighted_quantiles
from .data import CELLS, GRID, JUMP, QUERIES, QUERY_X, decode, encode
from .model import AXES, FIELD, SMOOTHING, Network, log_density
from .train import fixed_set, observation_key

VERSION = 5
WORLD = replace(data.GAUSSIAN, title="Constant p", note="Standard snapshots with one constant exponent and Gaussian "
                "noise of known level, never noise-free.", jumps=(1.0, 0.0, 0.0, 0.0), kinds=(1.0, 0.0, 0.0), clean=0.0)
JUMP_WORLD = replace(WORLD, title="One jump", note="Standard snapshots of two constant exponents with one jump and "
                     "Gaussian noise of known level, never noise-free.", jumps=(0.0, 1.0, 0.0, 0.0))
WORLDS = {"constant": WORLD, "jump": JUMP_WORLD}
SEED = 90
WORLD_FACTS = ("noise", "family", "level", "healthy", "calibrated", "equal", "labels", "law", "flat", "jumps")
LADDER = {"ht": ("Constant p, h and t stated", ("h", "t"), True, "constant"),
          "h": ("Constant p, h stated", ("h",), True, "constant"),
          "free": ("Constant p, h and t unknown", (), True, "constant"),
          "noise": ("Constant p, noise level unknown", (), False, "constant"),
          "jump-ht": ("One jump, h and t stated", ("h", "t"), True, "jump"),
          "jump-h": ("One jump, h stated", ("h",), True, "jump")}
P_LO, P_HI = data.P_TRAIN[0]
H_LO, H_HI = data.H_TRAIN[0]
S_LO, S_HI = WORLD.sigma
COARSE = 98
POINTS = 41
FINAL = 161
SPREAD = 8
BIN_ROWS = 32_768
LOCAL = 41
REFINED = 160
H_POINTS = 129
MARGIN = 40.0
KEEP = 30.0
TOLERANCE = 0.02
PASSES = 6
LEVELS = (0.05, 0.5, 0.95)
B_LO, B_HI = data.BREAKS
BREAK_CELLS = np.arange(B_LO, B_HI + 1)
FIRST = (12, 12, 12)
STARTS = 40
ITERATIONS = 15
STEPS = (1e-3, 1e-3, 0.05, 1e-4)
CELL_LIMIT = 24
BREADTH = 20.0
DRAWS = 600
ROUNDS = 6
TARGET = 300.0
DOF = 5
INFLATE = 1.5
FLOOR = 0.05
SPLIT = 0.01
SPLITS = 64
KEEP_SHARE = 0.4
ZOOMS = 3
CHUNK = 96
FINE = 25
FINE_LO = round((P_LO - FIELD.lo) / FIELD.width * FINE)
FINE_BINS = round((P_HI - P_LO) / FIELD.width * FINE)
FIRST_BINS = 194


def quantized(u: np.ndarray) -> np.ndarray:
    """Return profiles in units of h after the bank's 16-bit storage."""
    return decode(torch.from_numpy(encode(u))).double().numpy()


def binned_mass(values: np.ndarray, radius: np.ndarray, weights: np.ndarray, axis) -> np.ndarray:
    """Return the mass per bin of weighted values spread evenly over their radius."""
    offsets = np.linspace(-1.0, 1.0, SPREAD)
    total = weights.sum()
    mass = np.zeros(axis.bins)
    for start in range(0, len(values), BIN_ROWS):
        rows = slice(start, start + BIN_ROWS)
        spread = values[rows, None] + radius[rows, None] * offsets
        index = axis.position(torch.from_numpy(spread.ravel())).floor_().clamp_(0, axis.bins - 1).long().numpy()
        mass += np.bincount(index, weights=np.repeat(weights[rows] / total / SPREAD, SPREAD), minlength=axis.bins)
    return mass


def binned_scores(mass: np.ndarray, axis, truth: float) -> tuple[float, float]:
    """Return the binned log density at the truth, sharp and after the target smoothing."""
    mass = np.maximum(mass, 0.0)
    reach = int(math.ceil(6 * SMOOTHING))
    edges = np.arange(-reach, reach + 2) - 0.5
    cdf = 0.5 * (1 + np.vectorize(math.erf)(edges / (SMOOTHING * math.sqrt(2))))
    soft = np.convolve(mass, np.diff(cdf), mode="same")
    y = torch.tensor(truth, dtype=torch.float32)
    with np.errstate(divide="ignore"):
        score = lambda m: float(log_density(torch.tensor(np.log(m / m.sum()), dtype=torch.float32), axis, y))
        return score(mass), score(soft)


def binned(values: np.ndarray, radius: np.ndarray, weights: np.ndarray, axis, truth: float) -> tuple[float, float]:
    """Return the binned log density at the truth of weighted grid values."""
    return binned_scores(binned_mass(values, radius, weights, axis), axis, truth)


def below(values: np.ndarray, weights: np.ndarray, radius: np.ndarray, y: float) -> float:
    """Return the weighted share below y of values spread over their radius."""
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(radius > 0, np.clip((y - values + radius) / (2 * radius), 0.0, 1.0),
                        (values < y) + 0.5 * (values == y))
    return float((weights * part).sum() / weights.sum())


class Grid:
    """Estimate a constant exponent posterior with a continuous observation time prior."""

    def __init__(self, snap: dict, told: dict, threads: int, level: bool = True):
        self.x, self.u, self.sigma = snap["x"], snap["u"], snap["noise"]
        self.told, self.threads, self.level = told, threads, level
        self.ln_h = ((math.log(max(H_LO, self.sigma / S_HI)), math.log(min(H_HI, self.sigma / S_LO))) if level
                     else (math.log(H_LO), math.log(H_HI)))
        self.solves = 0

    def dense(self, ps: np.ndarray) -> list:
        """Solve each exponent at h = 1 on the training time grid; return its fronts and hit time in log10 τ."""
        out = data.solve_fields(np.repeat(ps[:, None], CELLS, 1), np.ones(len(ps)), self.threads)
        self.solves += len(ps)
        rows = []
        for r in range(len(ps)):
            if not out["ok"][r]:
                rows.append(None)
                continue
            grid, fronts = out["grid"][r], out["fronts"][r]
            hit = data.solved_hit(out, r)
            lt = np.log10(grid)
            rows.append({"lt": lt, "front": fronts, "hit": math.log10(hit),
                         "v": out["u"][r].astype(np.float64)})
        return rows

    def profiles(self, ps: np.ndarray, lt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve each exponent at h = 1 at its own log10 τ values (P, T); return profiles, fronts and validity."""
        out = plap.solve_batch([([float(p)] * CELLS, 1.0) for p in ps], (10 ** lt).tolist(), cells=CELLS,
                               threads=self.threads)
        self.solves += len(ps)
        return np.asarray(out["u"], dtype=np.float64), np.asarray(out["fronts"]), np.asarray(out["ok"])

    @staticmethod
    def pre_density(row: dict, lt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate the advancing front up to arrival and transform uniform positions to log times."""
        z0, z1 = data.TRAIN.zeta
        last = np.searchsorted(row["lt"], row["hit"])
        knots = np.r_[row["lt"][:last], row["hit"]]
        values = np.r_[row["front"][:last], 1.0]
        front = np.interp(lt, knots, values)
        if not last:
            return front, np.zeros_like(lt)
        i = np.clip(np.searchsorted(knots, lt, side="right") - 1, 0, last - 1)
        slope = np.diff(values)[i] / np.diff(knots)[i]
        active = (lt >= knots[0]) & (lt < row["hit"]) & (front >= z0) & (front < z1)
        return front, np.where(active, data.TRAIN.pre * slope / (z1 - z0), 0.0)

    @staticmethod
    def log_time(row: dict, lt: np.ndarray) -> np.ndarray:
        """Return the continuous approximation to the observation time log density."""
        pre, late = data.TRAIN.pre, data.TRAIN.late
        _, density = Grid.pre_density(row, lt)
        span = (row["hit"] + math.log10(late[0]), row["hit"] + math.log10(late[1]))
        density = density + np.where((lt >= span[0]) & (lt <= span[1]), (1 - pre) / (span[1] - span[0]), 0.0)
        with np.errstate(divide="ignore"):
            return np.log(density)

    def score(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Integrate profile likelihoods over unknown boundary heights in bounded batches."""
        if v.ndim == 3 and len(v) > 16:
            result = None
            for i in range(0, len(v), 16):
                block = self.score(v[i:i + 16])
                if result is None:
                    result = tuple(None if t is None else np.empty((len(v), *t.shape[1:]), dtype=t.dtype) for t in block)
                for dest, values in zip(result, block):
                    if dest is not None:
                        dest[i:i + 16] = values
            return result
        m = sample(quantized(v), self.x)
        if not self.level:
            return self.unknown_level(m)
        s2 = self.sigma ** 2
        a, b, c = (m * m).sum(-1) / s2, (m * self.u).sum(-1) / s2, float((self.u ** 2).sum()) / s2
        if "lh" in self.told:
            h = 10 ** self.told["lh"]
            return -0.5 * (c - 2 * b * h + a * h * h), None, None
        with np.errstate(divide="ignore", invalid="ignore"):
            best, sd = b / np.maximum(a, 1e-300), 1 / np.sqrt(np.maximum(a, 1e-300))
            lo = np.maximum(self.ln_h[0], np.log(np.maximum(best - 10 * sd, 1e-300)))
            hi = np.minimum(self.ln_h[1], np.log(np.maximum(best + 10 * sd, 1e-300)))
        empty = ~(hi > lo)
        hi = np.where(empty, lo + 1e-9, hi)
        k = np.linspace(0.0, 1.0, H_POINTS)
        ln_h = lo[..., None] + (hi - lo)[..., None] * k
        h = np.exp(ln_h)
        logf = -0.5 * (c - 2 * b[..., None] * h + a[..., None] * h * h)
        trap = np.full(H_POINTS, 1.0)
        trap[[0, -1]] = 0.5
        logw = logf + np.log(trap) + np.log((hi - lo) / (H_POINTS - 1))[..., None]
        top = np.where(np.isfinite(logw.max(-1, keepdims=True)), logw.max(-1, keepdims=True), 0.0)
        with np.errstate(divide="ignore"):
            total = top[..., 0] + np.log(np.exp(logw - top).sum(-1))
        return np.where(empty, -np.inf, total), ln_h, np.where(empty[..., None], -np.inf, logw)

    def unknown_level(self, m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Integrate the likelihood over log relative noise and log boundary height."""
        n = len(self.u)
        a, b, c = (m * m).sum(-1), (m * self.u).sum(-1), float((self.u ** 2).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            best = b / np.maximum(a, 1e-300)
            rest = np.maximum(c - b * best, 0)
            scale = np.maximum(np.sqrt(rest / n), np.clip(best, H_LO, H_HI) * S_LO)
            sd = scale / np.sqrt(np.maximum(a, 1e-300))
            lo = np.maximum(self.ln_h[0], np.log(np.maximum(best - 12 * sd, 1e-300)))
            hi = np.minimum(self.ln_h[1], np.log(np.maximum(best + 12 * sd, 1e-300)))
        empty = ~(hi > lo)
        hi = np.where(empty, lo + 1e-9, hi)
        ln_h = lo[..., None] + (hi - lo)[..., None] * np.linspace(0.0, 1.0, H_POINTS)
        h = np.exp(ln_h)
        r = rest[..., None] + a[..., None] * (h - best[..., None]) ** 2
        k = n / 2
        small = r / (2 * (h * S_HI) ** 2)
        large = r / (2 * (h * S_LO) ** 2)
        tail = small > k
        mass = gammainc(k, large) - gammainc(k, small)
        mass[tail] = gammaincc(k, small[tail]) - gammaincc(k, large[tail])
        with np.errstate(divide="ignore", invalid="ignore"):
            logf = gammaln(k) + k * (math.log(2) - np.log(r)) + np.log(mass) - math.log(2)
        near = large < 1
        if near.any():
            ratio = (S_LO / S_HI) ** n
            integral = hyp1f1(k, k + 1, -large[near]) - ratio * hyp1f1(k, k + 1, -small[near])
            logf[near] = np.log(integral / n) - n * np.log(h[near] * S_LO)
        trap = np.full(H_POINTS, 1.0)
        trap[[0, -1]] = 0.5
        logw = logf + np.log(trap) + np.log((hi - lo) / (H_POINTS - 1))[..., None]
        top = np.where(np.isfinite(logw.max(-1, keepdims=True)), logw.max(-1, keepdims=True), 0.0)
        with np.errstate(divide="ignore"):
            total = top[..., 0] + np.log(np.exp(logw - top).sum(-1))
        return np.where(empty, -np.inf, total), ln_h, np.where(empty[..., None], -np.inf, logw)

    def cells(self, ps: np.ndarray, rows: list, lt: np.ndarray, v: np.ndarray, fronts: np.ndarray) -> dict:
        """Return log posterior weights of the (p, log10 τ) cells with quadrature weights, and their values."""
        ll, ln_h, logw = self.score(v)
        prior = np.stack([self.log_time(row, t) if row is not None else np.full(t.shape, -np.inf) for row, t in zip(rows, lt)])
        dp = np.gradient(ps) if len(ps) > 1 else np.ones(1)
        dt = np.gradient(lt, axis=1) if lt.shape[1] > 1 else np.ones_like(lt)
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = np.nan_to_num(ll + prior + np.log(np.abs(dp))[:, None] + np.log(np.abs(dt)), nan=-np.inf, neginf=-np.inf)
        return {"p": ps, "lt": lt, "lp": lp, "front": fronts, "hit": np.array([r["hit"] if r else np.nan for r in rows]),
                "ln_h": ln_h, "logw": logw}

    def points(self, c: dict) -> dict:
        """Return the weighted points (p, log10 h, log10 t, front, remaining) of the cells that carry mass."""
        lp = c["lp"]
        top = lp.max()
        keep = lp > top - KEEP
        i, j = np.nonzero(keep)
        w = np.exp(lp[i, j] - top)
        p, lt, front, hit = c["p"][i], c["lt"][i, j], c["front"][i, j], c["hit"][i]
        rp = np.abs(np.gradient(c["p"]))[i] / 2 if len(c["p"]) > 1 else np.zeros(len(i))
        rt = np.abs(np.gradient(c["lt"], axis=1))[i, j] / 2 if c["lt"].shape[1] > 1 else np.zeros(len(i))
        if c["ln_h"] is None:
            lh, rh = np.full(len(i), self.told["lh"]), np.zeros(len(i))
        else:
            hw = c["logw"][i, j]
            hw = np.exp(hw - hw.max(-1, keepdims=True))
            hw /= hw.sum(-1, keepdims=True)
            w = (w[:, None] * hw).ravel()
            lh = (c["ln_h"][i, j] / math.log(10)).ravel()
            rh = np.repeat((c["ln_h"][i, j, 1] - c["ln_h"][i, j, 0]) / 2 / math.log(10), H_POINTS)
            p, lt, front, hit, rp, rt = (np.repeat(v, H_POINTS) for v in (p, lt, front, hit, rp, rt))
        t = lt - (p - 2) * lh
        hit_t = hit - (p - 2) * lh
        with np.errstate(invalid="ignore", divide="ignore"):
            remaining = np.where(t < hit_t, np.log10(10 ** hit_t - 10 ** t), np.nan)
        return {"w": w / w.sum(), "p": p, "lh": lh, "t": t, "front": np.minimum(front, 1.0), "remaining": remaining,
                "rp": rp, "rh": rh, "rt": rt + np.abs(lh) * rp + np.abs(p - 2) * rh,
                "mass": float(top + np.log(np.exp(lp[i, j] - top).sum()))}

    @staticmethod
    def quantiles(pts: dict) -> dict:
        q = lambda key: weighted_quantiles(pts[key], pts["w"], LEVELS)
        return {key: q(key) for key in ("p", "lh", "t")}

    def first(self) -> tuple[dict, list]:
        ps = np.linspace(P_LO, P_HI, COARSE)
        rows = self.dense(ps)
        valid = np.array([r is not None for r in rows])
        ps, rows = ps[valid], [r for r in rows if r is not None]
        if "lt" in self.told:
            return self.at_told(ps, rows), rows
        lt = np.stack([r["lt"] for r in rows])
        v = np.stack([r["v"] for r in rows])
        c = self.cells(ps, rows, lt, v, np.stack([r["front"] for r in rows]))
        best = np.argmax(np.where(np.isfinite(c["lp"]), c["lp"], -np.inf), 1)
        step = np.diff(lt, axis=1).mean(1)
        local = np.clip(lt[np.arange(len(ps)), best], lt[:, 0], lt[:, -1])[:, None] + \
            np.linspace(-2.0, 2.0, LOCAL)[None] * step[:, None]
        v, fronts, ok = self.profiles(ps, local)
        fine = self.cells(ps, rows, local, v, fronts)
        fine["lp"] = np.where(ok[:, None], fine["lp"], -np.inf)
        return self.merge(c, fine), rows

    def at_told(self, ps: np.ndarray, rows: list) -> dict:
        lt = (self.told["lt"] + (ps - 2) * self.told["lh"])[:, None]
        v, fronts, ok = self.profiles(ps, lt)
        c = self.cells(ps, rows, lt, v, fronts)
        c["lp"] = np.where(ok[:, None], c["lp"], -np.inf)
        return c

    @staticmethod
    def merge(a: dict, b: dict) -> dict:
        """Join two cell sets of the same exponents along log10 τ, without double counting their overlap."""
        lo, hi = b["lt"][:, :1], b["lt"][:, -1:]
        inside = (a["lt"] >= lo) & (a["lt"] <= hi)
        a = dict(a, lp=np.where(inside, -np.inf, a["lp"]))
        out = {key: np.concatenate([a[key], b[key]], 1) for key in ("lt", "lp", "front")}
        if a["ln_h"] is not None:
            out |= {key: np.concatenate([a[key], b[key]], 1) for key in ("ln_h", "logw")}
        else:
            out |= {"ln_h": None, "logw": None}
        return out | {"p": a["p"], "hit": a["hit"]}

    def refine(self, c: dict, points: int = POINTS) -> dict:
        """Zoom the grid onto the cells within MARGIN of the best one, per exponent in log10 τ."""
        lp = c["lp"]
        top = lp.max()
        profile = lp.max(1)
        kept = profile > top - MARGIN
        dp = float(np.diff(c["p"]).mean()) if len(c["p"]) > 1 else 0.1
        lo, hi = max(P_LO, c["p"][kept].min() - dp), min(P_HI, c["p"][kept].max() + dp)
        ps = np.linspace(lo, hi, points)
        rows = self.dense(ps)
        valid = np.array([r is not None for r in rows])
        ps, rows = ps[valid], [r for r in rows if r is not None]
        if "lt" in self.told:
            return self.at_told(ps, rows)
        near = lp > top - MARGIN
        has = near.any(1)
        t_lo = np.array([c["lt"][r][near[r]].min() if has[r] else np.nan for r in range(len(lp))])
        t_hi = np.array([c["lt"][r][near[r]].max() if has[r] else np.nan for r in range(len(lp))])
        known = has & np.isfinite(t_lo)
        a = np.interp(ps, c["p"][known], t_lo[known])
        b = np.interp(ps, c["p"][known], t_hi[known])
        pad = np.maximum(0.25 * (b - a), 0.01)
        lt = (a - pad)[:, None] + ((b - a) + 2 * pad)[:, None] * np.linspace(0.0, 1.0, REFINED)[None]
        v, fronts, ok = self.profiles(ps, lt)
        out = self.cells(ps, rows, lt, v, fronts)
        out["lp"] = np.where(ok[:, None], out["lp"], -np.inf)
        return out

    def run(self, check=lambda: None) -> dict:
        start = time.perf_counter()
        c, _ = self.first()
        if not np.isfinite(c["lp"]).any():
            raise RuntimeError("no exponent explains the samples")
        pts = self.points(c)
        last = self.quantiles(pts)
        passes, change, stable = 1, math.inf, False
        for points in [POINTS] * (PASSES - 1) + [FINAL, 2 * FINAL - 1, 4 * FINAL - 3]:
            if points == POINTS and stable:
                continue
            check()
            nxt = self.refine(c, points)
            passes += 1
            if not np.isfinite(nxt["lp"]).any():
                stable, change = False, math.inf
                break
            pts = self.points(nxt)
            q = self.quantiles(pts)
            change = max(float(np.abs(q[k] - last[k]).max() / max(last[k][2] - last[k][0], q[k][2] - q[k][0], 1e-6))
                         for k in q)
            c, last = nxt, q
            stable = change < TOLERANCE
            if points >= FINAL and stable:
                break
        return {"points": pts, "quantiles": last, "converged": stable, "passes": passes, "solves": self.solves,
                "extra": {"change": change}, "seconds": time.perf_counter() - start}


def jump_fields(p1: np.ndarray, p2: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return fields of p1 before break cell b and p2 from it on."""
    return np.where(np.arange(CELLS)[None] < np.asarray(b)[:, None], np.asarray(p1, float)[:, None],
                    np.asarray(p2, float)[:, None])


def band(p1: np.ndarray) -> np.ndarray:
    """Return the length of the training range closer than JUMP to p1."""
    return np.minimum(p1 + JUMP, P_HI) - np.maximum(p1 - JUMP, P_LO)


def log_second(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Return the prior log density of p2 given p1, uniform at least JUMP away."""
    with np.errstate(divide="ignore"):
        return np.where(np.abs(p2 - p1) >= JUMP, -np.log(P_HI - P_LO - band(p1)), -np.inf)


def beyond(front: np.ndarray, x: float | np.ndarray = 0.0) -> np.ndarray:
    """Return the number of break cells beyond both the front and x."""
    edge = np.floor(np.maximum(front, x) * CELLS)
    return np.clip(B_HI - np.maximum(edge, B_LO - 1), 0, None)


def integrate(lt: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cells (log10 t, log mass, radius) integrating exp(y) over evenly spaced lt."""
    return peaked(lt, y)[:3]


def peaked(lt: np.ndarray, y: np.ndarray) -> tuple:
    """Return the cells of integrate and the Laplace peak (log10 t, sd), or None."""
    finite = np.isfinite(y)
    if not finite.any():
        return np.empty(0), np.empty(0), np.empty(0), None
    step = abs(lt[1] - lt[0])
    k = int(np.argmax(np.where(finite, y, -np.inf)))
    rest = finite.copy()
    peak, centre = (np.empty(0), np.empty(0), np.empty(0)), None
    if 0 < k < len(y) - 1 and finite[k - 1] and finite[k + 1] and y[k - 1] - 2 * y[k] + y[k + 1] < -4.0:
        a, c, b = y[k - 1], y[k], y[k + 1]
        bend = a - 2 * c + b
        shift = 0.5 * (a - b) / bend
        sd = step / math.sqrt(-bend)
        top = c - 0.25 * (a - b) * shift
        peak = (np.array([lt[k] + shift * step * np.sign(lt[1] - lt[0])]),
                np.array([top + 0.5 * math.log(2 * math.pi) + math.log(sd)]), np.array([math.sqrt(3) * sd]))
        rest[k - 1:k + 2] = False
        centre = (float(peak[0][0]), sd)
    return (np.concatenate([lt[rest], peak[0]]), np.concatenate([y[rest] + math.log(step), peak[1]]),
            np.concatenate([np.full(rest.sum(), step / 2), peak[2]]), centre)


def soft_fields(theta: np.ndarray) -> np.ndarray:
    """Return fields of rows (p1, p2, b) whose cell floor(b) mixes both exponents."""
    p1, p2, b = theta[:, 0:1], theta[:, 1:2], theta[:, 2:3]
    cell = np.arange(CELLS)[None]
    k, f = np.floor(b), b - np.floor(b)
    return np.where(cell < k, p1, np.where(cell == k, f * p1 + (1 - f) * p2, p2))


def make_box(r1: tuple, r2: tuple, rb: tuple, n: tuple) -> dict:
    """Return a lattice of cell centres over exponent ranges and inclusive break cells."""
    d1, d2 = (r1[1] - r1[0]) / n[0], (r2[1] - r2[0]) / n[1]
    count = rb[1] - rb[0] + 1
    edges = rb[0] + np.round(np.linspace(0, count, min(n[2], count) + 1)).astype(int)
    return {"r1": r1, "r2": r2, "rb": rb, "p1": r1[0] + (np.arange(n[0]) + 0.5) * d1, "dp1": d1,
            "p2": r2[0] + (np.arange(n[1]) + 0.5) * d2, "dp2": d2, "lo": edges[:-1], "hi": edges[1:] - 1,
            "b": (edges[:-1] + edges[1:] - 1) // 2}


class Before(Grid):
    """Constant-p posterior of the first piece while the front lies before the break."""

    @staticmethod
    def log_time(row: dict, lt: np.ndarray) -> np.ndarray:
        front, density = Grid.pre_density(row, lt)
        density *= beyond(front) / len(BREAK_CELLS)
        with np.errstate(divide="ignore"):
            return np.log(density)


class Jump:
    """Posterior of a one-jump field with h stated, by grids and importance sampling."""

    def __init__(self, snap: dict, told: dict, threads: int, first: tuple = FIRST, draws: int = DRAWS,
                 rounds: int = ROUNDS, seed: int = 0):
        self.snap, self.threads = snap, threads
        self.x, self.u, self.sigma = snap["x"], snap["u"], snap["noise"]
        self.lh, self.lt = told["lh"], told.get("lt")
        self.h = 10 ** self.lh
        self.first, self.draws, self.rounds = first, draws, rounds
        self.rng = np.random.default_rng(seed)
        self.dims = 3 if self.lt is not None else 4
        self.free = np.array([0, 1, 3][:self.dims - 1])
        self.solves, self.span, self.zoomed = 0, (-40.0, 30.0), set()

    def solve(self, fields: np.ndarray, times: list) -> tuple:
        """Solve at specified times within each local refinement window."""
        h = np.full(len(fields), self.h)
        out = plap.solve_batch(data.problems(fields, h), times, cells=CELLS, threads=self.threads)
        self.solves += len(fields)
        for i in np.flatnonzero(out["ok"]):
            data.constrain_front(fields[i], self.h, np.asarray(times[i]), out["fronts"][i])
        return times, out["fronts"], out["u"] / self.h, out["ok"]

    def likelihood(self, v: np.ndarray) -> np.ndarray:
        m = sample(quantized(v), self.x)
        return -0.5 * (((self.u - self.h * m) / self.sigma) ** 2).sum(-1)

    def score(self, p1: np.ndarray, p2: np.ndarray, b: np.ndarray, log_weight: np.ndarray, local: bool) -> list:
        """Return per point its time cells after the front reached the break, or None."""
        cells, dense = [None] * len(p1), {}
        keep = np.flatnonzero(np.isfinite(log_weight))
        for start in range(0, len(keep), CHUNK):
            idx = keep[start:start + CHUNK]
            fields = jump_fields(p1[idx], p2[idx], b[idx])
            solved = data.solve_fields(fields, np.full(len(idx), self.h), self.threads,
                                       at=10 ** self.lt if self.lt is not None else None)
            self.solves += len(idx)
            grid, fronts, v, ok = (solved[k] for k in ("grid", "fronts", "u", "ok"))
            ll = np.full(grid.shape, -np.inf)
            if ok.any():
                ll[ok] = self.likelihood(v[ok])
            del v
            for r, i in enumerate(idx):
                if not ok[r]:
                    continue
                lt, front = np.log10(grid[r]), fronts[r]
                row = {"lt": lt, "front": front, "hit": math.log10(data.solved_hit(solved, r))}
                y = ll[r] + Grid.log_time(row, lt) + log_weight[i]
                y[front < b[i] / CELLS] = -np.inf
                if self.lt is not None:
                    k = int(np.abs(lt - self.lt).argmin())
                    if abs(lt[k] - self.lt) < 1e-9 and np.isfinite(y[k]):
                        cells[i] = {"lt": lt[k:k + 1], "lp": y[k:k + 1], "rt": np.zeros(1), "front": front[k:k + 1]}
                elif np.isfinite(y).any():
                    t, lp, rt = integrate(lt, y)
                    cells[i] = {"lt": t, "lp": lp, "rt": rt, "front": np.interp(t, lt, front)}
                    dense[i] = (row, y)
        if not (local and dense):
            return cells
        chosen = list(dense)
        for start in range(0, len(chosen), CHUNK):
            order = chosen[start:start + CHUNK]
            windows = {}
            for i in order:
                row, y = dense[i]
                step = (row["lt"][-1] - row["lt"][0]) / (len(row["lt"]) - 1)
                windows[i] = row["lt"][int(np.argmax(y))] + np.linspace(-2.0, 2.0, LOCAL) * step
            for _ in range(ZOOMS):
                _, lf, lv, lok = self.solve(jump_fields(p1[order], p2[order], b[order]),
                                            [(10 ** windows[i]).tolist() for i in order])
                lll = self.likelihood(lv)
                again = {}
                for n, i in enumerate(order):
                    row, y = dense[i]
                    window = windows[i]
                    yn = lll[n] + Grid.log_time(row, window) + log_weight[i]
                    yn[(lf[n] < b[i] / CELLS) | (not lok[n])] = -np.inf
                    old = cells[i] if i in self.zoomed else None
                    base = (old["lt"], old["lp"], old["rt"], old["front"]) if old is not None else \
                        (row["lt"], y + math.log((row["lt"][-1] - row["lt"][0]) / (len(row["lt"]) - 1)),
                         np.full(len(y), (row["lt"][-1] - row["lt"][0]) / (len(row["lt"]) - 1) / 2), row["front"])
                    far = ((base[0] < window[0]) | (base[0] > window[-1])) & np.isfinite(base[1])
                    lt, lp, rt, centre = peaked(window, yn)
                    front = np.interp(lt, window, lf[n]) if lok[n] else np.interp(lt, row["lt"], row["front"])
                    cells[i] = {"lt": np.concatenate([base[0][far], lt]), "lp": np.concatenate([base[1][far], lp]),
                                "rt": np.concatenate([base[2][far], rt]), "front": np.concatenate([base[3][far], front])}
                    self.zoomed.add(i)
                    if centre is not None:
                        again[i] = centre[0] + np.linspace(-6.0, 6.0, LOCAL) * centre[1]
                order, windows = list(again), again
                if not order:
                    break
        self.zoomed = set()
        return cells

    def evaluate(self, p1: np.ndarray, p2: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, list]:
        """Return the log density of (p1, p2, b) after the break, integrated over log10 t."""
        b = np.round(b).astype(int)
        inside = (p1 >= P_LO) & (p1 <= P_HI) & (p2 >= P_LO) & (p2 <= P_HI) & (b >= B_LO) & (b <= B_HI)
        prior = np.where(inside, log_second(np.clip(p1, P_LO, P_HI), np.clip(p2, P_LO, P_HI)), -np.inf) - math.log(len(BREAK_CELLS))
        cells = self.score(p1, p2, np.clip(b, B_LO, B_HI), prior, True)
        return np.array([logsumexp(c["lp"]) if c is not None and len(c["lp"]) else -np.inf for c in cells]), cells

    def screen(self) -> dict:
        """Return the screening lattice with time cells and log masses per cell."""
        box = make_box((P_LO, P_HI), (P_LO, P_HI), (B_LO, B_HI), self.first)
        p1, p2, j = np.meshgrid(box["p1"], box["p2"], np.arange(len(box["b"])), indexing="ij")
        count = (box["hi"] - box["lo"] + 1)[j]
        log_weight = np.log(box["dp1"] * box["dp2"] * count / len(BREAK_CELLS)) + log_second(p1, p2)
        cells = self.score(p1.ravel(), p2.ravel(), box["b"][j].ravel(), log_weight.ravel(), False)
        mass = np.array([logsumexp(c["lp"]) if c is not None else -np.inf for c in cells])
        lts = [c["lt"] for c in cells if c is not None]
        self.span = (min(t.min() for t in lts) - 1.0, max(t.max() for t in lts) + 1.0) if lts else (-40.0, 30.0)
        return box | {"cells": cells, "mass": mass.reshape(p1.shape)}

    def misfit(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return half the squared residuals, the residuals and the front of rows."""
        lt = theta[:, 3] if self.lt is None else np.full(len(theta), self.lt)
        times, fronts, v, ok = self.solve(soft_fields(theta), [[10 ** t] for t in lt])
        r = (self.u - self.h * sample(v[:, -1].astype(float), self.x)) / self.sigma
        r[~ok] = 1e6
        return 0.5 * (r * r).sum(-1), r, fronts[:, -1]

    def optimize(self, theta: np.ndarray, free: np.ndarray) -> tuple:
        """Run Levenberg-Marquardt on the free columns; return rows, costs, fronts and Gauss-Newton matrices."""
        theta = theta.copy()
        k, dims = len(theta), len(free)
        lo = np.array([P_LO, P_LO, B_LO, self.span[0]])[free]
        hi = np.array([P_HI, P_HI, B_HI, self.span[1]])[free]
        steps = np.array(STEPS)[free]
        cost, r, front = self.misfit(theta)
        damping, stall = np.full(k, 1e-2), np.zeros(k)
        a = np.tile(np.eye(dims), (k, 1, 1))
        for _ in range(ITERATIONS):
            delta = np.where(theta[:, free] + steps <= hi, steps, -steps)
            shifted = np.repeat(theta, dims, 0)
            shifted[np.arange(k * dims), np.tile(free, k)] += delta.ravel()
            _, rs, _ = self.misfit(shifted)
            jac = np.swapaxes((rs.reshape(k, dims, -1) - r[:, None]) / delta[..., None], 1, 2)
            a = np.einsum("knd,kne->kde", jac, jac)
            g = np.einsum("knd,kn->kd", jac, r)
            scaled = a + damping[:, None, None] * (a * np.eye(dims)) + 1e-12 * np.eye(dims)
            trial = theta.copy()
            trial[:, free] = np.clip(theta[:, free] - np.linalg.solve(scaled, g[..., None])[..., 0], lo, hi)
            c, rt, ft = self.misfit(trial)
            better = c < cost
            gain = np.where(better, cost - c, 0.0)
            theta[better], cost[better], r[better], front[better] = trial[better], c[better], rt[better], ft[better]
            damping = np.where(better, damping / 3, damping * 4)
            stall = np.where(gain < 1e-3, stall + 1, 0)
            if (stall >= 2).all():
                break
        return theta, cost, front, a

    def starts(self, box: dict) -> np.ndarray:
        """Return the best lattice points overall and per lattice slice of each axis."""
        mass = box["mass"]
        finite = np.where(np.isfinite(mass), mass, -np.inf)
        picked = {np.unravel_index(int(i), mass.shape) for i in np.argsort(finite.ravel())[::-1][:STARTS]
                  if np.isfinite(finite.ravel()[i])}
        for axis in range(3):
            for k in range(mass.shape[axis]):
                part = np.take(finite, k, axis=axis)
                if np.isfinite(part).any():
                    index = list(np.unravel_index(int(np.argmax(part)), part.shape))
                    index.insert(axis, k)
                    picked.add(tuple(index))
        rows = []
        for index in picked:
            c = box["cells"][np.ravel_multi_index(index, mass.shape)]
            lt = [] if self.lt is not None else [float(c["lt"][np.argmax(c["lp"])])]
            rows.append([box["p1"][index[0]], box["p2"][index[1]], box["b"][index[2]] + 0.5, *lt])
        return np.array(rows)

    def modes(self, box: dict) -> np.ndarray:
        """Return the distinct optima after the break from the lattice starts."""
        theta = self.starts(box)
        if not len(theta):
            return theta
        theta, cost, front, _ = self.optimize(theta, np.arange(self.dims))
        out = []
        for k in np.argsort(cost):
            if front[k] < np.floor(theta[k, 2]) / CELLS or not np.isfinite(cost[k]):
                continue
            if all(np.abs(theta[k, :3] - m[:3]).max() > 0.02 or abs(theta[k, 2] - m[2]) >= 1 for m in out):
                out.append(theta[k].copy())
        return np.array(out)

    def components(self, modes: np.ndarray) -> list[dict]:
        """Return Laplace fits in (p1, p2) per break cell around the modes."""
        found, queue = {}, {}
        for m in modes:
            queue.setdefault(int(np.clip(np.round(m[2]), B_LO, B_HI)), m.copy())
        while queue and len(found) < CELL_LIMIT:
            keys = list(queue)[:CELL_LIMIT - len(found)]
            theta = np.array([queue.pop(b) for b in keys])
            theta[:, 2] = keys
            theta, cost, front, a = self.optimize(theta, self.free)
            value, _ = self.evaluate(theta[:, 0], theta[:, 1], theta[:, 2])
            for n, b in enumerate(keys):
                cov = np.linalg.pinv(a[n])[:2, :2]
                sign, logdet = np.linalg.slogdet(2 * math.pi * cov)
                mass = value[n] + 0.5 * logdet if sign > 0 and np.isfinite(value[n]) else -np.inf
                found[b] = {"b": b, "mu": theta[n, :2], "cov": cov, "mass": mass, "theta": theta[n]}
            best = max(c["mass"] for c in found.values())
            for b in keys:
                if found[b]["mass"] > best - BREADTH:
                    for near in (b - 1, b + 1):
                        if B_LO <= near <= B_HI and near not in found and near not in queue:
                            queue[near] = found[b]["theta"].copy()
        return [c for c in found.values() if np.isfinite(c["mass"]) and np.isfinite(c["cov"]).all()]

    @staticmethod
    def lattice(box: dict) -> dict:
        """Return the screening cells as boxes with shares from their masses."""
        i1, i2, i3 = (g.ravel() for g in np.meshgrid(*(np.arange(n) for n in box["mass"].shape), indexing="ij"))
        cells = {"lo1": box["p1"][i1] - box["dp1"] / 2, "hi1": box["p1"][i1] + box["dp1"] / 2,
                 "lo2": box["p2"][i2] - box["dp2"] / 2, "hi2": box["p2"][i2] + box["dp2"] / 2,
                 "blo": box["lo"][i3], "bhi": box["hi"][i3]}
        mass = box["mass"].ravel()
        if not np.isfinite(mass).any():
            return cells | {"share": np.zeros(len(mass))}
        share = np.exp(mass - mass.max())
        plausible = mass >= mass.max() - MARGIN
        return cells | {"share": 0.5 * share / share.sum() + 0.5 * plausible / plausible.sum()}

    @staticmethod
    def volume(cells: dict) -> np.ndarray:
        return (cells["hi1"] - cells["lo1"]) * (cells["hi2"] - cells["lo2"]) * (cells["bhi"] - cells["blo"] + 1)

    def proposal(self, cells: dict, components: list[dict], refits: list[dict]) -> dict:
        """Return a mixture of Student t parts per break cell and uniform cells."""
        volume = self.volume(cells)
        prob = (1 - FLOOR) * cells["share"] + FLOOR * volume / volume.sum()
        groups = [(components, 0.25 if refits else 0.5), (refits, 0.35 if components else 0.6)]
        groups = [(g, share) for g, share in groups if g]
        parts = []
        for group, total in groups:
            mass = np.array([c["mass"] for c in group])
            w = np.exp(mass - mass.max())
            w = 0.9 * w / w.sum() + 0.1 / len(w)
            for c, share in zip(group, w):
                values, vectors = np.linalg.eigh(INFLATE ** 2 * (c["cov"] + c["cov"].T) / 2)
                shape = (vectors * np.clip(values, 1e-14, ((P_HI - P_LO) / 2) ** 2)) @ vectors.T
                dist = stats.multivariate_t(c["mu"], shape, df=DOF, allow_singular=True)
                parts.append({"b": c["b"], "weight": total * share, "dist": dist})
        rest = 1 - sum(part["weight"] for part in parts)
        return {"cells": cells, "prob": prob * rest, "parts": parts, "volume": volume}

    @staticmethod
    def refit(theta: np.ndarray, w: np.ndarray) -> list[dict]:
        """Return per break cell a Gaussian fit in (p1, p2) of the weighted draws."""
        b = np.round(theta[:, 2]).astype(int)
        out = []
        for cell in np.unique(b[w > 1e-3 * w.sum()]):
            rows = b == cell
            share = w[rows] / w[rows].sum()
            if 1 / (share * share).sum() < 3:
                continue
            mu = share @ theta[rows, :2]
            d = theta[rows, :2] - mu
            cov = (share[:, None] * d).T @ d + 1e-8 * np.eye(2)
            out.append({"b": int(cell), "mu": mu, "cov": cov, "mass": math.log(w[rows].sum() / w.sum())})
        return out

    def draw(self, q: dict, count: int) -> np.ndarray:
        weights = np.concatenate([[part["weight"] for part in q["parts"]], [q["prob"].sum()]])
        choice = self.rng.choice(len(weights), count, p=weights / weights.sum())
        theta = np.zeros((count, 3))
        for n, part in enumerate(q["parts"]):
            rows = np.flatnonzero(choice == n)
            if len(rows):
                theta[rows, :2] = np.asarray(part["dist"].rvs(len(rows), random_state=self.rng)).reshape(len(rows), 2)
                theta[rows, 2] = part["b"]
        rows = np.flatnonzero(choice == len(q["parts"]))
        if len(rows):
            c, cells = self.rng.choice(len(q["prob"]), len(rows), p=q["prob"] / q["prob"].sum()), q["cells"]
            u = self.rng.random((len(rows), 2))
            theta[rows, 0] = cells["lo1"][c] + u[:, 0] * (cells["hi1"][c] - cells["lo1"][c])
            theta[rows, 1] = cells["lo2"][c] + u[:, 1] * (cells["hi2"][c] - cells["lo2"][c])
            theta[rows, 2] = self.rng.integers(cells["blo"][c], cells["bhi"][c] + 1)
        return theta

    @staticmethod
    def locate(cells: dict, theta: np.ndarray) -> np.ndarray:
        """Return the cell holding each row, or -1."""
        out = np.full(len(theta), -1)
        for start in range(0, len(theta), 256):
            t = theta[start:start + 256, :, None]
            inside = ((cells["lo1"] <= t[:, 0]) & (t[:, 0] < cells["hi1"]) & (cells["lo2"] <= t[:, 1]) & (t[:, 1] < cells["hi2"])
                      & (cells["blo"] <= t[:, 2]) & (t[:, 2] <= cells["bhi"]))
            out[start:start + 256] = np.where(inside.any(1), inside.argmax(1), -1)
        return out

    def log_q(self, q: dict, theta: np.ndarray) -> np.ndarray:
        out = np.full(len(theta), -np.inf)
        for part in q["parts"]:
            rows = theta[:, 2] == part["b"]
            if rows.any():
                out[rows] = np.logaddexp(out[rows], math.log(part["weight"]) + part["dist"].logpdf(theta[rows, :2]))
        c = self.locate(q["cells"], theta)
        found = c >= 0
        with np.errstate(divide="ignore"):
            out[found] = np.logaddexp(out[found], np.log(q["prob"][c[found]] / q["volume"][c[found]]))
        return out

    @staticmethod
    def split(cells: dict, share: np.ndarray) -> dict:
        """Halve every cell holding at least SPLIT of the posterior along each axis."""
        chosen = np.flatnonzero(share >= SPLIT)[:SPLITS]
        if not len(chosen):
            return cells | {"share": share}
        kept = np.setdiff1d(np.arange(len(share)), chosen)
        out = {key: [value[kept]] for key, value in cells.items() if key != "share"}
        parts = [share[kept]]
        for c in chosen:
            m1, m2 = (cells["lo1"][c] + cells["hi1"][c]) / 2, (cells["lo2"][c] + cells["hi2"][c]) / 2
            bm = (cells["blo"][c] + cells["bhi"][c]) // 2
            halves_b = [(cells["blo"][c], bm), (bm + 1, cells["bhi"][c])] if cells["bhi"][c] > cells["blo"][c] else \
                [(cells["blo"][c], cells["bhi"][c])]
            children = [(a1, z1, a2, z2, bl, bh) for a1, z1 in ((cells["lo1"][c], m1), (m1, cells["hi1"][c]))
                        for a2, z2 in ((cells["lo2"][c], m2), (m2, cells["hi2"][c])) for bl, bh in halves_b]
            for key, k in zip(("lo1", "hi1", "lo2", "hi2", "blo", "bhi"), range(6)):
                out[key].append(np.array([child[k] for child in children]))
            parts.append(np.full(len(children), share[c] / len(children)))
        return {key: np.concatenate(value) for key, value in out.items()} | {"share": np.concatenate(parts)}

    def sample(self, box: dict, modes: np.ndarray) -> dict | None:
        """Return weighted draws after the break from adaptive importance sampling."""
        components = self.components(modes) if len(modes) else []
        cells = self.lattice(box)
        if not np.isfinite(box["mass"]).any() and not components:
            return None
        proposals, sizes, thetas, values, times = [], [], [], [], []
        ess, logw, refits = 0.0, np.empty(0), []
        for _ in range(self.rounds):
            q = self.proposal(cells, components, refits)
            theta = self.draw(q, self.draws * (1 + len(proposals) // 2))
            value, cells_t = self.evaluate(theta[:, 0], theta[:, 1], theta[:, 2])
            proposals.append(q), sizes.append(len(theta)), thetas.append(theta), values.append(value)
            times.extend(cells_t)
            theta_all, value_all = np.concatenate(thetas), np.concatenate(values)
            mix = logsumexp([math.log(n) + self.log_q(p, theta_all) for p, n in zip(proposals, sizes)], axis=0)
            logw = np.where(np.isfinite(value_all), value_all - (mix - math.log(sum(sizes))), -np.inf)
            if not np.isfinite(logw).any():
                continue
            w = np.exp(logw - logw.max())
            ess = float(w.sum() ** 2 / (w * w).sum())
            if ess >= TARGET:
                break
            where = self.locate(cells, theta_all)
            share = np.bincount(where[where >= 0], w[where >= 0], len(cells["share"]))
            share = KEEP_SHARE * cells["share"] / max(cells["share"].sum(), 1e-300) + \
                (1 - KEEP_SHARE) * share / max(share.sum(), 1e-300)
            cells = self.split(cells, share)
            refits = self.refit(theta_all, w)
        if not np.isfinite(logw).any():
            return None
        return {"theta": np.concatenate(thetas), "logw": logw, "cells": times,
                "mass": float(logsumexp(logw) - math.log(len(logw))), "ess": ess}

    def past_break(self) -> bool:
        """Bound the latest possible crossing of the last admissible break."""
        if self.lt is None:
            return False
        p = np.linspace(P_LO, P_HI, 1025)
        left, right = p[:-1], p[1:]
        integral = 0.5 * np.exp(betaln(0.5, 1 + 1 / (right - 2)))
        scale = np.maximum((integral / self.h) ** (left - 2), (integral / self.h) ** (right - 2))
        upper = (B_HI / CELLS) ** left * scale * (right - 2) / (2 * left * (left - 1))
        return self.lt > math.log10(upper.max())

    def before(self) -> dict | None:
        told = {"lh": self.lh} | ({} if self.lt is None else {"lt": self.lt})
        grid = Before(self.snap, told, self.threads)
        try:
            result = grid.run()
        except RuntimeError:
            return None
        finally:
            self.solves += grid.solves
        return result["points"] | {"converged": result["converged"]}

    def run(self, check=lambda: None) -> dict:
        start = time.perf_counter()
        before = self.before()
        check()
        box = self.screen()
        check()
        modes = self.modes(box) if np.isfinite(box["mass"]).any() else np.empty((0, self.dims))
        check()
        drawn = self.sample(box, modes)
        if before is None and drawn is None:
            raise RuntimeError("no one-jump field explains the samples")
        post = self.combine(before, drawn)
        ess = drawn["ess"] if drawn else 0.0
        resolved = self.past_break() if before is None else before["converged"] or post["branch"] > 1 - 1e-6
        converged = drawn is not None and resolved and (ess >= TARGET or post["branch"] < 1e-6)
        return post | {"converged": converged, "passes": len(modes), "solves": self.solves,
                       "seconds": time.perf_counter() - start, "extra": {"ess": ess}}

    def combine(self, before: dict | None, drawn: dict | None) -> dict:
        """Join both branches into time cells, p(x) parts and jump probabilities."""
        mass_b = drawn["mass"] if drawn else -np.inf
        mass_a = before["mass"] if before else -np.inf
        total = np.logaddexp(mass_a, mass_b)
        x = QUERY_X[:, None]
        cells = {key: [] for key in ("w", "t", "rt", "front")}
        values, weights, radius = [], [], []
        jump = np.zeros(len(BREAK_CELLS))
        prior = None
        if before:
            wa = before["w"] * math.exp(mass_a - total)
            cells["w"].append(wa), cells["t"].append(before["t"]), cells["rt"].append(before["rt"])
            cells["front"].append(before["front"])
            count = beyond(before["front"])
            share = np.where(count[None] > 0, beyond(before["front"][None], x) / np.maximum(count[None], 1), 1.0)
            values.append(np.broadcast_to(before["p"], share.shape)), weights.append(wa * share)
            radius.append(np.broadcast_to(before["rp"], share.shape))
            ahead = np.zeros((QUERIES, FIRST_BINS))
            column = np.clip(((before["p"] - P_LO) / (P_HI - P_LO) * FIRST_BINS).astype(int), 0, FIRST_BINS - 1)
            for q in range(QUERIES):
                ahead[q] = np.bincount(column, wa * (1 - share[q]), FIRST_BINS)
            prior = ahead @ second_prior()
            inside = BREAK_CELLS[None] > np.floor(before["front"] * CELLS)[:, None]
            jump += (wa / np.maximum(count, 1)) @ inside.astype(float)
        if drawn:
            keep = np.flatnonzero(np.isfinite(drawn["logw"]))
            theta = drawn["theta"][keep]
            w = np.exp(drawn["logw"][keep] - logsumexp(drawn["logw"][keep]) + mass_b - total)
            keep, theta, w = keep[w > 0], theta[w > 0], w[w > 0]
            b = np.round(theta[:, 2]).astype(int)

            def bandwidth(rows: np.ndarray, k: int) -> float:
                share = w[rows] / w[rows].sum()
                square = (share * share).sum()
                if not square > 0:
                    return 0.0
                mean = share @ theta[rows, k]
                sd = math.sqrt(max(share @ (theta[rows, k] - mean) ** 2, 0.0))
                return math.sqrt(3) * 1.06 * sd * square ** 0.2

            every = np.ones(len(b), bool)
            r1, r2 = np.full(len(b), bandwidth(every, 0)), np.full(len(b), bandwidth(every, 1))
            for cell in np.unique(b):
                rows = b == cell
                share = w[rows] / w[rows].sum()
                if 1 / (share * share).sum() >= 5:
                    r1[rows], r2[rows] = bandwidth(rows, 0), bandwidth(rows, 1)
            for n, i in enumerate(keep):
                c = drawn["cells"][i]
                cells["w"].append(w[n] * np.exp(c["lp"] - logsumexp(c["lp"]))), cells["t"].append(c["lt"])
                cells["rt"].append(c["rt"]), cells["front"].append(np.minimum(c["front"], 1.0))
            first = x < b[None] / CELLS
            values.append(np.where(first, theta[:, 0], theta[:, 1])), weights.append(np.broadcast_to(w, first.shape))
            radius.append(np.where(first, r1, r2))
            jump += np.bincount(b - B_LO, w, len(BREAK_CELLS))
        cell = np.minimum((BREAK_CELLS / CELLS * QUERIES).astype(int), QUERIES - 1)
        cells = {key: np.concatenate(v) for key, v in cells.items()}
        cells |= {"lh": np.full(len(cells["w"]), self.lh), "rh": np.zeros(len(cells["w"]))}
        return {"cells": cells, "field": (np.concatenate(values, 1), np.concatenate(weights, 1), np.concatenate(radius, 1),
                                          prior),
                "jumps": np.bincount(cell, jump, QUERIES), "branch": float(math.exp(mass_b - total))}


def second_prior() -> np.ndarray:
    """Return the prior mass of p2 on fine bins for p1 at FIRST_BINS centres."""
    first = P_LO + (np.arange(FIRST_BINS) + 0.5) * (P_HI - P_LO) / FIRST_BINS
    width = FIELD.width / FINE
    lo = P_LO + np.arange(FINE_BINS) * width
    near = np.clip(np.minimum(lo + width, first[:, None] + JUMP) - np.maximum(lo, first[:, None] - JUMP), 0.0, None)
    return np.clip(width - near, 0.0, None) / (P_HI - P_LO - band(first))[:, None]


def grid_posterior(result: dict) -> dict:
    """Return a constant-p grid result as time cells and one shared p(x) part."""
    pts = result["points"]
    cells = {key: pts[key] for key in ("w", "t", "rt", "front", "lh", "rh", "remaining")}
    return {"cells": cells, "extra": result["extra"], "field": (pts["p"], pts["w"], pts["rp"], None), "jumps": np.zeros(QUERIES)} | \
        {key: result[key] for key in ("converged", "passes", "solves", "seconds")}


def field_summary(parts: tuple, truth: np.ndarray) -> dict:
    """Return per query the p(x) quantiles, binned log densities and shares below the truth."""
    values, weights, radius, prior = parts
    width = FIELD.width / FINE
    centres = P_LO + (np.arange(FINE_BINS) + 0.5) * width
    shared = values.ndim == 1
    out = {"q": [], "sharp": [], "soft": [], "pit": []}
    for q in range(QUERIES):
        if shared and q:
            first = out["q"][0], out["sharp"][0], out["soft"][0], out["pit"][0]
            if not np.isclose(truth[q], truth[0]):
                mass = binned_mass(values, radius, weights, FIELD)
                first = first[:1] + binned_scores(mass, FIELD, float(truth[q])) + (below(values, weights, radius, truth[q]),)
            for key, value in zip(("q", "sharp", "soft", "pit"), first):
                out[key].append(value)
            continue
        v, w, r = (a if shared else a[q] for a in (values, weights, radius))
        mass = binned_mass(v, r, w, FIELD) * w.sum() if w.sum() > 0 else np.zeros(FIELD.bins)
        if prior is not None and prior[q].sum() > 1e-12:
            fine = np.bincount((FINE_LO + np.arange(FINE_BINS)) // FINE, prior[q], FIELD.bins)
            mass = mass + fine
            v, w, r = np.concatenate([v, centres]), np.concatenate([w, prior[q]]), np.concatenate([r, np.full(FINE_BINS, width / 2)])
        out["q"].append(weighted_quantiles(v, w / w.sum(), LEVELS).tolist())
        sharp, soft = binned_scores(mass, FIELD, float(truth[q]))
        out["sharp"].append(sharp), out["soft"].append(soft), out["pit"].append(below(v, w, r, float(truth[q])))
    return out


def stored(post: dict, snap: dict, truth: dict) -> dict:
    """Return the per-snapshot entries for as_point and coverage with scores and ranks."""
    c = post["cells"]
    w = c["w"] / c["w"].sum()
    q = lambda v, weights=w: weighted_quantiles(v, weights / weights.sum(), LEVELS).tolist()
    t, front, lh = q(c["t"]), q(c["front"]), q(c["lh"])
    remaining = None
    if "remaining" in c:
        early = np.isfinite(c["remaining"])
        remaining = q(c["remaining"][early], w[early]) if w[early].sum() > 1e-9 else None
    field = field_summary(post["field"], truth["field"])
    scale = math.log10(snap["scale"])
    jumps = np.clip(post["jumps"], 1e-6, 1 - 1e-6)
    y = truth["jumps"]
    log = {"p_q": field["sharp"], "p_q_soft": field["soft"],
           "jumps": float(np.mean(y * np.log(jumps) + (1 - y) * np.log(1 - jumps)))}
    varies = {"t": np.ptp(c["t"]) > 1e-9, "h": np.ptp(c["lh"]) > 0}
    log["t"], log["t_soft"] = binned(c["t"], c["rt"], w, AXES["t"], truth["t"]) if varies["t"] else (None, None)
    log["h"], log["h_soft"] = binned(c["lh"] - scale, c["rh"], w, AXES["h"], truth["h"]) if varies["h"] else (None, None)
    pit = {"p": field["pit"], "t": below(c["t"], w, c["rt"], truth["t"]) if varies["t"] else None,
           "h": below(c["lh"] - scale, w, c["rh"], truth["h"]) if varies["h"] else None,
           "front": below(c["front"], w, np.zeros(len(w)), truth["front"])}
    return {"lh": lh[1], "t": t[1], "front": front[1], "remaining": remaining[1] if remaining else math.nan,
            "arrived": float(w[c["front"] >= 1.0].sum() > 0.5), "field": [v[1] for v in field["q"]],
            "jumps": post["jumps"].tolist(), "field_q": field["q"], "lh_q": [v - scale for v in lh], "t_q": t,
            "front_q": front, "log": log, "pit": pit, "branch": post.get("branch", 0.0), **post.get("extra", {})} | \
        {key: post[key] for key in ("converged", "passes", "solves", "seconds")}


def told_facts(batch: dict, extra: tuple[str, ...], level: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Return fact columns and stated groups for the world's facts, the noise level when known and the extra groups."""
    truth = data.truths(batch)
    names = [name for name in WORLD_FACTS + extra if level or name != "level"]
    stated = data.stateable(truth) & torch.tensor([[name in names for name in data.FACTS]])
    return data.fact_inputs(truth, stated), stated


def network_scores(net, batch: dict, curve, threshold) -> tuple[dict, torch.Tensor, dict]:
    """Return the network's metrics, its median p(x) and its mean log densities at the truth."""
    metrics = evaluate.metrics(net, batch, curve, threshold)
    out, pred = evaluate.predict(net, batch)
    tg = batch["targets"]
    behind = evaluate.seen(tg)
    field = log_density(out["field"], FIELD, tg["field"])
    y = tg["jumps"].float()
    logs = {"p": float(field[behind].mean()), "p_all": float(field.mean()),
            "h": float(log_density(out["h"], net.axes["h"], tg["h"]).mean()),
            "t": float(log_density(out["t"], net.axes["t"], tg["t"]).mean()),
            "jumps": float((y * F.logsigmoid(out["jumps"]) + (1 - y) * F.logsigmoid(-out["jumps"])).mean())}
    return metrics, pred["field"][..., 1], logs


def pit_summary(values: list[float]) -> dict | None:
    """Return central 50 and 90 % coverage and a uniformity test of ranks."""
    v = np.array([x for x in values if x is not None and np.isfinite(x)])
    if len(v) < 2:
        return None
    test = stats.kstest(v, "uniform")
    return {"count": len(v), "cover50": float(((v >= 0.25) & (v <= 0.75)).mean()),
            "cover90": float(((v >= 0.05) & (v <= 0.95)).mean()), "ks": float(test.statistic), "ks_p": float(test.pvalue)}


class Ladder:
    """Exact posteriors per world, cached for every run, scored against checkpoints."""

    def __init__(self, args):
        self.args = args
        self.progress = Progress()
        self.progress.update(note="Loading the snapshots and the checkpoint.")
        self.root = Path(args.runs) / args.run
        self.keys = [key for key in LADDER if not args.worlds or key in args.worlds.split(",")]
        self.batches = {}
        self.state = torch.load(self.root / "state.pt", map_location="cpu", weights_only=False, mmap=True)
        self.net = Network.load(self.state, key="model" if args.raw else None)
        old = self.root / "exact.json"
        previous = json.loads(old.read_text()) if old.exists() else {}
        self.report = {"started": time.time(), "status": "running", "version": VERSION, "step": self.state["step"],
                       "weights": "raw" if args.raw else "served", "worlds": {}, "history": previous.get("history", [])}

    def batch(self, world: str) -> dict:
        if world not in self.batches:
            self.batches[world] = fixed_set(Path(self.args.runs), WORLDS[world], self.args.count, SEED,
                                            self.args.threads, "cpu", lambda *_, **__: None)
        return self.batches[world]

    def cache(self, world: str) -> Path:
        path = Path(self.args.runs) / ".reference" / f"exact-{VERSION}-{observation_key(WORLDS[world])}-{self.args.count}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def publish(self, note: str, status: str | None = None):
        self.report.update(note=note, updated=time.time(), **({"status": status} if status else {}))
        write_json(self.root / "exact.json", self.report)
        self.progress.update(note=note)

    def truth(self, batch: dict, i: int, snap: dict) -> dict:
        tg = batch["targets"]
        return {"field": tg["field"][i].double().numpy(), "jumps": tg["jumps"][i].double().numpy(),
                "h": float(tg["h"][i]), "t": float(tg["t"][i]), "front": float(tg["front"][i]),
                "lh": float(tg["h"][i]) + math.log10(snap["scale"])}

    def world(self, key: str, total: int, done: int) -> int:
        title, extra, level, world = LADDER[key]
        batch = self.batch(world)
        path = self.cache(world) / f"{key}.json"
        results = json.loads(path.read_text()) if path.exists() else []
        results = [r | {"index": i} for i, r in enumerate(results)]
        count = min(self.args.count, batch["x"].shape[0])
        for i in range(len(results), count):
            self.progress.update(done=done + i, total=total, unit="snapshots")
            self.publish(f"{title}: snapshot {i + 1} of {count}.")
            snap = snapshot(batch, i)
            truth = self.truth(batch, i, snap)
            told = ({"lh": truth["lh"]} if "h" in extra else {}) | ({"lt": truth["t"]} if "t" in extra else {})
            if world == "jump":
                post = Jump(snap, told, self.args.threads).run(self.progress.check)
            else:
                post = grid_posterior(Grid(snap, told, self.args.threads, level).run(self.progress.check))
            results.append(stored(post, snap, truth) | {"index": i})
            write_json(path, [{k: v for k, v in r.items() if k != "index"} for r in results])
        results = [r for r in results if r["converged"]]
        report = {"title": title, "count": count, "used": len(results)}
        if results:
            scored = self.exact(key, results) | self.check(self.net, self.state, key, results)
            scored["exact"]["converged"] = len(results) / count
            report = scored | report
        self.report["worlds"][key] = report
        return done + count

    def part(self, key: str, results: list) -> dict:
        title, extra, level, world = LADDER[key]
        part = subset(self.batch(world), [r["index"] for r in results])
        return part | {"facts": told_facts(part, extra, level)[0]}

    def exact(self, key: str, results: list) -> dict:
        """Return the exact posterior's errors, coverage, log scores and rank calibration."""
        title, _, _, world = LADDER[key]
        part = self.part(key, results)
        tg = part["targets"]
        point = as_point(results, part)
        method = evaluate.finite(evaluate.errors(point, tg)) | {"cover": coverage(results, tg)}
        if world == "jump":
            method.pop("remaining", None)
        behind = evaluate.seen(tg).numpy()
        sharp = np.array([r["log"]["p_q"] for r in results], dtype=float)
        soft = np.array([r["log"]["p_q_soft"] for r in results], dtype=float)
        empty = int((~np.isfinite(sharp[behind])).sum())
        sharp, soft = np.where(np.isfinite(sharp), sharp, np.nan), np.where(np.isfinite(soft), soft, np.nan)
        mean = lambda name: (float(np.mean([r["log"][name] for r in results]))
                             if all(r["log"][name] is not None for r in results) else None)
        complete = lambda values: float(values.mean()) if values.size and np.isfinite(values).all() else None
        logs = {"p": complete(sharp[behind]), "p_soft": complete(soft[behind]),
                "p_all": complete(sharp), "p_all_soft": complete(soft)} | \
            {name: mean(name) for name in ("h", "h_soft", "t", "t_soft", "jumps")}
        rng = np.random.default_rng(SEED)
        picked = [r["pit"]["p"][int(rng.choice(np.flatnonzero(behind[i])))] if behind[i].any() else None
                  for i, r in enumerate(results)]
        pre = tg["front"].numpy() < 1.0
        pit = {"p": pit_summary(picked), "t": pit_summary([r["pit"]["t"] for r in results]),
               "h": pit_summary([r["pit"]["h"] for r in results]),
               "front": pit_summary([r["pit"]["front"] for r, keep in zip(results, pre) if keep])}
        method |= {"log": logs, "pit": pit, "empty": empty,
                   "solves": float(np.mean([r["solves"] for r in results])),
                   "seconds": float(np.mean([r["seconds"] for r in results]))}
        if world == "jump":
            method["branch"] = float(np.mean([r["branch"] for r in results]))
        return {"title": title, "count": len(results), "exact": method}

    def check(self, net, state: dict, key: str, results: list) -> dict:
        """Return a network's scores told the world's facts and its gap."""
        part = self.part(key, results)
        calibration = state.get("calibration") or {}
        with torch.no_grad():
            metrics, field, logs = network_scores(net, part, calibration.get("curve"), calibration.get("threshold"))
        exact = self.report["worlds"].get(key, {}).get("exact") or self.exact(key, results)["exact"]
        gap = {name: None if value is None else value - logs[name.removesuffix("_soft")]
               for name, value in exact["log"].items()}
        point = as_point(results, part)["field"]
        return {"network": metrics | {"log": logs}, "gap": gap, "ratio": ratios(point, field, part["targets"])}

    def history(self):
        """Score every backup and the latest checkpoint against the finished worlds."""
        finished = {}
        for key in self.keys:
            path = self.cache(LADDER[key][3]) / f"{key}.json"
            results = json.loads(path.read_text()) if path.exists() else []
            if len(results) >= min(self.args.count, self.batch(LADDER[key][3])["x"].shape[0]):
                kept = [r | {"index": i} for i, r in enumerate(results) if r["converged"]]
                if kept:
                    finished[key] = kept
        paths = sorted((self.root / "backups").glob("*/state.pt")) + [self.root / "state.pt"]
        rows = {(row["step"], row["weights"]): row for row in self.report["history"]}
        for n, path in enumerate(paths):
            self.publish(f"History: checkpoint {n + 1} of {len(paths)} ({path.parent.name}).")
            state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            for weights in ("served", "raw") if self.args.raw else ("served",):
                row = rows.get((state["step"], weights)) or {"step": state["step"], "name": path.parent.name,
                                                             "weights": weights, "worlds": {}}
                try:
                    net = Network.load(state, key="model" if weights == "raw" else None)
                    for key, results in finished.items():
                        scored = self.check(net, state, key, results)
                        row["worlds"][key] = {"gap": scored["gap"], "log": scored["network"]["log"]}
                    del net
                except Exception as error:
                    row["error"] = repr(error)
                rows[(state["step"], weights)] = row
            del state
        self.report["history"] = sorted(rows.values(), key=lambda row: (row["step"], row["weights"]))

    def run(self):
        totals = {key: min(self.args.count, self.batch(LADDER[key][3])["x"].shape[0]) for key in self.keys}
        total, done = sum(totals.values()), 0
        for key in self.keys:
            done = self.world(key, total, done)
            self.publish(f"{LADDER[key][0]} finished.")
        if self.args.backups:
            self.history()
        self.report["status"] = "finished"
        self.publish("Exact posterior ladder finished.")


def posterior_summary(r: dict, log_scale: float) -> dict:
    """Return a cached posterior's p(x) bands, jump probabilities, ranges with absolute log10 h and log scores."""
    return {"field": r["field_q"], "jumps": r["jumps"], "h": [v + log_scale for v in r["lh_q"]], "t": r["t_q"],
            "front": r["front_q"], "log": r["log"]["p_q_soft"], "log_h": r["log"]["h_soft"], "log_t": r["log"]["t_soft"]}


def gallery(runs: Path) -> dict:
    """Return per rung the converged cached snapshots with network inputs told the rung's facts and the posteriors."""
    out, batches = {}, {}
    for key, (title, extra, level, world) in LADDER.items():
        paths = (runs / ".reference").glob(f"exact-{VERSION}-{observation_key(WORLDS[world])}-*/{key}.json")
        sized = sorted((int(path.parent.name.rsplit("-", 1)[1]), path) for path in paths)
        if not sized:
            continue
        count, path = sized[-1]
        results = [(i, r) for i, r in enumerate(json.loads(path.read_text())) if r["converged"]]
        if not results:
            continue
        if (world, count) not in batches:
            batches[world, count] = fixed_set(runs, WORLDS[world], count, SEED, 2, "cpu", lambda *_, **__: None)
        part = subset(batches[world, count], [i for i, _ in results])
        part["facts"], part["stated"] = told_facts(part, extra, level)
        scale = torch.log10(part["scale"].double()).tolist()
        out[key] = {"title": title, "note": WORLDS[world].note,
                    "inputs": {name: part[name] for name in ("x", "v", "mask", "scale", "time", "facts")},
                    "targets": {name: part["targets"][name] for name in ("field", "h", "t", "front")},
                    "frames": [evaluate.finite(evaluate.frame(part, k) | {"index": i}) for k, (i, _) in enumerate(results)],
                    "posteriors": [evaluate.finite(posterior_summary(r, s)) for (_, r), s in zip(results, scale)]}
    return out


def network_view(net, rung: dict, curve: float | None) -> dict:
    """Return per snapshot the network's summary with log densities at the true p(x), and its gap to the posterior."""
    tg = rung["targets"]
    out, pred = evaluate.predict(net, rung["inputs"])
    if curve is not None:
        pred["curve"] = evaluate.band(out["field"], FIELD, 2 * curve)
    logs = {"field": log_density(out["field"], FIELD, tg["field"]), "h": log_density(out["h"], net.axes["h"], tg["h"]),
            "t": log_density(out["t"], net.axes["t"], tg["t"])}
    row = lambda k: {name: value if name == "axes" else tuple(v[k:k + 1] for v in value) if isinstance(value, tuple)
                     else value[k:k + 1] for name, value in pred.items()}
    scale = torch.log10(rung["inputs"]["scale"].double()).tolist()
    shown = ("field", "curve", "jumps", "h", "t", "front")
    predictions = [evaluate.finite({name: evaluate.summary(row(k), s).get(name) for name in shown} |
                                   {"log": logs["field"][k].tolist()}) for k, s in enumerate(scale)]
    return {"gaps": snapshot_gaps(rung, logs), "predictions": predictions}


def snapshot_gaps(rung: dict, logs: dict) -> list[dict]:
    """Return per snapshot the posterior minus the network log score: p(x) behind the front, h and t."""
    behind = evaluate.seen(rung["targets"]).numpy()
    rows = []
    for k, post in enumerate(rung["posteriors"]):
        ref = np.array([math.nan if v is None else v for v in post["log"]])
        net = logs["field"][k].double().numpy()
        keep = behind[k]
        complete = keep.any() and np.isfinite(ref[keep]).all() and np.isfinite(net[keep]).all()
        scalar = lambda name: (post[f"log_{name}"] - float(logs[name][k])
                               if post[f"log_{name}"] is not None and math.isfinite(float(logs[name][k])) else None)
        rows.append({"p": float(np.mean(ref[keep] - net[keep])) if complete else None, "h": scalar("h"), "t": scalar("t")})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare the network with exact grid posteriors on constant-p and "
                                                 "one-jump worlds.")
    parser.add_argument("run")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--count", type=int, default=64, help="snapshots per world")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--worlds", default="", help="comma-separated ladder keys; all by default")
    parser.add_argument("--backups", action="store_true", help="also score every backup checkpoint")
    parser.add_argument("--raw", action="store_true", help="score the raw weights instead of the served ones")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    ladder = None
    try:
        ladder = Ladder(args)
        ladder.run()
    except Stopped:
        if ladder is not None:
            ladder.publish("Stopped; every finished snapshot is saved and Continue resumes.", "stopped")
    except Exception as error:
        if ladder is not None:
            ladder.report["error"] = repr(error)
            ladder.publish(f"Failed: {error!r}; every finished snapshot is saved and Continue resumes.", "failed")
        raise


if __name__ == "__main__":
    main()
