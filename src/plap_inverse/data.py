import bisect
import functools
import itertools
import math
import multiprocessing
import os
import queue
from collections.abc import Callable
from dataclasses import dataclass, fields, replace

import numpy as np
import plap
import torch
from scipy.special import betaln

CELLS = 200
QUERIES = 64
GRID = 400
CHUNK = 512
JUMP = 0.3
GAP = 0.04
FORMAT = 3
P_TRAIN = ((2.3, 12.0),)
H_TRAIN = ((0.03, 30.0),)
QUERY_X = (np.arange(QUERIES) + 0.5) / QUERIES
QUERY_CELLS = (QUERY_X * CELLS).astype(int)
MAX_JUMPS = 3
PIECE = ("kind", "level", "end", "amplitude", "frequency", "phase")
THETA = 1 + MAX_JUMPS + len(PIECE) * (MAX_JUMPS + 1)
BREAKS = (int(0.05 * CELLS), int(0.95 * CELLS))
NOISE_FLOOR = -5.0
LEVELS = 65535


CLASSES = ("none", "gauss", "ramp", "signal", "relative", "uniform", "quantized", "student", "outliers", "correlated",
           "unknown")
UNKNOWN = len(CLASSES) - 1
POOL = ("skewed", "bimodal", "burst", "periodic", "steps")
NOVEL = ("cauchy", "jitter", "drift", "saturated")
FAMILIES = (*CLASSES[1:UNKNOWN], *POOL, *NOVEL)
TITLES = {
    "none": "None", "gauss": "Gaussian", "ramp": "Gaussian, σ changing along x", "signal": "Gaussian, variance ∝ u",
    "relative": "Multiplicative", "uniform": "Uniform", "quantized": "Quantization", "student": "Student-t, 3–10 df",
    "outliers": "Sparse outliers", "correlated": "Correlated", "unknown": "Unknown", "skewed": "Skewed",
    "bimodal": "Two-point ±σ", "burst": "Noise burst", "periodic": "Periodic interference", "steps": "Offset steps",
    "cauchy": "Cauchy", "jitter": "Position errors", "drift": "Random-walk drift", "saturated": "Saturation",
}
LAYOUTS = {"uniform": "Random positions", "grid": "Even grid", "clustered": "Two to four clusters",
           "window": "One-sided window", "gap": "Random with a gap", "interior": "Interior window",
           "repeated": "Repeated positions"}
TRAIN_LAYOUTS = (("uniform", 2.0), ("grid", 1.0), ("clustered", 1.0), ("window", 1.0), ("gap", 1.0))
TRAIN_NOISES = (("gauss", 3.0), *((name, 1.0) for name in CLASSES[2:UNKNOWN]))
HELD = "held out"
BANK_FIELDS = ("p", "jumps", "kinds", "waves", "zeta", "late", "pre", "h", "cells", "exact")
SERIES_FIELDS = ("stored", "window", "spacing", "jitter")
SENSORS = 4
SERIES = 16
FAULT_CLASSES = ("healthy", "stuck", "offset", "gain", "drift", "position", "noisy", "spikes", "lag", "step", "unknown")
FAULT_UNKNOWN = len(FAULT_CLASSES) - 1
FAULT_POOL = ("saturating", "oscillating", "intermittent")
FAULT_NOVEL = ("nonlinear", "crossed", "gaindrift")
FAULT_FAMILIES = (*FAULT_CLASSES[:FAULT_UNKNOWN], *FAULT_POOL, *FAULT_NOVEL)
SIZED = ("offset", "gain", "drift", "position", "noisy", "spikes", "lag", "step")
LEAST = {"stuck": 2, "drift": 3, "lag": 2, "step": 2, "oscillating": 3, "intermittent": 2, "gaindrift": 3}
FAULT_SHARE = 0.3
FAULT_SECOND = 0.15
FAULT_SIZES = {"offset": (0.005, 0.2), "gain": (0.02, 0.3), "position": (0.003, 0.05), "noisy": (10 ** -2.5, 0.2),
               "spikes": (0.3, 1.0), "lag": (1, 3)}
BIG_SIZES = {"offset": (0.2, 0.5), "gain": (0.3, 0.6), "position": (0.05, 0.15), "noisy": (0.2, 0.5),
             "spikes": (0.3, 1.0), "lag": (4, 6)}
SHARED = ("offset", "gain", "drift", "clock", "censor")
SHARED_TITLES = {"offset": "Offset", "gain": "Gain", "drift": "Baseline drift", "clock": "Clock rate",
                 "censor": "Detection limit"}
TRAIN_FAULTS = tuple((name, 1.0) for name in FAULT_CLASSES[1:FAULT_UNKNOWN])
TIERS = ("cheap", "expensive")
LABELS = ("unknown", *TIERS)
TIME = ("reading", "gap", "share", "sensor", *TIERS)
TIER_ENDS = 0.15
LABEL_MIX = (0.25, 0.75)
LAWS = ("plap", "boundary", "absorption", "porous", "bump", "reversed", "transport", "growth", "violation")
PHYSICS = ("plap", "boundary", "absorption", "porous", "violation")
LAW_CLASS = tuple(PHYSICS.index(name) if name in PHYSICS else -100 for name in LAWS)
TRAIN_LAWS = (("boundary", 1.0), ("absorption", 1.0), ("porous", 1.0), ("violation", 3.0))
LAW_TITLES = {"plap": "p-Laplacian", "boundary": "Changing boundary value", "absorption": "Absorption",
              "porous": "Porous-medium law", "bump": "Local bump", "reversed": "Reversed in time",
              "transport": "Transport", "growth": "Logistic growth", "violation": "Invariant violation"}
VIOLATIONS = ("step", "ripple", "mirror", "curve", "pulse")
BROKEN = 0.5
BLATANT = 10.0
BUMP = 0.8
FAULT_TITLES = {
    "healthy": "Healthy", "stuck": "Stuck or dead", "offset": "Offset", "gain": "Gain", "drift": "Drift over time",
    "position": "Position error", "noisy": "Excess noise", "spikes": "Spikes", "lag": "Clock lag",
    "step": "Calibration step", "unknown": "Unknown", "saturating": "Saturating", "oscillating": "Oscillating",
    "intermittent": "Intermittent zeros", "nonlinear": "Nonlinear response", "crossed": "Crossed wiring",
    "gaindrift": "Gain drift",
}
FACTS = ("noise", "family", "level", "healthy", "calibrated", "equal", "labels", "law", "flat", "jumps", "h", "t")
FACT_FAMILIES = CLASSES[1:UNKNOWN]
CLAIMS = ("healthy", "calibrated", "equal", "labels", "law", "flat")
OTHER = len(FACT_FAMILIES)
SOME = MAX_JUMPS + 1
FACT_CHOICES = {"noise": 2, "family": OTHER + 1, "jumps": SOME + 1}
LEADING = {"noise": 2, "family": OTHER, "jumps": SOME}
FACT_VALUES = {"level": (-6.0, 1.0), "h": (-1.0, 12.0), "t": (-34.0, 26.0)}
FACT_COLUMNS = 2 * len(CLAIMS) + sum(FACT_CHOICES.values()) + 2 * len(FACT_VALUES)
VALUE_AT = tuple(sum(2 if n in FACT_VALUES else LEADING.get(n, 1) for n in FACTS[:FACTS.index(name)]) for name in FACT_VALUES)
REFERENCE = ("family", "healthy", "calibrated", "equal", "law")
FACT_MODES = (("one", 0.4), ("some", 0.35), ("all", 0.15), ("reference", 0.1))
REFERENCE_MODES = (("reference", 1.0),)
FACT_TITLES = {"noise": "Noise present or absent", "family": "Noise family", "level": "Noise level",
               "healthy": "Faulty sensors or none", "calibrated": "Shared errors or none",
               "equal": "One or two sensor qualities", "labels": "Tier labels right or not",
               "law": "p-Laplacian or another law", "flat": "Constant pieces or slopes", "jumps": "Number of jumps",
               "h": "Boundary value h", "t": "Time t"}


@dataclass(frozen=True)
class Scenario:
    """Distribution of exponent fields, snapshots and observations; intervals are unions, mixtures are weighted."""

    title: str
    note: str
    split: str = "trained"
    p: tuple[tuple[float, float], ...] = P_TRAIN
    jumps: tuple[float, ...] = (0.25, 0.35, 0.25, 0.15)
    kinds: tuple[float, float, float] = (0.6, 0.2, 0.2)
    waves: tuple[float, float] = (0.5, 2.0)
    zeta: tuple[float, float] = (0.1, 1.0)
    late: tuple[float, float] = (1.0, 30.0)
    pre: float = 0.5
    h: tuple[tuple[float, float], ...] = H_TRAIN
    cells: int = CELLS
    exact: bool = False
    n: tuple[int, int] = (4, 128)
    layouts: tuple[tuple[str, float], ...] = TRAIN_LAYOUTS
    noises: tuple[tuple[str, float], ...] = TRAIN_NOISES
    sigma: tuple[float, float] = (1e-4, 1e-1)
    clean: float = 0.1
    rate: tuple[float, float] = (0.01, 0.06)
    readings: tuple[int, int] = (1, 1)
    single: float = 0.0
    stored: int = 1
    window: tuple[float, float] = (0.01, 3.0)
    spacing: str = "linear"
    jitter: float = 0.1
    fixed: float = 0.75
    dropout: float = 0.25
    latest: bool = False
    faults: tuple[tuple[str, float], ...] = ()
    faulty: float = 0.0
    oracle: bool = False
    mixed: float = 0.0
    layers: tuple[int, int] = (2, 3)
    extras: tuple[tuple[str, float], ...] = ()
    common: float = 0.0
    each: float = 0.5
    offset: tuple[float, float] = (0.002, 0.05)
    gain: tuple[float, float] = (0.004, 0.1)
    censor: tuple[float, float] = (0.002, 0.05)
    clock: tuple[float, float] = (0.0, 0.2)
    crowd: tuple[float, float] = (0.0, FAULT_SHARE)
    big: bool = False
    tiers: float = 0.0
    expensive: tuple[float, float] = (0.0, 1.0)
    precision: tuple[float, float] = (0.01, 0.3)
    cheap_faults: tuple[float, float] = (0.05, 0.4)
    expensive_faults: tuple[float, float] = (0.0, 0.02)
    labels: tuple[tuple[str, float], ...] = (("none", 0.25), ("all", 0.35), ("some", 0.4))
    wrong: tuple[float, float] = (0.0, 0.5)
    joining: tuple[float, float] = (0.0, 0.5)
    joined: float = 0.2
    laws: tuple[tuple[str, float], ...] = ()
    bump: tuple[float, float] = (1.0, 2.0)
    facts: float = 0.0

    def __repr__(self) -> str:
        shown = [f.name for f in fields(self) if f.name not in PLAIN or getattr(self, f.name) != PLAIN[f.name]]
        return f"Scenario({', '.join(f'{name}={getattr(self, name)!r}' for name in shown)})"


PLAIN = {f.name: f.default for f in fields(Scenario) if f.name in ("readings", "single", "stored", "window", "spacing",
                                                                    "jitter", "fixed", "dropout", "latest", "faults",
                                                                    "faulty", "oracle", "mixed", "layers",
                                                                    "extras", "common", "each", "offset", "gain",
                                                                    "censor", "clock", "crowd", "big", "tiers",
                                                                    "expensive", "precision", "cheap_faults",
                                                                    "expensive_faults", "labels", "wrong", "joining",
                                                                    "joined", "laws", "bump", "facts")}


def bank_fields(s: Scenario) -> tuple:
    """Return the settings that determine a scenario's bank, with series settings for stored series."""
    names = (BANK_FIELDS + (SERIES_FIELDS if s.stored > 1 else ()) + (("laws",) if s.laws else ())
             + (("bump",) if any(name == "bump" for name, _ in s.laws) else ()))
    return tuple((name, getattr(s, name)) for name in names)


TRAIN = Scenario("Training", "The distribution the network learns from, with the pool of unknown noise.",
                 noises=TRAIN_NOISES + tuple((name, 0.25) for name in POOL), readings=(2, SERIES), single=0.5,
                 stored=SERIES, faults=TRAIN_FAULTS + tuple((name, 0.25) for name in FAULT_POOL), faulty=0.4,
                 mixed=0.5, common=0.5, tiers=0.5)
SERIES_SET = Scenario("Series", "2–16 readings of one field at equal intervals over 0.01–3 hit times, fixed sensors "
                      "or new positions per reading, readings dropped at random; estimates refer to the latest "
                      "reading.", n=(32, 128), readings=(2, SERIES), stored=SERIES)
CALIBRATION = Scenario("Calibration", "Fresh fields and observations from the training distribution for the "
                       "curve-wide band and the confidence threshold.")
CALIBRATION_MIX = replace(TRAIN, title="Calibration mix", note="Fresh fields and observations from the training "
                          "distribution without the pool of unknown noise or faults, for the serve choice, the "
                          "curve-wide band and the confidence threshold.", noises=TRAIN_NOISES,
                          faults=TRAIN_FAULTS, faulty=0.0, tiers=0.0)
OTHERS = replace(TRAIN, title="Other laws", note="Fields of the trained other laws for the training batches.",
                 laws=TRAIN_LAWS)
TIER_SET = replace(SERIES_SET, title="Sensor tiers", note="Fixed sensors of two tiers: cheap ones with the "
                   "snapshot's noise and 5–40 % of them faulty, expensive ones (none to all of them) with 0.01–0.3 "
                   "times that noise and at most 2 % faulty. Tier labels are missing, given for every sensor or for "
                   "some, and up to half of the given ones are wrong; up to half of the sensors of a series join at a "
                   "later reading.", single=0.25, fixed=1.0, faults=TRAIN_FAULTS, tiers=1.0)

TESTS = {
    "standard": Scenario("Standard", "Fresh fields and observations from the training distribution, without the "
                         "pool of unknown noise."),
    "fine": Scenario("Fine grid", "The Standard fields, times and labels with observations solved on 800 cells "
                     "and stored as 32-bit floats.", cells=800, exact=True),
    "many": Scenario("Many jumps", "Five to seven jumps; training has at most three.", HELD,
                     jumps=(0, 0, 0, 0, 0, 1, 1, 1)),
    "wiggly": Scenario("Wiggly", "One smooth wave of three to six periods; training waves have at most two.", HELD,
                       jumps=(1,), kinds=(0, 0, 1), waves=(3.0, 6.0)),
    "p_out": Scenario("p outside", "Constant pieces in 2.05–2.3 and 12–14, outside the trained 2.3–12.", HELD,
                      p=((2.05, 2.3), (12.0, 14.0)), kinds=(1, 0, 0)),
    "h_out": Scenario("h outside", "Boundary values 0.003–0.03 and 30–300, outside the trained 0.03–30.", HELD,
                      h=((0.003, 0.03), (30.0, 300.0))),
    "cauchy": Scenario("Cauchy noise", "Cauchy noise of scale 0.01–10 % of h; trained tails have 3–10 degrees of "
                       "freedom.", HELD, noises=(("cauchy", 1.0),), clean=0.0),
    "dense": Scenario("Dense outliers", "15–30 % of the samples replaced by random values in [0, h]; training replaces "
                      "at most 6 %.", HELD, noises=(("outliers", 1.0),), rate=(0.15, 0.3), clean=0.0),
    "loud": Scenario("Very strong noise", "Gaussian noise of 10–30 % of h; training has at most 10 %.", HELD,
                     noises=(("gauss", 1.0),), sigma=(0.1, 0.3), clean=0.0),
    "jitter": Scenario("Position errors", "Exact values read at positions with Gaussian errors of 0.1–2 % of the "
                       "domain; the positions given are the intended ones.", HELD, noises=(("jitter", 1.0),),
                       sigma=(1e-3, 2e-2), clean=0.0),
    "drift": Scenario("Drift", "A random walk along x whose standard deviation grows from 0 at x = 0 to 0.01–10 % "
                      "of h at x = 1.", HELD, noises=(("drift", 1.0),), clean=0.0),
    "saturated": Scenario("Saturation", "Gaussian noise, then every value above 50–90 % of h clipped to that level.",
                          HELD, noises=(("saturated", 1.0),), clean=0.0),
    "interior": Scenario("Interior window", "16–128 samples in a window of width 0.15–0.35 at least 0.15 from both "
                         "ends; training windows contain an end.", HELD, n=(16, 128), layouts=(("interior", 1.0),)),
    "repeated": Scenario("Repeated positions", "Each position measured two to four times; training positions never "
                         "coincide.", HELD, layouts=(("repeated", 1.0),)),
    "more": Scenario("Many points", "160–256 samples; training has 4–128.", HELD, n=(160, 256)),
    "clean": Scenario("Clean", "One constant p, no noise, 128 samples on an even grid and the front still moving: the data "
                      "determine p behind the front, so error and range width show how sharp the network gets.",
                      jumps=(1.0,), kinds=(1.0, 0.0, 0.0), pre=1.0, n=(128, 128), layouts=(("grid", 1.0),),
                      noises=(("gauss", 1.0),), clean=1.0),
    "series": SERIES_SET,
    "latest": replace(SERIES_SET, title="Latest reading", note="The Series snapshots with every earlier reading "
                      "removed: the gap to Series is the gain from the history.", latest=True),
    "long": replace(SERIES_SET, title="Long series", note="32–64 readings of 4 sensors each (128–256 samples); training "
                    "has at most 16 readings and 128 samples.", split=HELD, n=(128, 256), readings=(32, 64), stored=64),
    "logspaced": replace(SERIES_SET, title="Log-spaced readings", note="Readings at log-spaced times over the window; "
                         "training readings have equal intervals.", split=HELD, spacing="log", jitter=0.0),
    "brief": replace(SERIES_SET, title="Very short windows", note="Windows of 0.0005–0.005 hit times: nearly identical "
                     "readings; training windows span at least 0.01.", split=HELD, window=(5e-4, 5e-3)),
    "span": replace(SERIES_SET, title="Very long windows", note="Windows of 5–20 hit times ending 10–30 hit times after "
                    "the hit; training windows span at most 3.", split=HELD, window=(5.0, 20.0), pre=0.0,
                    late=(10.0, 30.0)),
    "faults": replace(SERIES_SET, title="Sensor faults", note="Series and single readings by fixed sensors with 1 sensor "
                      "or up to 30 % of them faulty: stuck from a random reading on, offset, gain, drift, position "
                      "error, excess noise, spikes, clock lag or a calibration step; 15 % of them have a second fault.",
                      single=0.25, fixed=1.0, faults=TRAIN_FAULTS, faulty=1.0),
    "removed": replace(SERIES_SET, title="Faulty sensors removed", note="The Sensor faults snapshots without the faulty "
                       "sensors: the gap to Sensor faults is the cost of the faults.", single=0.25, fixed=1.0,
                       faults=TRAIN_FAULTS, faulty=1.0, oracle=True),
    "unseen": replace(SERIES_SET, title="Unseen faults", note="Fault types that training never contains: nonlinear "
                      "response, crossed wiring, gain drift.", split=HELD, single=0.25, fixed=1.0,
                      faults=tuple((name, 1.0) for name in FAULT_NOVEL), faulty=1.0),
    "mixed": Scenario("Mixed noise", "Two or three noise components of trained families at once, as in training.",
                      mixed=1.0),
    "stack": Scenario("Noise stack", "Four or five noise components at once; training combines at most three.", HELD,
                      mixed=1.0, layers=(4, 5)),
    "novel_mix": Scenario("Mixed with unseen noise", "A trained noise family combined with Cauchy noise, position "
                          "errors, drift or saturation, which training never contains.", HELD, mixed=1.0,
                          extras=tuple((name, 1.0) for name in NOVEL)),
    "shared": replace(SERIES_SET, title="Shared errors", note="Errors common to all sensors as in training: offset, "
                      "gain, detection limit, baseline drift and clock rate.", common=1.0),
    "calibration_out": replace(SERIES_SET, title="Large shared offset and gain", note="Offsets and baseline drifts "
                               "common to all sensors of 5–20 % of h and gain errors of 0.1–0.3 decades; training "
                               "reaches 5 % and 0.1 decades.", split=HELD, single=0.25, common=1.0, each=1.0, offset=(0.05, 0.2),
                               gain=(0.1, 0.3), censor=(0.0, 0.0), clock=(0.0, 0.0)),
    "censored_out": replace(SERIES_SET, title="High detection limit", note="Values below 5–20 % of h are reported at "
                            "the limit or below it; training limits reach 5 %.", split=HELD, single=0.25, common=1.0,
                            each=1.0, offset=(0.0, 0.0), gain=(0.0, 0.0), censor=(0.05, 0.2), clock=(0.0, 0.0)),
    "clock_out": replace(SERIES_SET, title="Clock rate error", note="The series clock runs 20–50 % fast or slow; "
                         "training reaches 20 %.", split=HELD, common=1.0, each=1.0, offset=(0.0, 0.0),
                         gain=(0.0, 0.0), censor=(0.0, 0.0), clock=(0.2, 0.5)),
    "crowded": replace(SERIES_SET, title="Many faulty sensors", note="40–60 % of the fixed sensors faulty; training "
                       "reaches 30 %.", split=HELD, single=0.25, fixed=1.0, faults=TRAIN_FAULTS, faulty=1.0,
                       crowd=(0.4, 0.6)),
    "big_faults": replace(SERIES_SET, title="Large faults", note="Trained fault types with sizes beyond the trained "
                          "ranges.", split=HELD, single=0.25, fixed=1.0, faults=TRAIN_FAULTS, faulty=1.0, big=True),
    "tiers": TIER_SET,
    "unlabeled": replace(TIER_SET, title="Tier labels unknown", note="The Sensor tiers snapshots without tier labels.",
                         labels=(("none", 1.0),)),
    "labeled": replace(TIER_SET, title="Tier labels correct", note="The Sensor tiers snapshots with a correct label on "
                       "every sensor: the gap to Tier labels unknown is the value of knowing the tiers.",
                       labels=(("all", 1.0),), wrong=(0.0, 0.0)),
    "mislabeled": replace(TIER_SET, title="Tier labels half wrong", note="The Sensor tiers snapshots with a label "
                          "on every sensor, each wrong with probability 1/2, so the labels carry no information: the "
                          "gap to Tier labels unknown is the cost of trusting them.", labels=(("all", 1.0),),
                          wrong=(0.5, 0.5)),
    "precise": replace(TIER_SET, title="Very precise sensors", note="Expensive sensors with 0.001–0.005 times the "
                       "snapshot's noise; training reaches down to 0.01.", split=HELD, precision=(0.001, 0.005)),
    "failing": replace(TIER_SET, title="Failing cheap sensors", note="50–80 % of the cheap sensors faulty; training "
                       "reaches 40 %.", split=HELD, cheap_faults=(0.5, 0.8)),
    "laws": replace(SERIES_SET, title="Other laws", note="The trained other laws: a boundary value that rises or falls "
                    "over time, absorption, the porous-medium law and blatant violations (steps, ripples, mirrored "
                    "profiles, random curves and pulses over time that break an invariant by at least half of h). No "
                    "estimate of p(x), h or t applies.", single=0.5, laws=TRAIN_LAWS),
    "bump": Scenario("Local bump", "Blatant: p-Laplacian profiles with a smooth bump of 1–2 times h that raises u by "
                     "at least 0.8 h along x, which no p(x) allows. Only an excursion of 8 standard deviations of the "
                     "largest trained noise (10 % of h) or a run of aligned outliers could produce it. Noise at most "
                     "1 % of the largest value and 64–128 samples at random or even positions.", HELD, n=(64, 128),
                     layouts=(("uniform", 1.0), ("grid", 1.0)), sigma=(1e-4, 1e-2), laws=(("bump", 1.0),)),
    "reversed": replace(SERIES_SET, title="Reversed in time", note="Blatant: series of p-Laplacian profiles read "
                        "backwards, so the front recedes, which no p(x) allows. Fixed sensors, 8–16 readings over "
                        "0.3–3 hit times before the hit, noise at most 1 % of h.", split=HELD, single=0.0, fixed=1.0,
                        readings=(8, SERIES), window=(0.3, 3.0), pre=1.0, sigma=(1e-4, 1e-2),
                        laws=(("reversed", 1.0),)),
    "transport": replace(SERIES_SET, title="Transport", note="Subtle: the p-Laplacian with a drift term of 0.2–2 "
                         "domain lengths per hit time toward either end. Some snapshots are consistent with another "
                         "p(x).", split=HELD, single=0.5, laws=(("transport", 1.0),)),
    "growth": replace(SERIES_SET, title="Logistic growth", note="Subtle: the p-Laplacian with a source r u (1 − u/h) "
                      "of 0.3–5 per hit time. Some snapshots are consistent with another p(x).", split=HELD,
                      single=0.5, laws=(("growth", 1.0),)),
}



def _paired() -> dict:
    """Map each set to the first set with its bank on the training grid."""
    first = {}
    for key, s in TESTS.items():
        first.setdefault(bank_fields(replace(s, cells=CELLS, exact=False)), key)
    return {key: first[bank_fields(replace(s, cells=CELLS, exact=False))] for key, s in TESTS.items()
            if first[bank_fields(replace(s, cells=CELLS, exact=False))] != key}


PAIRED = _paired()
SINGLE = {key: s for key, s in TESTS.items() if s.readings[1] == 1 and not s.laws}
GAUSSIAN = replace(TESTS["standard"], title="Gaussian", note="The Standard fields with Gaussian noise only, for "
                   "references that assume it.", noises=(("gauss", 1.0),))


def encode(u: np.ndarray) -> np.ndarray:
    """Store u/h in [0, 1] as 16-bit fixed point."""
    return (np.round(np.clip(u, 0.0, 1.0) * LEVELS) - 32768).astype(np.int16)


def decode(u: torch.Tensor) -> torch.Tensor:
    """Return stored profiles u/h as float32."""
    return (u.float() + 32768) / LEVELS if u.dtype == torch.int16 else u.float()


def quantization(u: torch.Tensor) -> float:
    """Return the standard deviation of the storage rounding of u/h."""
    return 1 / LEVELS / math.sqrt(12) if u.dtype == torch.int16 else 0.0


def resolution(u: torch.Tensor) -> float:
    """Return the storage step of u/h, or a float tolerance for unrounded profiles."""
    return 1 / LEVELS if u.dtype == torch.int16 else 1e-9


@dataclass
class Bank:
    """Solutions u/h per exponent field in series of `stored` times, latest last."""

    field: torch.Tensor
    jumps: torch.Tensor
    theta: torch.Tensor
    h: torch.Tensor
    hit: torch.Tensor
    t: torch.Tensor
    front: torch.Tensor
    u: torch.Tensor
    stored: int = 1
    law: torch.Tensor | None = None
    strength: torch.Tensor | None = None

    @property
    def cells(self) -> int:
        return self.u.shape[-1] - 1

    def query_cells(self) -> torch.Tensor:
        return (query_x(self.field.device) * self.field.shape[1]).long()

    def tensors(self) -> dict:
        return {key: value for key, value in vars(self).items() if torch.is_tensor(value)}

    def to(self, device, keep: tuple[str, ...] = ()) -> "Bank":
        moved = {key: value if key in keep else value.to(device) for key, value in self.tensors().items()}
        return Bank(**moved, stored=self.stored)

    def latest(self) -> "Bank":
        """Return the bank with only the latest time of each series."""
        if self.stored == 1:
            return self
        last = slice(self.stored - 1, None, self.stored)
        return replace(self, t=self.t[:, last].contiguous(), front=self.front[:, last].contiguous(),
                       u=self.u[:, last].contiguous(), stored=1)

    def replace(self, rows: "Bank", start: int) -> int:
        """Overwrite rows from start on, wrapping around, with the rows of another bank; return the next start."""
        size, count = self.h.shape[0], rows.h.shape[0]
        index = (start + torch.arange(count)) % size
        for key, value in rows.tensors().items():
            target = getattr(self, key)
            target[index.to(target.device)] = value.to(target.device)
        return (start + count) % size


def draw(rng: np.random.Generator, intervals, count: int, log: bool = False) -> np.ndarray:
    """Draw uniformly from a union of intervals, optionally in log scale."""
    spans = np.array([(math.log(a), math.log(b)) if log else (a, b) for a, b in intervals])
    lengths = spans[:, 1] - spans[:, 0]
    pick = rng.choice(len(spans), count, p=lengths / lengths.sum())
    values = rng.uniform(spans[pick, 0], spans[pick, 1])
    return np.exp(values) if log else values


_TABLE = np.linspace(2.02, 16.0, 800)
_LOG_TSTAR = np.array([-p * math.log10(plap.front_constant(p)) for p in _TABLE])


def log_hitting_time(p, h=1.0):
    """Return log10 of the hitting time of the constant-p problem with boundary value h."""
    return np.interp(p, _TABLE, _LOG_TSTAR) + (2 - np.asarray(p)) * np.log10(h)


def piece_values(params: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate one piece (kind, level, end, amplitude, frequency, phase) at its cell centres x."""
    kind, level, end, amplitude, frequency, phase = params
    if kind == 0:
        return np.full(x.shape, level)
    if kind == 1:
        span = max(x[-1] - x[0], 1e-9)
        return level + (end - level) * (x - x[0]) / span
    return level + amplitude * np.sin(2 * math.pi * frequency * x + phase)


def draw_piece(rng: np.random.Generator, s: Scenario, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Draw one piece of an exponent field, constant, linear or a wave; return its values and parameters."""
    params = np.full(len(PIECE), np.nan)
    params[0] = kind = rng.choice(3, p=np.array(s.kinds) / sum(s.kinds))
    params[1] = draw(rng, s.p, 1)[0]
    if kind == 1:
        params[2] = draw(rng, s.p, 1)[0]
    elif kind == 2:
        params[3] = rng.uniform(0.3, 2.0)
        params[4] = rng.uniform(*s.waves)
        params[5] = rng.uniform(0, 2 * math.pi)
    return piece_values(params, x), params


def draw_field(rng: np.random.Generator, s: Scenario, jumps: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return p at the cell centres, the positions of its jumps and its parameters; breaks lie on the 200-cell grid."""
    count = rng.choice(len(s.jumps), p=np.array(s.jumps) / sum(s.jumps)) if jumps is None else jumps
    low, high = BREAKS
    while True:
        breaks = np.sort(rng.choice(np.arange(low, high + 1), count, replace=False))
        if np.diff(np.concatenate([[0], breaks, [CELLS]])).min() >= GAP * CELLS:
            break
    ratio = s.cells // CELLS
    x = (np.arange(s.cells) + 0.5) / s.cells
    lo, hi = min(a for a, _ in s.p), max(b for _, b in s.p)
    p = np.empty(s.cells)
    theta = np.full(THETA, np.nan)
    edges = [0, *(ratio * breaks), s.cells]
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        for _ in range(100):
            values, params = draw_piece(rng, s, x[a:b])
            piece = np.clip(values, lo, hi)
            if a == 0 or abs(piece[0] - p[a - 1]) >= JUMP:
                break
        else:
            raise ValueError("could not draw a piece with the required jump")
        p[a:b] = piece
        if k <= MAX_JUMPS:
            start = 1 + MAX_JUMPS + len(PIECE) * k
            theta[start:start + len(PIECE)] = params
    if count <= MAX_JUMPS:
        theta[0] = count
        theta[1:1 + count] = breaks
    else:
        theta[:] = np.nan
    marks = np.array([b / CELLS for b in breaks if abs(p[ratio * b] - p[ratio * b - 1]) >= JUMP / 2])
    return p, marks, theta


def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split parameters (..., THETA) into jump counts, break cells and pieces (..., MAX_JUMPS + 1, len(PIECE))."""
    pieces = theta[..., 1 + MAX_JUMPS:].reshape(*theta.shape[:-1], MAX_JUMPS + 1, len(PIECE))
    return theta[..., 0], theta[..., 1:1 + MAX_JUMPS], pieces


def build_field(theta: np.ndarray, cells: int = CELLS, s: Scenario = TRAIN) -> np.ndarray:
    """Return p at the cell centres for parameters (..., THETA) with K fixed or varying; break cells may be fractional."""
    shape = theta.shape[:-1]
    flat = theta.reshape(-1, THETA)
    count, breaks, pieces = unpack(flat)
    count = count.astype(int)
    used = np.arange(MAX_JUMPS)[None] < count[:, None]
    starts = np.where(used, np.floor(np.nan_to_num(breaks)) * (cells // CELLS), np.inf)
    cell = np.arange(cells)
    index = (cell[None, :, None] >= starts[:, None, :]).sum(-1)
    first = np.concatenate([np.zeros((len(flat), 1)), starts], 1)
    last = np.concatenate([starts, np.full((len(flat), 1), np.inf)], 1)
    last = np.minimum(np.where(np.isfinite(last), last, cells), cells) - 1
    rows = np.arange(len(flat))[:, None]
    x = (cell + 0.5) / cells
    kind, level, end, amplitude, frequency, phase = np.moveaxis(pieces[rows, index], -1, 0)
    x0, x1 = ((np.take_along_axis(v, index, 1) + 0.5) / cells for v in (first, last))
    linear = level + (end - level) * (x - x0) / np.maximum(x1 - x0, 1e-9)
    wave = level + amplitude * np.sin(2 * math.pi * frequency * x + phase)
    value = np.where(kind == 0, level, np.where(kind == 1, linear, wave))
    lo, hi = min(a for a, _ in s.p), max(b for _, b in s.p)
    return np.clip(value, lo, hi).reshape(*shape, cells)


def break_configurations(count: int) -> int:
    """Return the number of sorted break cells with the minimum gap."""
    low, high = BREAKS
    gap = int(round(GAP * CELLS))
    return math.comb(high - low + 1 - (gap - 1) * (count - 1), count) if count else 1


@functools.cache
def _wave_shifts() -> tuple[np.ndarray, np.ndarray]:
    amplitude = 0.3 + 1.7 * (np.arange(64) + 0.5) / 64
    angle = 2 * math.pi * (np.arange(256) + 0.5) / 256
    shift = np.sort((amplitude[:, None] * np.sin(angle[None])).ravel())
    return shift, np.r_[0.0, np.cumsum(shift)]


def _acceptance(previous: np.ndarray, s: Scenario) -> np.ndarray:
    """Integrate the jump constraint over levels and clipped wave starts."""
    shift, prefix = _wave_shifts()
    lo, hi = min(a for a, _ in s.p), max(b for _, b in s.p)
    width = sum(b - a for a, b in s.p)
    wave = s.kinds[2] / sum(s.kinds)

    def positive_part(x):
        n = np.searchsorted(shift, x)
        return (1 - wave) * np.maximum(x, 0) + wave * (x * n - prefix[n]) / len(shift)

    def cdf(x):
        return sum(positive_part(x - a) - positive_part(x - b) for a, b in s.p) / width

    left = np.where(previous - lo >= JUMP, cdf(previous - JUMP), 0.0)
    right = np.where(hi - previous >= JUMP, 1.0 - cdf(previous + JUMP), 0.0)
    return np.clip(left + right, 0.0, 1.0)


def log_prior(theta: np.ndarray, s: Scenario = TRAIN) -> np.ndarray:
    """Return log densities of active pieces and any supplied auxiliary parameters."""
    shape = theta.shape[:-1]
    flat = theta.reshape(-1, THETA)
    count, breaks, pieces = unpack(flat)
    out = np.full(len(flat), -np.inf)
    low, high = BREAKS
    supports = [s.p, s.p, ((0.3, 2.0),), (s.waves,), ((0.0, 2 * math.pi),)]
    with np.errstate(divide="ignore"):
        kinds = np.log(np.array(s.kinds) / sum(s.kinds))
    required = {0: (1,), 1: (1, 2), 2: (1, 3, 4, 5)}
    valid = np.isfinite(count) & (count >= 0) & (count <= MAX_JUMPS) & (count == np.floor(count))
    valid &= count < len(s.jumps)
    indices = np.flatnonzero(valid)
    field = build_field(flat[indices], CELLS, s)
    for f, r in zip(field, indices):
        k = int(count[r])
        cells = np.floor(breaks[r, :k])
        if not s.jumps[k] or not np.isfinite(cells).all():
            continue
        if k and (cells.min() < low or cells.max() > high or np.diff(cells).min(initial=CELLS) < GAP * CELLS):
            continue
        total = math.log(s.jumps[k] / sum(s.jumps)) - math.log(break_configurations(k))
        for j, piece in enumerate(pieces[r, :k + 1]):
            kind = piece[0]
            if kind not in required or not np.isfinite(piece[list(required[kind])]).all():
                total = -np.inf
                break
            total += kinds[int(kind)]
            for value, intervals in zip(piece[1:], supports):
                if not np.isnan(value):
                    total += (-math.log(sum(b - a for a, b in intervals))
                              if any(a <= value <= b for a, b in intervals) else -np.inf)
        if k and np.isfinite(total):
            edges = cells.astype(int)
            previous = f[edges - 1]
            accept = _acceptance(previous, s)
            if np.any(np.abs(f[edges] - previous) < JUMP) or np.any(accept <= 0):
                continue
            total -= np.log(accept).sum()
        out[r] = total
    return out.reshape(shape)


def jump_cells(jumps: np.ndarray) -> np.ndarray:
    """Mark the query cells that contain a jump."""
    marks = np.zeros(QUERIES, dtype=bool)
    marks[np.minimum((jumps * QUERIES).astype(int), QUERIES - 1)] = True
    return marks


def time_grid(fields: np.ndarray, h: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """Return log-spaced output times from the front at 0.05 to well past the hit."""
    lt = log_hitting_time(fields, h[:, None])
    lo = lt[:, 0] + fields[:, 0] * math.log10(0.05)
    hi = lt.max(1) + 3.5 + extra
    return 10 ** np.linspace(lo, hi, GRID, axis=1)


def hit_time(grid: np.ndarray, fronts: np.ndarray, i: int) -> float:
    """Extrapolate log t against log front from the last two rows before the hit."""
    if i < 2 or fronts[i - 2] <= 0:
        return grid[i]
    lt, lf = np.log(grid[i - 2:i]), np.log(fronts[i - 2:i])
    if lf[1] <= lf[0]:
        return grid[i]
    slope = (lt[1] - lt[0]) / (lf[1] - lf[0])
    estimate = math.exp(min(lt[1] - slope * lf[1], math.log(grid[i])))
    return min(grid[i], max(np.nextafter(grid[i - 1], grid[i]), estimate))


def problems(fields: np.ndarray, h: np.ndarray, terms: list | None = None) -> list:
    """Return solver problems (p, h), or (p, h, terms) for another law."""
    if terms is None:
        return [(f.tolist(), float(v)) for f, v in zip(fields, h)]
    return [(f.tolist(), float(v), *([extra] if extra else [])) for f, v, extra in zip(fields, h, terms)]


def constrain_front(field: np.ndarray, h: float, grid: np.ndarray, fronts: np.ndarray) -> float:
    """Bound support and arrival by successive constant-exponent comparison solutions."""
    edges = np.append(np.flatnonzero(field[1:] != field[:-1]) + 1, len(field))
    p = field[edges - 1]
    widths = np.diff(edges, prepend=0) / len(field)
    integral = 0.5 * np.exp(betaln(0.5, 1 + 1 / (p - 2)))
    durations = widths**p * (integral / h)**(p - 2) * (p - 2) / (2 * p * (p - 1))
    elapsed = np.cumsum(durations)
    n = np.searchsorted(grid, elapsed[-1])
    if n:
        times = grid[:n]
        j = np.searchsorted(elapsed, times, side="right")
        before = np.where(j == 0, 0.0, elapsed[j - 1])
        fraction = ((times - before) / durations[j]) ** (1 / p[j])
        left = np.where(j == 0, 0, edges[j - 1]) / len(field)
        limit = left + widths[j] * fraction
        fronts[:n] = np.minimum(fronts[:n], np.minimum(limit, np.nextafter(np.float32(1), np.float32(0))))
    return float(elapsed[-1])


def solved_hit(solved: dict, row: int) -> float:
    """Return a bounded arrival time for a resolved field."""
    grid, fronts = solved["grid"][row], solved["fronts"][row]
    if not solved["ok"][row] or fronts[-1] < 1:
        return math.nan
    i = int(np.argmax(fronts >= 1))
    return max(solved["earliest"][row], hit_time(grid, fronts, i))


def solve_fields(fields: np.ndarray, h: np.ndarray, threads: int | None = None, terms: list | None = None,
                 at: float | None = None) -> dict:
    """Solve each field on an expanding grid with an optional prescribed observation time."""
    count, cells = fields.shape
    extra = np.zeros(count)
    result = {"grid": np.zeros((count, GRID)), "fronts": np.full((count, GRID), np.nan),
              "u": np.zeros((count, GRID, cells + 1), dtype=np.float32), "ok": np.zeros(count, bool),
              "reach": np.ones(count), "start": np.zeros(count), "earliest": np.zeros(count)}
    todo = np.arange(count)
    for _ in range(4):
        grid = time_grid(fields[todo], h[todo], extra[todo])
        if at is not None:
            inside = np.flatnonzero((grid[:, 0] < at) & (at < grid[:, -1]))
            nearest = np.abs(np.log(grid[inside] / at)).argmin(1)
            grid[inside, nearest] = at
        rows = None if terms is None else [terms[i] for i in todo]
        out = plap.solve_batch(problems(fields[todo], h[todo], rows), grid.tolist(), cells=cells, threads=threads)
        fronts = out["fronts"]
        plain = np.ones(len(todo), bool) if rows is None else np.array([not row for row in rows], dtype=bool)
        small = out["u"][:, -1, -2] < 1e-6 * h[todo]
        unresolved = np.flatnonzero(plain & out["ok"] & ((fronts[:, -1] < 1.0) | small))
        if len(unresolved):
            indices = todo[unresolved]
            refined = plap.solve_batch(problems(fields[indices], h[indices]), grid[unresolved].tolist(),
                                       cells=cells, threads=threads, rtol=1e-9, atol=1e-14)
            for key in ("fronts", "u", "ok", "t_start"):
                out[key][unresolved] = refined[key]
        fronts[plain] = np.minimum.accumulate(fronts[plain, ::-1], axis=1)[:, ::-1]
        for i in np.flatnonzero(plain & out["ok"]):
            r = todo[i]
            result["earliest"][r] = constrain_front(fields[r], h[r], grid[i], fronts[i])
        reached = out["ok"] & (fronts[:, -1] >= 1.0)
        late = np.array([reached[r] and 30 * grid[r, np.argmax(fronts[r] >= 1.0)] <= grid[r, -1]
                         for r in range(len(todo))])
        moving = fronts[:, -1] > fronts[:, -GRID // 10] + 1e-6
        if terms is not None:
            stalled = ~plain & out["ok"] & ~reached & ~moving & (fronts[:, -1] > 0.05)
            result["reach"][todo[stalled]] = fronts[stalled, -1]
            late = late | stalled
        rows = todo[late]
        result["grid"][rows] = grid[late]
        result["fronts"][rows] = fronts[late]
        result["u"][rows] = out["u"][late] / h[rows, None, None]
        result["start"][rows] = out["t_start"][late]
        result["ok"][rows] = True
        todo = todo[out["ok"] & ~late & (moving | reached)]
        extra[todo] += 6.0
        if not len(todo):
            break
    return result


def continued(solved: dict, rows: np.ndarray, items: list, times: list, cells: int, threads: int | None) -> dict:
    """Solve each problem at its ascending times, continuing from the solved state at the grid time before each."""
    groups = {True: [], False: []}
    for i, (r, t) in enumerate(zip(rows, times)):
        grid, start = solved["grid"][r], solved["start"][r]
        cut = np.searchsorted(grid, t, "right") - 1
        cut = np.where((t > start) & (cut >= 0) & (grid[np.maximum(cut, 0)] >= start), cut, -1)
        edges = np.flatnonzero(np.diff(cut)) + 1
        for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(t)]):
            groups[bool(cut[lo] >= 0)].append((i, r, int(cut[lo]), lo, hi))
    width = max((len(t) for t in times), default=0)
    out = {"u": np.zeros((len(items), width, cells + 1)), "fronts": np.zeros((len(items), width)),
           "ok": np.ones(len(items), bool)}
    for restart, group in groups.items():
        if not group:
            continue
        span = max(hi - lo for _, _, _, lo, hi in group)
        padded = [np.r_[times[i][lo:hi], np.full(span - hi + lo, times[i][hi - 1])].tolist() for i, _, _, lo, hi in group]
        extra = {"starts": [(float(solved["grid"][r, g]), (solved["u"][r, g] * items[i][1]).astype(float).tolist())
                            for i, r, g, _, _ in group]} if restart else {}
        result = plap.solve_batch([items[i] for i, *_ in group], padded, cells=cells, threads=threads, **extra)
        for k, (i, _, _, lo, hi) in enumerate(group):
            out["u"][i, lo:hi] = result["u"][k, :hi - lo]
            out["fronts"][i, lo:hi] = result["fronts"][k, :hi - lo]
            out["ok"][i] &= bool(result["ok"][k])
    return out


def select(rng: np.random.Generator, s: Scenario, grid: np.ndarray, fronts: np.ndarray, times: int,
           reach: float = 1.0, earliest: float = 0.0):
    """Pick output rows before the hit by front position and after it by multiples of the hit time."""
    i = int(np.argmax(fronts >= 0.99 * reach)) if reach < 1.0 else int(np.argmax(fronts >= 1.0))
    hit = max(earliest, hit_time(grid, fronts, i))
    pre = rng.random(times) < s.pre
    if i == 0:
        pre[:] = False
    zeta = rng.uniform(*s.zeta, times) * reach
    early = np.abs(fronts[None, :max(i, 1)] - zeta[:, None]).argmin(1)
    target = math.log(hit) + rng.uniform(*np.log(s.late), times)
    step = (math.log(grid[-1]) - math.log(grid[0])) / (GRID - 1)
    first = max(i, np.searchsorted(grid, hit * s.late[0]))
    last = np.searchsorted(grid, hit * s.late[1], side="right") - 1
    if first > last:
        raise ValueError("the time grid misses the late sampling window")
    after = np.clip(np.round((target - math.log(grid[0])) / step).astype(int), first, last)
    return np.sort(np.where(pre, early, after)), hit


def series_times(rng: np.random.Generator, s: Scenario, latest: np.ndarray, hit: float) -> np.ndarray:
    """Return reading times (series, stored) ending at the latest times, windows clipped at t = 0."""
    count, stored = len(latest), s.stored
    length = hit * np.exp(rng.uniform(*np.log(s.window), count))
    clipped = length > 0.95 * latest
    length = np.where(clipped, latest * rng.uniform(0.3, 0.95, count), length)
    first = latest - length
    share = np.linspace(0.0, 1.0, stored)
    if s.spacing == "log":
        t = first[:, None] * (latest / first)[:, None] ** share
    else:
        t = first[:, None] + length[:, None] * share
    shift = s.jitter * length[:, None] / (stored - 1) * rng.uniform(-1, 1, (count, stored))
    shift[:, -1] = 0.0
    t[:, -1] = latest
    return np.sort(t + shift, axis=1)


def series_front(grid: np.ndarray, fronts: np.ndarray, t: np.ndarray, hit: float, raw: np.ndarray) -> np.ndarray:
    left = np.searchsorted(grid, t, side="right") - 1
    right = np.searchsorted(grid, t)
    lower = np.where(left < 0, 0.0, fronts[left])
    upper = fronts[right.clip(max=len(fronts) - 1)]
    fitted = np.clip(raw, lower, upper)
    fitted = np.minimum.accumulate(fitted[::-1])[::-1]
    return np.where(t >= hit, 1.0, np.minimum(fitted, np.nextafter(np.float32(1), np.float32(0))))


def law_terms(rng: np.random.Generator, name: str, field: np.ndarray, h: float) -> tuple[dict | None, float]:
    """Draw a law's solver terms, scaled by the field's hitting time, and its size."""
    ref = 10 ** float(np.median(log_hitting_time(field, h)))
    if name == "boundary":
        size = math.exp(rng.uniform(math.log(0.15), 0.0))
        change = size if rng.random() < 0.5 else -min(size, 0.6)
        return {"rise": change, "delay": ref * 10 ** rng.uniform(-1.5, 0.5)}, change
    if name == "absorption":
        size = 10 ** rng.uniform(-0.7, 0.5)
        return {"absorption": size / ref}, size
    if name == "porous":
        power = rng.uniform(1.0, 4.0)
        return {"diffusivity": 10 ** rng.uniform(-0.5, 0.5) / ref, "power": power}, power
    if name == "transport":
        size = 10 ** rng.uniform(-0.7, 0.3) * rng.choice((-1.0, 1.0))
        return {"drift": size / ref}, size
    if name == "growth":
        size = 10 ** rng.uniform(-0.5, 0.7)
        return {"growth": size / ref}, size
    return None, 0.0


def rise(u: np.ndarray) -> np.ndarray:
    """Return the largest increase of profiles (..., nodes) along x."""
    low = np.minimum.accumulate(u, axis=-1)
    return (u[..., 1:] - low[..., :-1]).max(-1)


def add_bump(rng: np.random.Generator, u: np.ndarray, heights: tuple[float, float],
             tries: int = 50) -> tuple[np.ndarray, float] | None:
    """Add a Gaussian bump that raises every profile by at least BUMP along x."""
    x = np.linspace(0.0, 1.0, u.shape[-1])
    for _ in range(tries):
        height, centre, width = rng.uniform(*heights), rng.uniform(0.15, 0.85), rng.uniform(0.04, 0.08)
        bumped = u + height * np.exp(-0.5 * ((x - centre) / width) ** 2)
        if rise(bumped).min() >= BUMP:
            return bumped, height
    return None


def fall(u: np.ndarray, stored: int) -> float:
    """Return the smallest over series of the largest fall over time at one node."""
    series = u.reshape(-1, stored, u.shape[-1])[:, ::-1]
    return float(rise(np.swapaxes(series, 1, 2)).max(-1).min())


def add_violation(rng: np.random.Generator, u: np.ndarray, stored: int, tries: int = 50) -> tuple[np.ndarray, float] | None:
    """Break a p-Laplacian invariant by at least BROKEN with a step, ripple, mirror, random curve or pulse."""
    x = np.linspace(0.0, 1.0, u.shape[-1])
    kinds = VIOLATIONS if stored > 1 else VIOLATIONS[:-1]
    for _ in range(tries):
        kind = kinds[rng.integers(len(kinds))]
        if kind == "step":
            out = u + rng.uniform(0.5, 1.0) * (x >= rng.uniform(0.2, 0.9))
        elif kind == "ripple":
            out = u + rng.uniform(0.25, 0.6) * np.sin(2 * math.pi * rng.uniform(1.5, 6.0) * x + rng.uniform(0, 2 * math.pi))
        elif kind == "mirror":
            out = u[..., ::-1].copy()
        elif kind == "curve":
            centres, widths, heights = rng.uniform(0, 1, 4), rng.uniform(0.02, 0.3, 4), rng.uniform(-1, 1, 4)
            c = (heights / (1 + np.exp(-(x[:, None] - centres) / widths))).sum(-1)
            c = (c - c.min()) / max(float(c.max() - c.min()), 1e-9) * rng.uniform(0.6, 1.2)
            out = np.broadcast_to(c, u.shape).copy()
        else:
            k = np.arange(u.shape[0]) % stored / max(stored - 1, 1)
            wave = np.sin(2 * math.pi * rng.uniform(0.5, 3.0) * k + rng.uniform(0, 2 * math.pi))
            out = u * (1 + rng.uniform(0.4, 0.8) * wave)[:, None]
        out = np.clip(out, 0.0, None)
        size = fall(out, stored) if kind == "pulse" else float(rise(out).min())
        if size >= BROKEN:
            return out, size
    return None


def law_rows(rng: np.random.Generator, name: str, row: dict, s: Scenario) -> dict | None:
    """Apply an analytic law to a solved row and rescale it so that its maximum is the drawn h."""
    u, stored = row["u"], s.stored
    if name in ("bump", "violation"):
        made = add_bump(rng, u, s.bump) if name == "bump" else add_violation(rng, u, stored)
        if made is None:
            return None
        u, row["strength"] = made
    elif name == "reversed":
        series = u.reshape(-1, stored, u.shape[-1])
        u = series[:, ::-1].reshape(u.shape)
        row["strength"] = fall(u, stored)
        row["front"] = row["front"].reshape(-1, stored)[:, ::-1].reshape(-1)
    return row | {"u": u / max(1.0, float(u.max()))}


def make_bank(scenario: Scenario, count: int, times: int, seed: int | tuple, device: str = "cpu",
              threads: int | None = None, progress: Callable[[int], None] | None = None) -> Bank:
    """Draw exponent fields and boundary values, solve them, and keep series of snapshots of each."""
    rng = np.random.default_rng(seed)
    cells, stored = scenario.cells, scenario.stored
    paired = scenario == TESTS["fine"] and times == 1
    source = TESTS["standard"] if paired else scenario
    if times % stored:
        raise ValueError(f"{times} stored times do not split into series of {stored}")
    names = [name for name, _ in scenario.laws]
    weights = np.array([w for _, w in scenario.laws]) / sum(w for _, w in scenario.laws) if names else None
    bank = {"field": np.zeros((count, cells), np.float32), "jumps": np.zeros((count, QUERIES), bool),
            "theta": np.zeros((count, THETA), np.float32), "h": np.zeros(count), "hit": np.zeros(count),
            "t": np.zeros((count, times)), "front": np.zeros((count, times), np.float32),
            "u": np.zeros((count, times, cells + 1), np.float32 if scenario.exact else np.int16)}
    if names:
        bank |= {"law": np.zeros(count, np.int64), "strength": np.zeros(count)}
    store = (lambda u: u.astype(np.float32)) if scenario.exact else encode
    kept = 0
    for start in range(0, count, CHUNK):
        size = min(CHUNK, count - start)
        drawn = [draw_field(rng, source) for _ in range(size)]
        fields = np.stack([f for f, _, _ in drawn])
        h = draw(rng, scenario.h, size, log=True)
        terms, law = None, None
        if names:
            law = rng.choice(len(names), size, p=weights)
            terms, sizes = zip(*(law_terms(rng, names[i], fields[r], h[r]) for r, i in enumerate(law)))
        out = solve_fields(fields, h, threads, terms)
        rows = []
        for r in np.flatnonzero(out["ok"]):
            picked, hit = select(rng, scenario, out["grid"][r], out["fronts"][r], times // stored,
                                 out["reach"][r], out["earliest"][r])
            row = {"field": fields[r], "jumps": jump_cells(drawn[r][1]), "theta": drawn[r][2], "h": h[r], "hit": hit,
                   "t": out["grid"][r, picked], "front": np.minimum(out["fronts"][r, picked], 1.0),
                   "u": out["u"][r, picked]}
            if names:
                row |= {"law": LAWS.index(names[law[r]]), "strength": sizes[r]}
            if stored > 1:
                row["t"] = series_times(rng, scenario, row["t"], hit).ravel()
            rows.append((r, row))
        if paired and rows:
            indices = [r for r, _ in rows]
            refined = fields[indices].repeat(cells // CELLS, axis=1)
            requested = [row["t"].tolist() for _, row in rows]
            fine = plap.solve_batch(problems(refined, h[indices]), requested, cells=cells, threads=threads)
            for i, (r, row) in enumerate(rows):
                if not fine["ok"][i]:
                    raise RuntimeError(f"paired solve failed at draw {start + r}: {fine['errors'][i]}")
                row["field"] = refined[i]
                row["u"] = fine["u"][i] / h[r]
        if stored > 1 and rows:
            order = [np.argsort(row["t"], kind="stable") for _, row in rows]
            kept_rows = np.array([r for r, _ in rows])
            again = continued(out, kept_rows, problems(fields[kept_rows], h[kept_rows],
                                                       None if terms is None else [terms[r] for r in kept_rows]),
                              [row["t"][o] for (_, row), o in zip(rows, order)], cells, threads)
            for i, ((r, row), o) in enumerate(zip(rows, order)):
                back = np.argsort(o)
                front = again["fronts"][i]
                if terms is None or not terms[r]:
                    constrain_front(fields[r], h[r], row["t"][o], front)
                    front = series_front(out["grid"][r], out["fronts"][r], row["t"][o], row["hit"], front)
                row["front"] = np.minimum(front[back], 1.0)
                row["u"] = again["u"][i][back] / h[r]
            rows = [row for i, row in enumerate(rows) if again["ok"][i]]
        if names:
            rows = [(r, law_rows(rng, names[law[r]], row, scenario)) for r, row in rows]
            rows = [(r, row) for r, row in rows if row is not None]
        for _, row in rows:
            row["u"] = store(row["u"])
            for key, value in row.items():
                bank[key][kept] = value
            kept += 1
        if progress:
            progress(start + size)
    return Bank(**{key: torch.from_numpy(value[:kept]) for key, value in bank.items()}, stored=stored).to(device)


class Stream:
    """Background process that solves fresh exponent fields in chunks for a rolling training bank."""

    def __init__(self, scenario: Scenario, times: int, seed: tuple, threads: int, chunk: int = CHUNK):
        context = multiprocessing.get_context("spawn")
        self.queue = context.Queue(maxsize=2)
        self.process = context.Process(target=_stream, daemon=True,
                                       args=(self.queue, scenario, times, seed, threads, chunk, os.getpid()))
        self.process.start()

    def poll(self) -> Bank | None:
        """Return the next solved chunk, or None when none is ready."""
        try:
            rows = self.queue.get_nowait()
            return Bank(**{key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                           for key, value in rows.items()})
        except queue.Empty:
            return None

    def close(self) -> None:
        self.process.terminate()
        self.process.join(5)


def _stream(out, scenario: Scenario, times: int, seed: tuple, threads: int, chunk: int, parent: int) -> None:
    os.nice(10)
    torch.set_num_threads(1)
    for i in itertools.count():
        if os.getppid() != parent:
            return
        bank = make_bank(scenario, chunk, times, (*seed, i), threads=threads)
        rows = {key: value.numpy() for key, value in bank.tensors().items()} | {"stored": bank.stored}
        while True:
            try:
                out.put(rows, timeout=5)
                break
            except queue.Full:
                if os.getppid() != parent:
                    return


def uniform(shape, gen: torch.Generator, device) -> torch.Tensor:
    return torch.rand(shape, generator=gen, device=device, dtype=torch.float64)


def normal(shape, gen: torch.Generator, device) -> torch.Tensor:
    return torch.randn(shape, generator=gen, device=device, dtype=torch.float64)


def query_x(device) -> torch.Tensor:
    """Return the query points on a device without a host copy."""
    return (torch.arange(QUERIES, device=device, dtype=torch.float64) + 0.5) / QUERIES


def mixture(pairs: tuple, count: int, gen: torch.Generator, device) -> torch.Tensor:
    """Draw the index of a weighted mixture component for each row."""
    weights = np.array([w for _, w in pairs], dtype=float)
    u = uniform(count, gen, device)
    pick = torch.zeros(count, dtype=torch.long, device=device)
    for edge in np.cumsum(weights)[:-1] / weights.sum():
        pick += u >= float(edge)
    return pick


def _uniform(rows: int, n, index, gen, device):
    x = uniform((rows, index.shape[0]), gen, device)
    x[:, 0] = torch.where(uniform(rows, gen, device) < 1 / 3, 0.0, x[:, 0])
    return x


def _grid(rows: int, n, index, gen, device):
    return (index + uniform((rows, 1), gen, device)) / n


def _clustered(rows: int, n, index, gen, device):
    count = 2 + (3 * uniform((rows, 1), gen, device)).floor()
    centre = (index % count + uniform((rows, 1), gen, device)) / count
    half = 0.02 + 0.04 * uniform((rows, 1), gen, device)
    x = (centre + half * (2 * uniform((rows, index.shape[0]), gen, device) - 1)).abs()
    return 1 - (1 - x).abs()


def _window(rows: int, n, index, gen, device):
    x = (0.3 + 0.5 * uniform((rows, 1), gen, device)) * uniform((rows, index.shape[0]), gen, device)
    x[:, 0] = 0.0
    return torch.where(uniform((rows, 1), gen, device) < 0.5, x, 1 - x)


def _gap(rows: int, n, index, gen, device):
    width = 0.15 + 0.25 * uniform((rows, 1), gen, device)
    start = (1 - width) * uniform((rows, 1), gen, device)
    x = (1 - width) * uniform((rows, index.shape[0]), gen, device)
    return torch.where(x < start, x, x + width)


def _interior(rows: int, n, index, gen, device):
    length = 0.15 + 0.2 * uniform((rows, 1), gen, device)
    start = 0.15 + (0.7 - length) * uniform((rows, 1), gen, device)
    return start + length * uniform((rows, index.shape[0]), gen, device)


def _repeated(rows: int, n, index, gen, device):
    times = 2 + (3 * uniform((rows, 1), gen, device)).floor()
    base = uniform((rows, index.shape[0]), gen, device)
    return base.gather(1, (index[None] // times).long())


PLACE = {"uniform": _uniform, "grid": _grid, "clustered": _clustered, "window": _window, "gap": _gap,
         "interior": _interior, "repeated": _repeated}


def positions(scenario: Scenario, n: torch.Tensor, width: int, gen: torch.Generator, device,
              pick: torch.Tensor | None = None) -> torch.Tensor:
    """Return positions (B, width) from the scenario's layouts or pick; entries past n are padding."""
    rows = n.shape[0]
    if pick is None:
        pick = mixture(scenario.layouts, rows, gen, device)
    index = torch.arange(width, device=device, dtype=torch.float64)
    x = torch.zeros((rows, width), device=device, dtype=torch.float64)
    for i, (name, _) in enumerate(scenario.layouts):
        x = torch.where((pick == i)[:, None], PLACE[name](rows, n[:, None].double(), index, gen, device), x)
    return x


def _cells(profile: torch.Tensor, x: torch.Tensor, reading: torch.Tensor | None):
    """Return flat profiles, the cell holding each position and the offset of its reading's profile."""
    cells = profile.shape[-1] - 1
    cell = (x * cells).floor().clamp(max=cells - 1).long()
    if reading is None:
        return profile, cell, cells
    return profile.flatten(1), cell + reading * (cells + 1), cells


def interpolate(profile: torch.Tensor, x: torch.Tensor, reading: torch.Tensor | None = None) -> torch.Tensor:
    """Interpolate profiles (B, C + 1), or (B, T, C + 1) by reading, at positions (B, N)."""
    flat, index, cells = _cells(profile, x, reading)
    w = x * cells - (x * cells).floor().clamp(max=cells - 1)
    return flat.gather(1, index) * (1 - w) + flat.gather(1, index + 1) * w


def slope(profile: torch.Tensor, x: torch.Tensor, reading: torch.Tensor | None = None) -> torch.Tensor:
    """Return |u′| of profiles (B, C + 1), or (B, T, C + 1) by reading, at positions (B, N)."""
    flat, index, cells = _cells(profile, x, reading)
    return (flat.gather(1, index + 1) - flat.gather(1, index)).abs() * cells


@dataclass
class Clean:
    """Noise-free profiles, samples and query values in units of h, with draws shared between noise families."""

    profile: torch.Tensor
    x: torch.Tensor
    u: torch.Tensor
    query: torch.Tensor
    q: torch.Tensor
    gen: torch.Generator
    reading: torch.Tensor | None = None

    def __post_init__(self):
        self.pool, self.used = {}, {}

    @property
    def latest(self) -> torch.Tensor:
        return self.profile if self.reading is None else self.profile[:, 0]

    def draw(self, kind: str, shape: tuple) -> torch.Tensor:
        """Return the next draw of a shape for the current family; each row uses one family, so families share draws."""
        key = (kind, shape)
        index = self.used.get(key, 0)
        self.used[key] = index + 1
        drawn = self.pool.setdefault(key, [])
        if index == len(drawn):
            drawn.append((uniform if kind == "uniform" else normal)((self.x.shape[0], *shape), self.gen, self.x.device))
        return drawn[index]

    def uniform(self, *shape) -> torch.Tensor:
        return self.draw("uniform", shape)

    def normal(self, *shape) -> torch.Tensor:
        return self.draw("normal", shape)

    def take(self, rows: torch.Tensor) -> "Clean":
        """Return the clean values of some rows with a separate pool of draws."""
        reading = None if self.reading is None else self.reading[rows]
        return Clean(self.profile[rows], self.x[rows], self.u[rows], self.query[rows], self.q[rows], self.gen, reading)


@dataclass
class Part:
    """Samples with one family's additive noise, standard deviations at x and queries, final step."""

    value: torch.Tensor
    at_x: torch.Tensor
    at_q: torch.Tensor
    final: Callable[[torch.Tensor], torch.Tensor] | None = None


def _added(c: Clean, s, e, gain=None):
    """Add e times s and gain(x); return values and standard deviations at x and the queries."""
    at_x, at_q = (s * gain(c.x), s * gain(c.query)) if gain else (s.expand_as(c.u), s.expand_as(c.q))
    return Part(c.u + at_x * e, at_x, at_q)


def _gauss(c: Clean, s, scenario):
    return _added(c, s, c.normal(c.x.shape[1]))


def _ramp(c: Clean, s, scenario):
    k = (2 * c.uniform(1) - 1) * math.log(30)
    norm = torch.sqrt(torch.where(k.abs() < 1e-6, 1.0, torch.sinh(k) / k))
    return _added(c, s, c.normal(c.x.shape[1]), lambda x: torch.exp(k * (x - 0.5)) / norm)


def _signal(c: Clean, s, scenario):
    e = c.normal(c.x.shape[1])
    return Part(c.u + s * c.u.clamp_min(0).sqrt() * e, s * c.u.clamp_min(0).sqrt(), s * c.q.clamp_min(0).sqrt())


def _relative(c: Clean, s, scenario):
    e = c.normal(c.x.shape[1])
    return Part(c.u + s * c.u.abs() * e, s * c.u.abs(), s * c.q.abs())


def _flat(c: Clean, s, scenario):
    return _added(c, s, math.sqrt(3) * (2 * c.uniform(c.x.shape[1]) - 1))


def _quantized(c: Clean, s, scenario):
    step = (math.sqrt(12) * s).clamp_min(1e-12)
    shift = c.uniform(1)
    return Part(c.u, s.expand_as(c.u), s.expand_as(c.q), lambda v: step * (torch.round(v / step - shift) + shift))


def _student(c: Clean, s, scenario):
    dof = 3 + (8 * c.uniform(1)).floor()
    used = torch.arange(10, device=c.x.device) < dof[..., None]
    chi = (c.normal(c.x.shape[1], 10) ** 2 * used).sum(-1)
    return _added(c, s, c.normal(c.x.shape[1]) * torch.sqrt((dof - 2) / chi))


def _outliers(c: Clean, s, scenario):
    lo, hi = scenario.rate
    part = _gauss(c, s, scenario)
    hit = c.uniform(c.x.shape[1]) < lo + (hi - lo) * c.uniform(1)
    other = c.uniform(c.x.shape[1])
    return replace(part, final=lambda v: torch.where(hit, other, v))


def _correlated(c: Clean, s, scenario, features: int = 32):
    length = 0.02 * 10 ** c.uniform(1, 1)
    omega, phase = c.normal(1, features) / length, 2 * math.pi * c.uniform(1, features)
    e = math.sqrt(2 / features) * torch.cos(c.x[..., None] * omega + phase).sum(-1)
    return _added(c, s, e)


def _skewed(c: Clean, s, scenario):
    return _added(c, s, -torch.log1p(-c.uniform(c.x.shape[1])) - 1)


def _bimodal(c: Clean, s, scenario):
    return _added(c, s, torch.where(c.uniform(c.x.shape[1]) < 0.5, -1.0, 1.0))


def _burst(c: Clean, s, scenario):
    width, shift = 0.1 + 0.2 * c.uniform(1), c.uniform(1)
    inside = lambda x: 1 + 9 * ((x >= (1 - width) * shift) & (x < (1 - width) * shift + width)).double()
    at_x, at_q = s * inside(c.x), s * inside(c.query)
    return Part(c.u + at_x * c.normal(c.x.shape[1]), at_x, at_q)


def _periodic(c: Clean, s, scenario):
    freq, phase = 5 + 35 * c.uniform(1), 2 * math.pi * c.uniform(1)
    return _added(c, s, math.sqrt(2) * torch.sin(2 * math.pi * freq * c.x + phase))


def _steps(c: Clean, s, scenario):
    count = 1 + (3 * c.uniform(1)).floor()
    breaks = torch.where(torch.arange(3, device=c.x.device) < count[..., None], c.uniform(1, 3), 2.0)
    piece = (c.x[..., None] >= breaks).sum(-1)
    levels = c.normal(1, 4).expand(-1, c.x.shape[1], -1)
    return _added(c, s, levels.gather(2, piece[..., None])[..., 0])


def _cauchy(c: Clean, s, scenario):
    return _added(c, s, c.normal(c.x.shape[1]) / c.normal(c.x.shape[1]))


def _jitter(c: Clean, s, scenario):
    shifted = (c.x + s * c.normal(c.x.shape[1])).clamp(0.0, 1.0)
    return Part(interpolate(c.profile, shifted, c.reading), s * slope(c.profile, c.x, c.reading),
                s * slope(c.latest, c.query))


def _drift(c: Clean, s, scenario):
    order = c.x.argsort(1)
    xs = c.x.gather(1, order)
    steps = torch.diff(xs, dim=1, prepend=torch.zeros_like(xs[:, :1]))
    walk = (steps.clamp_min(0).sqrt() * c.normal(c.x.shape[1])).cumsum(1)
    return Part(c.u + s * torch.empty_like(walk).scatter_(1, order, walk), s * c.x.sqrt(), s * c.query.sqrt())


def _saturated(c: Clean, s, scenario):
    ceiling = 0.5 + 0.4 * c.uniform(1)
    return replace(_gauss(c, s, scenario), final=lambda v: torch.minimum(v, ceiling))


NOISE = {"gauss": _gauss, "ramp": _ramp, "signal": _signal, "relative": _relative, "uniform": _flat,
         "quantized": _quantized, "student": _student, "outliers": _outliers, "correlated": _correlated,
         "skewed": _skewed, "bimodal": _bimodal, "burst": _burst, "periodic": _periodic, "steps": _steps,
         "cauchy": _cauchy, "jitter": _jitter, "drift": _drift, "saturated": _saturated}
FINAL = ("outliers", "saturated", "quantized")


def label(name: str) -> int:
    """Return the noise class of a family; families outside the trained classes are unknown."""
    return CLASSES.index(name) if name in CLASSES else UNKNOWN


def _component(c: Clean, pick: torch.Tensor, s: torch.Tensor, pairs: tuple, scenario: Scenario) -> tuple:
    """Return samples with the picked family's additive noise, standard deviations and final steps."""
    v, at_x, at_q, finals = c.u.clone(), torch.zeros_like(c.u), torch.zeros_like(c.q), []
    for i, (name, _) in enumerate(pairs):
        c.used = {}
        chosen = (pick == i)[:, None]
        part = NOISE[name](c, s, scenario)
        v, at_x, at_q = (torch.where(chosen, part.value, v), torch.where(chosen, part.at_x, at_x),
                         torch.where(chosen, part.at_q, at_q))
        if part.final is not None:
            finals.append((name, chosen, part.final))
    return v, at_x, at_q, finals


def _labels(pick: torch.Tensor, pairs: tuple) -> torch.Tensor:
    """Return the noise class of each row's picked family."""
    kind = torch.zeros_like(pick)
    for i, (name, _) in enumerate(pairs):
        kind = torch.where(pick == i, label(name), kind)
    return kind


def _extra(c: Clean, s: torch.Tensor, scenario: Scenario, gen: torch.Generator,
           alone: torch.Tensor | None = None) -> tuple:
    """Draw extra noise components for some rows except alone ones; return sums, layers, classes, final steps."""
    rows, device = c.x.shape[0], c.x.device
    lo, hi = scenario.layers
    share, width = round(scenario.mixed * rows), hi - lo + 1
    order = uniform(rows, gen, device).argsort()
    rank = torch.arange(rows, device=device)
    layers = torch.where(rank < share, hi - rank * width // max(share, 1), 1)
    layers = torch.empty_like(layers).scatter_(0, order, layers)
    shift, var_x, var_q, finals = torch.zeros_like(c.u), torch.zeros_like(c.u), torch.zeros_like(c.q), []
    found = torch.zeros((rows, len(CLASSES)), dtype=torch.long, device=device)
    classes = torch.arange(len(CLASSES), device=device)
    pairs = scenario.extras or scenario.noises
    for slot in range(1, hi):
        size = min(share, -(-(hi - slot) * share // width))
        if not size:
            break
        index = order[:size]
        part = c.take(index)
        pick = mixture(pairs, size, gen, device)
        level = s[index] * 10 ** -uniform((size, 1), gen, device)
        v, at_x, at_q, more = _component(part, pick, level, pairs, scenario)
        keep = torch.ones_like(index, dtype=torch.bool)[:, None] if alone is None else ~alone[index][:, None]
        shift = shift.index_add(0, index, torch.where(keep, v - part.u, 0.0))
        var_x = var_x.index_add(0, index, torch.where(keep, at_x.square(), 0.0))
        var_q = var_q.index_add(0, index, torch.where(keep, at_q.square(), 0.0))
        found = found.index_add(0, index, ((classes == _labels(pick, pairs)[:, None]) & keep).long())
        finals += [(name, index, chosen & keep, final) for name, chosen, final in more]
    if alone is not None:
        layers = torch.where(alone, 1, layers)
    return shift, var_x, var_q, layers, found > 0, finals


def corrupt(profile: torch.Tensor, x: torch.Tensor, h: torch.Tensor, scenario: Scenario, gen: torch.Generator,
            level: torch.Tensor | None = None, reading: torch.Tensor | None = None,
            family: torch.Tensor | None = None) -> dict:
    """Observe profiles (B, C + 1), or (B, T, C + 1) by reading, with noise; family forces families."""
    rows, device = x.shape[0], x.device
    rel = profile / (h[:, None] if reading is None else h[:, None, None])
    query = query_x(device).expand(rows, -1)
    latest = rel if reading is None else rel[:, 0]
    c = Clean(rel, x, interpolate(rel, x, reading), query, interpolate(latest, query), gen, reading)
    pick = mixture(scenario.noises, rows, gen, device)
    lo, hi = np.log(scenario.sigma)
    s = torch.exp(lo + (hi - lo) * uniform(rows, gen, device))
    quiet = uniform(rows, gen, device) < scenario.clean
    if level is not None:
        s, quiet = level.to(device, torch.float64), level.to(device) <= 0
    alone = None
    if family is not None:
        alone = family >= 0
        for i, (name, _) in enumerate(scenario.noises):
            if name in FACT_FAMILIES:
                pick = torch.where(family == FACT_FAMILIES.index(name), i, pick)
        quiet = quiet & ~alone
    s = torch.where(quiet, 0.0, s)[:, None]
    v, at_x, at_q, finals = _component(c, pick, s, scenario.noises, scenario)
    finals = [(name, None, chosen, final) for name, chosen, final in finals]
    extra = {}
    classes = torch.arange(len(CLASSES), device=device)
    added = torch.zeros((rows, len(CLASSES)), dtype=torch.bool, device=device)
    if scenario.mixed > 0:
        shift, var_x, var_q, layers, added, more = _extra(c, s, scenario, gen, alone)
        v, at_x, at_q = v + shift, (at_x.square() + var_x).sqrt(), (at_q.square() + var_q).sqrt()
        finals += more
        extra["layers"] = torch.where(quiet, 0, layers)
    for name, index, chosen, final in sorted(finals, key=lambda f: FINAL.index(f[0])):
        if index is None:
            v = torch.where(chosen, final(v), v)
        else:
            some = v[index]
            v = v.index_copy(0, index, torch.where(chosen, final(some), some))
    family, kind = torch.zeros_like(pick), torch.zeros_like(pick)
    for i, (name, _) in enumerate(scenario.noises):
        family, kind = torch.where(pick == i, FAMILIES.index(name), family), torch.where(pick == i, label(name), kind)
    still = quiet[:, None]
    kind = torch.where(quiet, 0, kind)
    at_q = torch.where(still, 0.0, at_q)
    present = torch.where(still, classes == 0, (classes == kind[:, None]) | added)
    return {"u": torch.where(still, c.u, v) * h[:, None], "spread": torch.where(still, 0.0, at_x) * h[:, None],
            "sigma": at_q, "level": at_q.square().mean(1).sqrt() * h, "family": family, "kind": kind,
            "present": present} | extra


def fault_label(name: str) -> int:
    """Return the fault class of a family; families outside the trained classes are unknown."""
    return FAULT_CLASSES.index(name) if name in FAULT_CLASSES else FAULT_UNKNOWN


def _log_uniform(u: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return 10 ** (math.log10(lo) + (math.log10(hi) - math.log10(lo)) * u)


def _fault_draws(rows: int, width: int, gen: torch.Generator, device) -> dict:
    """Draw the sign, magnitude and auxiliary values of one fault per sensor slot."""
    sign = torch.where(uniform((rows, width), gen, device) < 0.5, -1.0, 1.0)
    mag, other = uniform((rows, width), gen, device), uniform((rows, width), gen, device)
    noise, coin = normal((rows, width), gen, device), uniform((rows, width), gen, device)
    return {"sign": sign, "mag": mag, "other": other, "noise": noise, "coin": coin}


def _fault(name: str, v: torch.Tensor, c: dict, d: dict, big: bool) -> tuple:
    """Return every token's value under one fault type and the fault size per sensor slot."""
    at, hh, u, clean, reading, rest = c["at"], c["hh"], c["u"], c["clean"], c["reading"], c["rest"]
    sign, mag, other, coin = d["sign"], d["mag"], d["other"], d["coin"]
    lo, hi = (BIG_SIZES if big else FAULT_SIZES).get("offset" if name in ("drift", "step") else name, (0.0, 0.0))
    if name in ("offset", "drift", "step"):
        b = sign * _log_uniform(mag, lo, hi)
        after = lambda: (c["order"] <= at((coin * c["later"]).floor()) + 1).double()
        return v + at(b) * hh * (1.0 if name == "offset" else rest if name == "drift" else after()), b
    if name == "stuck":
        moment = (mag * c["later"]).floor().long() + 2
        frozen = v.gather(1, (torch.searchsorted(c["cum"], moment) * c["sensors"] + c["slot"]).clamp(max=v.shape[1] - 1))
        return torch.where(c["order"] <= at(moment), at(torch.where(other < 0.3, 0.0, frozen)), v), None
    if name == "gain":
        g = sign * (lo + (hi - lo) * mag)
        return clean * 10 ** at(g) + (v - clean), g
    if name == "position":
        shift = sign * _log_uniform(mag, lo, hi)
        return interpolate(c["profiles"], (c["x"] + at(shift)).clamp(0.0, 1.0), reading) + (v - clean), shift
    if name == "noisy":
        sigma = torch.maximum(_log_uniform(mag, lo, hi), 3 * c["level"])
        return v + at(sigma) * hh * d["noise"], torch.log10(sigma)
    if name == "spikes":
        rate = lo + (hi - lo) * mag
        return torch.where((coin < at(rate)) | (reading == 0), other * hh, v), rate
    if name == "lag":
        steps = lo + ((hi - lo + 1) * mag).floor()
        depth = c["earlier"].shape[2]
        shifted = interpolate(c["earlier"].flatten(1, 2), c["x"], reading * depth + at(steps).long() - 1)
        return shifted + (v - clean), torch.log10(steps / c["step"])
    if name == "saturating":
        return torch.minimum(u, at((0.3 + 0.6 * mag) * c["top"])), None
    if name == "oscillating":
        cycles, phase = 1 + 3 * other, 2 * math.pi * coin
        wave = torch.sin(2 * math.pi * at(cycles) * rest + at(phase))
        return u + at(_log_uniform(mag, 0.01, 0.2)) * hh * wave, None
    if name == "intermittent":
        return torch.where(coin < at(0.3 + 0.4 * mag), 0.0, u), None
    if name == "nonlinear":
        gamma = 10 ** (sign * (0.08 + 0.12 * mag))
        return hh * (clean / hh).clamp_min(0.0) ** at(gamma) + (u - clean), None
    if name == "crossed":
        sensors = c["sensors"]
        partner = (c["slot"] + 1 + (other * (sensors - 1)).floor().long()) % sensors
        return u.gather(1, (reading * sensors + at(partner)).clamp(max=u.shape[1] - 1)), None
    g = 10 ** (sign * (0.05 + 0.25 * mag))
    return clean * (1 + (at(g) - 1) * rest) + (u - clean), None


def _choose(pairs: tuple, count: torch.Tensor, draw: torch.Tensor, keep: Callable) -> torch.Tensor:
    """Pick a weighted fault type per sensor slot among types its reading count allows."""
    allowed = [(count >= LEAST.get(name, 1)).double() * weight * keep(f) for f, (name, weight) in enumerate(pairs)]
    total = sum(allowed)
    pick, running = torch.full(draw.shape, -1, device=draw.device), 0.0
    for f, part in enumerate(allowed):
        running = running + part
        pick = torch.where((pick < 0) & (draw * total < running), f, pick)
    return pick


def inject(drawn: dict, u: torch.Tensor, clean: torch.Tensor, profiles: torch.Tensor, earlier: torch.Tensor,
           h: torch.Tensor, level: torch.Tensor, scenario: Scenario, gen: torch.Generator, faulty: float,
           tiers: dict | None = None, healthy: torch.Tensor | None = None) -> dict:
    """Corrupt chosen fixed sensors with faults; return values, class, family and size per sensor slot."""
    rows, width = u.shape
    device = u.device
    mask, reading = drawn["mask"], drawn["reading"]
    sensor, share = drawn["time"][..., 3].long(), drawn["time"][..., 2]
    count, sensors = drawn["readings"], drawn["sensors"]
    own = drawn.get("reads", count[:, None])
    slot = torch.arange(width, device=device)[None]
    real = slot < sensors[:, None]
    chosen = (uniform(rows, gen, device) < faulty) & ~drawn["scan"]
    lo, hi = scenario.crowd
    least = ((lo + (hi - lo) * uniform(rows, gen, device)) * sensors).round().clamp_min(1)
    rank = torch.where(real, uniform((rows, width), gen, device), 2.0).argsort(1).argsort(1)
    bad = chosen[:, None] & real & (rank < least[:, None])
    if tiers is not None:
        bad = torch.where(tiers["tiered"][:, None], tiers["broken"], bad)
    pick = _choose(scenario.faults, own, uniform((rows, width), gen, device), lambda f: 1.0)
    bad = bad & (pick >= 0)
    if healthy is not None:
        bad = bad & ~healthy[:, None]
    d = _fault_draws(rows, width, gen, device)
    at = lambda value: value.gather(1, sensor)
    cum = drawn["present"].long().cumsum(1)
    top = torch.zeros_like(clean).scatter_reduce(1, sensor, torch.where(mask, clean, 0.0), "amax")
    c = {"at": at, "hh": h[:, None], "u": u, "clean": clean, "reading": reading, "rest": 1 - share, "x": drawn["x"],
         "profiles": profiles, "earlier": earlier, "level": level[:, None], "top": top, "cum": cum,
         "order": cum.gather(1, reading), "later": (own - 1).double(), "sensors": sensors[:, None],
         "slot": slot, "step": drawn["step"][:, None]}
    out, size = u.clone(), torch.full((rows, width), math.nan, device=device, dtype=torch.float64)
    family = torch.zeros((rows, width), device=device, dtype=torch.long)
    label = torch.where(real, 0, -1)
    for f, (name, _) in enumerate(scenario.faults):
        on = bad & (pick == f)
        new, value = _fault(name, u, c, d, scenario.big)
        out = torch.where(at(on), new, out)
        if value is not None and name in SIZED:
            size = torch.where(on, value, size)
        family = torch.where(on, FAULT_FAMILIES.index(name), family)
        label = torch.where(on, fault_label(name), label)
    trained = {f for f, (name, _) in enumerate(scenario.faults) if fault_label(name) != FAULT_UNKNOWN}
    if trained:
        twice = bad & (uniform((rows, width), gen, device) < FAULT_SECOND)
        second = _choose(scenario.faults, own, uniform((rows, width), gen, device),
                         lambda f: (pick != f).double() if f in trained else 0.0)
        d, base = _fault_draws(rows, width, gen, device), out
        for f in sorted(trained):
            new, _ = _fault(scenario.faults[f][0], base, c, d, scenario.big)
            out = torch.where(at(twice & (second == f)), new, out)
    return {"u": out, "fault": label, "family": family, "size": size, "bad": at(bad) & mask}


def shared_errors(scenario: Scenario, multi: torch.Tensor, gen: torch.Generator,
                  calibrated: torch.Tensor | None = None) -> dict:
    """Draw shared offset, gain, drift, clock-rate error and detection limit per snapshot, with target sizes."""
    rows, device = multi.shape[0], multi.device
    hit = uniform(rows, gen, device) < scenario.common
    if calibrated is not None:
        hit = hit & ~calibrated
    coin, mag, sign = (uniform((rows, len(SHARED)), gen, device) for _ in range(3))
    ranges = {"offset": scenario.offset, "gain": scenario.gain, "drift": scenario.offset, "clock": scenario.clock,
              "censor": scenario.censor}
    on, value, units = [], [], []
    for k, name in enumerate(SHARED):
        lo, hi = ranges[name]
        size = lo + (hi - lo) * mag[:, k] if name == "clock" or lo <= 0 else _log_uniform(mag[:, k], lo, hi)
        on.append(hit & (coin[:, k] < scenario.each) & (multi if name in ("drift", "clock") else True) & (hi > 0))
        value.append(size if name == "censor" else torch.where(sign[:, k] < 0.5, -size, size))
        units.append(torch.log10(size) if name == "censor" else value[-1])
    on = torch.stack(on, 1)
    return {"on": on, "value": torch.stack(value, 1), "level": (3 * sign[:, -1]).floor() / 2,
            "size": torch.where(on, torch.stack(units, 1), math.nan)}


def apply_shared(u: torch.Tensor, errors: dict, h: torch.Tensor, rest: torch.Tensor | None = None) -> torch.Tensor:
    """Apply shared gain, offset and baseline drift, then the detection limit, to values (B, N)."""
    on, value, hh = errors["on"], errors["value"], h[:, None]
    part = lambda k: torch.where(on[:, k], value[:, k], 0.0)[:, None]
    out = u * torch.where(on[:, 1], 10 ** value[:, 1], 1.0)[:, None] + part(0) * hh
    if rest is not None:
        out = out + part(2) * hh * rest
    limit = part(4) * hh
    return torch.where(on[:, 4:] & (out < limit), errors["level"][:, None] * limit, out)


def clocked(time: torch.Tensor, errors: dict) -> torch.Tensor:
    """Scale the gaps that earlier readings report by the shared clock-rate error."""
    rate = torch.where(errors["on"][:, 3], torch.log10(1 + errors["value"][:, 3]), 0.0)[:, None]
    lag = time[..., 1] + torch.where(time[..., 0] > 0, rate, 0.0)
    return torch.cat([time[..., :1], lag[..., None], time[..., 2:]], -1)


def inputs(x: torch.Tensor, u: torch.Tensor, mask: torch.Tensor, time: torch.Tensor | None = None,
           label: torch.Tensor | None = None) -> dict:
    """Return network inputs: positions, scaled samples, mask, scale and per token the TIME columns."""
    u = torch.where(mask, u, 0.0)
    scale = u.abs().amax(1).clamp_min(1e-12)
    if time is None:
        token = torch.arange(x.shape[1], device=x.device, dtype=x.dtype).expand_as(x)
        time = torch.stack([torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x), token], -1)
    if label is not None:
        time = torch.cat([time[..., :4], torch.stack([label == 1, label == 2], -1).to(time.dtype)], -1)
    elif time.shape[-1] < len(TIME):
        time = torch.cat([time, torch.zeros_like(time[..., :len(TIME) - time.shape[-1]])], -1)
    time = torch.where(mask[..., None], time, 0.0)
    return {"x": x.float(), "v": (u / scale[:, None]).float(), "mask": mask, "scale": scale.float(), "time": time.float()}


def counts(scenario: Scenario, batch: int, gen: torch.Generator, device, stratified: bool = False) -> torch.Tensor:
    """Draw sample counts; stratified counts are uniform per row, ascending, and bounded by bound(row)."""
    lo, hi = scenario.n
    if not stratified:
        return torch.randint(lo, hi + 1, (batch,), generator=gen, device=device)
    row = torch.arange(batch, device=device)
    n = lo + ((row + uniform(batch, gen, device)) * (hi - lo + 1) / batch).long()
    return torch.minimum(n, bound(scenario, batch, row + 1))


def bound(scenario: Scenario, batch: int, end):
    """Return the largest stratified sample count among the first end rows of a batch."""
    lo, hi = scenario.n
    return lo - (-end * (hi - lo + 1) // batch) - 1


# Workaround: hipBLASLt reads past the end of GEMM operands with unaligned rows and faults at a page boundary.
ROW_BLOCK = 64


def take_rows(batch: dict, index: torch.Tensor) -> dict:
    """Return the rows of a batch at index."""
    return {key: take_rows(value, index) if isinstance(value, dict) else value[index] for key, value in batch.items()}


def split(batch: dict, scenario: Scenario, groups: int) -> list[dict]:
    """Split a stratified batch into groups of whole row blocks with about equal tokens, trimmed to their widest row."""
    size = batch["x"].shape[0]
    room = list(itertools.accumulate(bound(scenario, size, row + 1) + 1 for row in range(size)))
    step = ROW_BLOCK if size % ROW_BLOCK == 0 and size >= groups * ROW_BLOCK else 1
    edges = [0]
    for g in range(1, groups):
        edge = round((bisect.bisect_left(room, g * room[-1] / groups) + 1) / step) * step
        edges.append(min(max(edge, edges[-1] + step), size - (groups - g) * step))
    edges.append(size)
    parts = []
    for a, b in zip(edges[:-1], edges[1:]):
        width = bound(scenario, size, b)
        part = {key: batch[key][a:b, :width] for key in ("x", "v", "mask", "time")}
        part["capacity"] = room[b - 1] - (room[a - 1] if a else 0)
        part["scale"] = batch["scale"][a:b]
        part["targets"] = {key: value[a:b] for key, value in batch["targets"].items()}
        part |= {key: batch[key][a:b] for key in ("faults", "visible", "layers", "shared", "facts") if key in batch}
        parts.append(part)
    return parts


def series(bank: Bank, scenario: Scenario, j: torch.Tensor, k: torch.Tensor, n: torch.Tensor, width: int,
           gen: torch.Generator, single: float) -> dict:
    """Draw readings, sensors, dropouts and positions of series snapshots ending at stored time k."""
    rows, device = n.shape[0], n.device
    most = min(scenario.readings[1], bank.stored)
    lo = min(scenario.readings[0], most)
    count = lo + (uniform(rows, gen, device) * (most - lo + 1)).floor().long()
    count = torch.where(uniform(rows, gen, device) < single, 1, count)
    count = torch.minimum(count, (n // SENSORS).clamp(1, most))
    step = 1 + (uniform(rows, gen, device) * ((bank.stored - 1) // (count - 1).clamp_min(1))).floor().long()
    index = torch.arange(most, device=device)
    rate = scenario.dropout * uniform((rows, 1), gen, device)
    present = (index[None] < count[:, None]) & ((uniform((rows, most), gen, device) >= rate) | (index[None] == 0))
    stored = k[:, None] - torch.where(index[None] < count[:, None], index[None] * step[:, None], 0)
    sensors = n // count
    token = torch.arange(width, device=device)[None]
    reading = (token // sensors[:, None]).clamp(max=most - 1)
    mask = (token < count[:, None] * sensors[:, None]) & present.gather(1, reading)
    pick = mixture(scenario.layouts, rows, gen, device)
    fixed = positions(scenario, sensors, width, gen, device, pick)
    half = max(1, width // 2)
    scans = positions(scenario, sensors.repeat_interleave(most), half, gen, device, pick.repeat_interleave(most))
    scan = (uniform(rows, gen, device) >= scenario.fixed) & (count > 1)
    sensor = token % sensors[:, None]
    moved = scans.view(rows, most * half).gather(1, reading * half + sensor.clamp(max=half - 1))
    x = torch.where(scan[:, None], moved, fixed.gather(1, sensor)).clamp(0.0, 1.0)
    t = bank.t[j[:, None], stored]
    gap = t[:, :1] - t
    later = present & (index[None] > 0)
    span = torch.where(later, gap, 0.0).amax(1, keepdim=True)
    lag = torch.where(later, torch.log10(gap.clamp_min(1e-300)), 0.0)
    share = torch.where(later, gap / span.clamp_min(1e-300), 0.0)
    time = torch.stack([reading.double(), lag.gather(1, reading), share.gather(1, reading), sensor.double()], -1)
    return {"stored": stored, "reading": reading, "mask": mask, "x": x, "time": time, "sensors": sensors, "scan": scan,
            "step": step, "readings": present.sum(1), "window": span[:, 0], "present": present}


def slot_labels(time: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return each slot's tier label from the TIME columns: 0 unknown, 1 cheap, 2 expensive."""
    label = torch.where(mask, (time[..., 4] + 2 * time[..., 5]).round().long(), 0)
    return torch.zeros_like(label).scatter_reduce(1, time[..., 3].long(), label, "amax")


def draw_tiers(scenario: Scenario, drawn: dict, gen: torch.Generator, share: float, given: dict | None = None,
               say: dict | None = None) -> dict:
    """Draw tiers, labels, tier faults and late joiners of fixed sensors, with the narrowed mask."""
    mask, count, sensors = drawn["mask"], drawn["readings"], drawn["sensors"]
    rows, width = mask.shape
    device = mask.device
    say = say or {}
    real = torch.arange(width, device=device)[None] < sensors[:, None]
    fixed = ~drawn["scan"]
    tiered = (uniform(rows, gen, device) < share) & fixed
    if "equal" in say:
        tiered = tiered & ~say["equal"]
    joined = (tiered | (uniform(rows, gen, device) < scenario.joined)) & fixed & (count > 1)
    rank = lambda: torch.where(real, uniform((rows, width), gen, device), 2.0).argsort(1).argsort(1)
    span = lambda pair: pair[0] + (pair[1] - pair[0]) * uniform(rows, gen, device)
    late = joined[:, None] & (rank() < (span(scenario.joining) * sensors).floor()[:, None])
    first = 1 + (uniform((rows, width), gen, device) * (count - 1)[:, None]).floor().long()
    reads = torch.where(late, first, count[:, None])
    lo, hi = scenario.expensive
    portion = lo + (hi - lo) * ((uniform(rows, gen, device) - TIER_ENDS) / (1 - 2 * TIER_ENDS)).clamp(0.0, 1.0)
    expensive = tiered[:, None] & (rank() < (portion * sensors).round()[:, None])
    low, high = (math.log10(v) for v in scenario.precision)
    a, b = span((low, high)), span((low, high))
    low, high = torch.minimum(a, b)[:, None], torch.maximum(a, b)[:, None]
    multiplier = 10 ** (low + (high - low) * uniform((rows, width), gen, device))
    cheap, dear = span(scenario.cheap_faults)[:, None], span(scenario.expensive_faults)[:, None]
    coin = uniform((rows, width), gen, device)
    regime, some = mixture(scenario.labels, rows, gen, device), span(LABEL_MIX)
    labeled = torch.zeros_like(some)
    for i, (name, _) in enumerate(scenario.labels):
        labeled = torch.where(regime == i, {"none": 0.0, "all": 1.0, "some": some}[name], labeled)
    known = uniform((rows, width), gen, device) < labeled[:, None]
    wrong = uniform((rows, width), gen, device) < span(scenario.wrong)[:, None]
    on = tiered[:, None] & real
    out = {"tier": torch.where(on, expensive.long(), -1), "multiplier": multiplier, "reads": reads,
           "label": torch.where(on & known, 1 + (expensive ^ wrong).long(), 0)}
    out |= {key: torch.where(real, value.to(out[key]), out[key]) for key, value in (given or {}).items() if key in out}
    tier = out["tier"]
    out["multiplier"] = torch.where(tier == 1, out["multiplier"], 1.0)
    out["reads"] = torch.minimum(out["reads"].clamp_min(1), count[:, None])
    order = drawn["present"].long().cumsum(1).gather(1, drawn["reading"])
    narrowed = mask & (order <= out["reads"].gather(1, drawn["time"][..., 3].long()))
    broken = (tier >= 0) & real & (coin < torch.where(tier == 1, dear, cheap))
    return out | {"tiered": (tier >= 0).any(1), "broken": broken, "mask": narrowed}


def fetched(bank: Bank, rows: torch.Tensor, device) -> Bank:
    """Return host rows of a bank whose solutions stay in host memory, copied to the device without a sync."""
    u = torch.empty((rows.shape[0], *bank.u.shape[1:]), dtype=bank.u.dtype, pin_memory=True)
    torch.index_select(bank.u, 0, rows, out=u)
    index = rows.pin_memory().to(device, non_blocking=True)
    return Bank(**{key: u.to(device, non_blocking=True) if key == "u" else value[index]
                   for key, value in bank.tensors().items()}, stored=bank.stored)


def picked(bank: Bank, count: int, gen: torch.Generator, host: torch.Generator | None, device) -> tuple[Bank, torch.Tensor]:
    """Draw count rows; a bank with its solutions in host memory draws them on the host and returns them fetched."""
    if bank.u.device == device:
        return bank, torch.randint(bank.h.shape[0], (count,), generator=gen, device=device)
    rows = torch.randint(bank.h.shape[0], (count,), generator=host)
    return fetched(bank, rows, device), torch.arange(count, device=device)


def joined(bank: Bank, others: Bank, j: torch.Tensor, jo: torch.Tensor, other: torch.Tensor) -> Bank:
    """Return one field per snapshot, taken from others where other is set."""
    def pick(mine: torch.Tensor, theirs: torch.Tensor) -> torch.Tensor:
        chosen = other.to(mine.device).view(-1, *[1] * (mine.dim() - 1))
        return torch.where(chosen, theirs[jo.to(theirs.device)].to(mine.device), mine[j.to(mine.device)])
    rows = {key: pick(value, getattr(others, key)) for key, value in bank.tensors().items()
            if key not in ("law", "strength")}
    own = bank.law[j] if bank.law is not None else torch.zeros_like(j)
    return Bank(**rows, stored=bank.stored, law=torch.where(other, others.law[jo], own))


def evidence(clean: torch.Tensor, x: torch.Tensor, mask: torch.Tensor, level: torch.Tensor,
             reading: torch.Tensor | None = None, sensor: torch.Tensor | None = None,
             fixed: torch.Tensor | None = None) -> torch.Tensor:
    """Return the largest rise along x or fall over time of clean values, in noise units."""
    latest = mask if reading is None else mask & (reading == 0)
    order = torch.where(latest, x, math.inf).argsort(1)
    u = torch.where(latest, clean, math.inf).gather(1, order)
    low = torch.cat([torch.full_like(u[:, :1], math.inf), torch.cummin(u, 1).values[:, :-1]], 1)
    size = torch.where(latest.gather(1, order), u - low, -math.inf).amax(1)
    if reading is not None:
        now = torch.full_like(clean, -math.inf).scatter_reduce(1, sensor, torch.where(latest, clean, -math.inf), "amax")
        ref = now.gather(1, sensor)
        before = mask & (reading > 0) & fixed[:, None] & torch.isfinite(ref)
        size = torch.maximum(size, torch.where(before, clean - ref, -math.inf).amax(1))
    return size.clamp_min(0.0) / level.clamp_min(1e-12)


def draw_facts(rows: int, share: float, gen: torch.Generator, device, modes: tuple | None = None) -> dict:
    """Choose the stated fact groups, coarse jump counts and the forced reference world per snapshot."""
    modes = modes or FACT_MODES
    on = uniform(rows, gen, device) < share
    mode = mixture(modes, rows, gen, device)
    names = [name for name, _ in modes]
    kind = lambda name: (mode == names.index(name) if name in names else torch.zeros_like(on))[:, None]
    one = (uniform(rows, gen, device) * len(FACTS)).long()
    some = uniform((rows, len(FACTS)), gen, device) < 0.5
    level = uniform(rows, gen, device) < 0.5
    coarse = uniform(rows, gen, device) < 0.5
    group = torch.arange(len(FACTS), device=device)
    reference = torch.stack([group == FACTS.index(name) for name in REFERENCE]).any(0)
    stated = (kind("one") & (group == one[:, None])) | (kind("some") & some) | kind("all")
    stated = (stated | (kind("reference") & (reference | ((group == FACTS.index("level")) & level[:, None])))) & on[:, None]
    forced = stated & reference & kind("reference")
    family = torch.where(forced[:, FACTS.index("family")], FACT_FAMILIES.index("gauss"), -1)
    return {"stated": stated, "forced": forced, "family": family, "coarse": coarse}


def truths(batch: dict) -> dict:
    """Return the true value of every fact group per snapshot; -1 for no true choice."""
    t = batch["targets"]
    kind = t["kind"].long()
    quiet = kind == 0
    single = batch["layers"] <= 1 if "layers" in batch else torch.ones_like(quiet)
    tier = t["tier"].long()
    correct = torch.ones_like(quiet)
    if batch.get("labels") is not None:
        width = min(batch["labels"].shape[1], tier.shape[1])
        given = batch["labels"][:, :width].long()
        correct = ((given == 0) | (given - 1 == tier[:, :width])).all(1)
    count = t["theta"][:, 0]
    known = torch.isfinite(count)
    used = torch.arange(MAX_JUMPS + 1, device=count.device) <= count[:, None]
    flat = known & ((t["theta"][:, 1 + MAX_JUMPS::len(PIECE)] == 0) | ~used).all(1)
    family = torch.where(single & (kind < UNKNOWN), kind - 1, OTHER)
    return {"noise": (~quiet).long(), "family": torch.where(quiet, -1, family),
            "level": t["noise"] + t["h"], "healthy": (t["fault"] <= 0).all(1), "calibrated": (t["shared"] <= 0).all(1),
            "equal": (tier < 0).all(1), "labels": correct, "law": t["law"] == 0, "flat": flat,
            "jumps": torch.where(known, count, -1.0).long(), "h": t["h"], "t": t["t"]}


def stateable(truth: dict) -> torch.Tensor:
    """Mark per snapshot the fact groups that have a true statement."""
    always = torch.ones_like(truth["law"])
    own = {name: truth[name] >= 0 for name in ("family", "jumps")}
    return torch.stack([own.get(name, always) for name in FACTS], 1)


def reference_stated(truth: dict) -> torch.Tensor:
    """State the reference world's facts and the noise level on snapshots of that world."""
    fits = torch.stack([truth[name] for name in REFERENCE if name in CLAIMS]).all(0)
    fits = fits & (truth["family"] == FACT_FAMILIES.index("gauss"))
    picked = torch.stack([torch.full_like(fits, name in REFERENCE or name == "level") for name in FACTS], 1)
    return picked & fits[:, None]


def fact_inputs(claims: dict, stated: torch.Tensor) -> torch.Tensor:
    """Return fact columns: yes flags, one-hot choices, flags with values in [0, 1], then later columns."""
    head, tail = [], []
    for g, name in enumerate(FACTS):
        on = stated[:, g:g + 1]
        if name in FACT_VALUES:
            lo, hi = FACT_VALUES[name]
            value = (claims[name].double().nan_to_num(lo).clamp(lo, hi)[:, None] - lo) / (hi - lo)
            head.append(on.double() * torch.cat([torch.ones_like(value), value], 1))
        elif name in FACT_CHOICES:
            hot = on & (claims[name][:, None] == torch.arange(FACT_CHOICES[name], device=stated.device))
            head.append(hot[:, :LEADING[name]].double())
            tail.append(hot[:, LEADING[name]:].double())
        else:
            claim = claims[name][:, None].bool()
            head.append((on & claim).double())
            tail.append((on & ~claim).double())
    return torch.cat(head + tail, 1).float()


def observe(bank: Bank, scenario: Scenario, batch: int, gen: torch.Generator, rows: torch.Tensor | None = None,
            stratified: bool = False, single: float | None = None, faulty: float | None = None,
            mixed: float | None = None, common: float | None = None, tiers: float | None = None,
            sensors: dict | None = None, others: Bank | None = None, physics: float = 0.0,
            facts: float | None = None, modes: tuple | None = None) -> dict:
    """Sample snapshots with noise, sensors, errors, laws and stated facts; return inputs and targets."""
    if mixed is not None or common is not None or tiers is not None:
        scenario = replace(scenario, mixed=scenario.mixed if mixed is None else mixed,
                           common=scenario.common if common is None else common,
                           tiers=scenario.tiers if tiers is None else tiers)
    device = bank.h.device
    last = bank.stored - 1
    host = None
    if bank.u.device != device or (others is not None and others.u.device != device):
        host = torch.Generator().manual_seed(gen.initial_seed() * 1_000_003 + gen.get_offset())
    if rows is None:
        bank, j = picked(bank, batch, gen, host, device)
        k = torch.randint(bank.t.shape[1] // bank.stored, (batch,), generator=gen, device=device) * bank.stored + last
    else:
        if bank.u.device != device:
            bank, rows = fetched(bank, rows.cpu(), device), torch.arange(rows.shape[0], device=device)
        j, k = rows, torch.zeros_like(rows) + last
    share = scenario.facts if facts is None else facts
    told = draw_facts(j.shape[0], share, gen, device, modes) if share > 0 else None
    say = {name: told["forced"][:, FACTS.index(name)] for name in REFERENCE if name in CLAIMS} if told else {}
    forced = told["family"] if told else None
    if others is not None and physics > 0:
        other = uniform(j.shape[0], gen, device) < physics
        others, jo = picked(others, j.shape[0], gen, host, device)
        if told:
            other = other & ~say["law"]
        bank, j = joined(bank, others, j, jo, other), torch.arange(j.shape[0], device=device)
    law = bank.law[j] if bank.law is not None else torch.zeros_like(j)
    h, t, hit = bank.h[j], bank.t[j, k], bank.hit[j]
    extra = {"strength": bank.strength[j]} if bank.strength is not None else {}
    n = counts(scenario, batch, gen, device, stratified)
    width = scenario.n[1]
    store = bank.u.device
    errors = {"on": torch.zeros((j.shape[0], len(SHARED)), dtype=torch.bool, device=device),
              "size": torch.full((j.shape[0], len(SHARED)), math.nan, dtype=torch.float64, device=device)}
    tiered, label = None, None
    tier = torch.full((j.shape[0], width), -1, device=device)
    multiplier = torch.full(tier.shape, math.nan, dtype=torch.float64, device=device)
    if scenario.readings[1] > 1:
        drawn = series(bank, scenario, j, k, n, width, gen, scenario.single if single is None else single)
        given = sensors or {}
        if "x" in given:
            place = given["x"].to(device, torch.float64).gather(1, drawn["time"][..., 3].long())
            drawn["x"] = torch.where(drawn["scan"][:, None], drawn["x"], place.clamp(0.0, 1.0))
        if scenario.tiers > 0 or {"tier", "reads", "label"} & set(given):
            tiered = draw_tiers(scenario, drawn, gen, scenario.tiers, given, say)
            drawn |= {"mask": tiered["mask"], "reads": tiered["reads"]}
        mask, x, reading = drawn["mask"], drawn["x"], drawn["reading"]
        if scenario.latest:
            mask = mask & (reading == 0)
        stored = drawn["stored"]
        profiles = decode(bank.u[j[:, None].to(store), stored.to(store)].to(device)).double() * h[:, None, None]
        profile = profiles[:, 0]
        noisy = corrupt(profiles, x, h, scenario, gen, reading=reading, family=forced)
        slot = torch.arange(width, device=device)[None]
        broken = {"fault": torch.where(slot < drawn["sensors"][:, None], 0, -1),
                  "family": torch.zeros_like(slot.expand(len(j), -1)), "size": torch.full(mask.shape, math.nan, device=device)}
        visible = torch.zeros_like(mask)
        rate = scenario.faulty if faulty is None else faulty
        faulted = (rate > 0 or tiered is not None) and bool(scenario.faults)
        reported = honest = noisy["u"]
        clean = interpolate(profiles, x, reading) if faulted or tiered is not None else None
        if tiered is not None:
            sensor = drawn["time"][..., 3].long()
            scaled = clean + tiered["multiplier"].gather(1, sensor) * (noisy["u"] - clean)
            reported = honest = torch.where(tiered["tiered"][:, None], scaled, noisy["u"])
            label = tiered["label"].gather(1, sensor)
            tier = tiered["tier"]
            multiplier = torch.where((tier >= 0) & (noisy["level"] > 0)[:, None], torch.log10(tiered["multiplier"]),
                                     math.nan)
            extra["labels"] = tiered["label"]
        if faulted:
            depth = (BIG_SIZES if scenario.big else FAULT_SIZES)["lag"][1]
            start = k[:, None, None] - last
            behind = (stored[..., None] - torch.arange(1, depth + 1, device=device)).clamp_min(start)
            earlier = decode(bank.u[j[:, None, None].to(store), behind.to(store)].to(device)).double() * h[:, None, None, None]
            broken = inject(drawn, honest, clean, profiles, earlier, h, noisy["level"] / h, scenario, gen, rate, tiered,
                            say.get("healthy"))
            reported = broken["u"]
        time = drawn["time"]
        readings = torch.ones_like(drawn["readings"]) if scenario.latest else drawn["readings"]
        if scenario.common > 0:
            errors = shared_errors(scenario, readings > 1, gen, say.get("calibrated"))
            reported = apply_shared(reported, errors, h, 1 - time[..., 2])
            honest = apply_shared(honest, errors, h, 1 - time[..., 2]) if faulted else reported
            time = clocked(time, errors)
            extra["shared"] = errors["on"]
        if faulted:
            changed = (reported - honest).abs() > 2 * resolution(bank.u) * h[:, None]
            if scenario.oracle:
                mask = mask & ~broken["bad"]
                broken["fault"] = torch.where(broken["fault"] > 0, -1, broken["fault"])
            hits = torch.zeros(mask.shape, dtype=torch.long, device=device).scatter_add(1, drawn["time"][..., 3].long(),
                                                                                       (changed & mask).long())
            visible = (hits > 0) & (broken["fault"] > 0)
        extra |= {"profiles": profiles.float(), "readings": readings, "window": drawn["window"] / hit,
                  "faults": broken["family"], "visible": visible}
        if scenario.laws:
            extra["evidence"] = evidence(interpolate(profiles, x, reading), x, mask, noisy["level"], reading,
                                         drawn["time"][..., 3].long(), ~drawn["scan"])
    else:
        mask = torch.arange(width, device=device)[None] < n[:, None]
        x = positions(scenario, n, width, gen, device).clamp(0.0, 1.0)
        profile = decode(bank.u[j.to(store), k.to(store)].to(device)).double() * h[:, None]
        noisy = corrupt(profile, x, h, scenario, gen, family=forced)
        time = None
        broken = {"fault": torch.where(mask, 0, -1), "size": torch.full(mask.shape, math.nan, device=device)}
        reported = noisy["u"]
        if scenario.common > 0:
            errors = shared_errors(scenario, torch.zeros_like(n, dtype=torch.bool), gen, say.get("calibrated"))
            reported = apply_shared(reported, errors, h)
            extra["shared"] = errors["on"]
        if scenario.laws:
            extra["evidence"] = evidence(interpolate(profile, x), x, mask, noisy["level"])
    if "layers" in noisy:
        extra["layers"] = noisy["layers"]
    result = inputs(x, reported, mask, time, label)
    arrived = t >= hit
    floor = 10 ** NOISE_FLOOR
    targets = {
        "h": torch.log10(h) - torch.log10(result["scale"].double()),
        "t": torch.log10(t),
        "front": bank.front[j, k].double(),
        "remaining": torch.where(arrived, torch.nan, torch.log10((hit - t).clamp_min(1e-300))),
        "noise": torch.log10((noisy["level"] / h).clamp_min(floor)),
        "arrived": arrived.double(),
        "field": bank.field[j][:, bank.query_cells()],
        "jumps": bank.jumps[j].double(),
        "theta": bank.theta[j].double(),
        "sigma": torch.log10(noisy["sigma"].clamp_min(floor)),
        "kind": noisy["kind"].double(),
        "fault": broken["fault"].double(),
        "fault_size": broken["size"].double(),
        "present": noisy["present"].double(),
        "shared": errors["on"].double(),
        "shared_size": errors["size"],
        "tier": tier.double(),
        "multiplier": multiplier,
        "law": law.double(),
    }
    out = result | {
        "targets": {name: value.float() for name, value in targets.items()},
        "profile": profile.float(), "cells": bank.field[j], "level": noisy["level"].float(), "family": noisy["family"],
        "stage": (t / hit).float(),
    } | extra
    if not told:
        stated = torch.zeros((j.shape[0], len(FACTS)), dtype=torch.bool, device=device)
        return out | {"facts": torch.zeros((j.shape[0], FACT_COLUMNS), device=device), "stated": stated}
    truth = truths(out)
    claims = truth | {"jumps": torch.where(told["coarse"] & (truth["jumps"] > 0), SOME, truth["jumps"])}
    return out | {"facts": fact_inputs(claims, told["stated"] & stateable(truth)), "stated": told["stated"]}
