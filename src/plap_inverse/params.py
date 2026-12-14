from dataclasses import dataclass

from kit import param


@dataclass
class Params:
    steps: int = param(600_000, live=True, min=1, help="target steps; raising it after the decay began keeps the "
                       "weights and warms the rate up again",
                       group="training")
    batch: int = param(512, min=1, help="snapshots per step", group="training")
    groups: int = param(2, min=1, help="row groups per step, each with about the same number of samples", group="training")
    lr: float = param(3e-4, live=True, min=0, max=0.1, help="peak learning rate", group="training")
    warmup: int = param(2000, min=1, help="warm-up steps at the start, after a growth and after a decay", group="training")
    warmdown: float = param(0.0, live=True, min=0, max=1, help="final fraction of the target with a decay to zero; 0 "
                            "keeps the rate constant and relies on the averaged weights", group="training")
    warmdown_shape: str = param("sqrt", live=True, choices=("sqrt", "linear"), help="decay shape: sqrt scales the rate "
                                "by 1 − √(share of the decay done), linear by 1 − share", group="training")
    ema_share: float = param(0.05, live=True, min=0, max=1, help="half-life of the averaged weights as a share of the "
                             "target; each checkpoint serves the raw or averaged weights, whichever has the lower "
                             "calibration loss; 0 keeps only the raw ones", group="training")
    log_every: int = param(50, live=True, min=1, help="steps per metrics row", group="training")
    eval_every: int = param(5000, live=True, min=1, help="steps between evaluations; each one saves the state before it "
                            "starts", group="training")
    save_every: int = param(2500, live=True, min=1, help="steps between saves of the restorable state",
                            group="training")
    seed: int = param(0, help="random seed", group="training")
    single: float = param(0.5, live=True, min=0, max=1, help="share of one-reading snapshots; the rest are series of 2–16 "
                          "readings", group="data")
    faulty: float = param(0.4, live=True, min=0, max=1, help="share of training snapshots with faulty sensors (1 sensor or "
                          "up to 30 %); only with the faults or errors outputs", group="data")
    mixed: float = param(0.5, live=True, min=0, max=1, help="share of training snapshots with two or three noise families "
                         "at once", group="data")
    common: float = param(0.5, live=True, min=0, max=1, help="share of training snapshots with errors shared by all "
                          "sensors: offset, gain, detection limit and, in series, baseline drift and clock rate",
                          group="data")
    tiers: float = param(0.5, live=True, min=0, max=1, help="share of training snapshots with fixed sensors of two "
                         "tiers (cheap: the snapshot's noise and 5–40 % faulty; expensive: 0.01–0.3 times that "
                         "noise), tier labels that may be missing or wrong, and late-joining sensors; only with the "
                         "tiers outputs", group="data")
    physics: float = param(0.1, live=True, min=0, max=1, help="share of training snapshots from other laws (changing "
                           "boundary value, absorption, porous-medium law), which train only the law, noise and sensor "
                           "outputs; only with the physics outputs", group="data")
    facts: float = param(0.3, live=True, min=0, max=1, help="share of training snapshots with stated facts, which are "
                         "always true: noise present or absent, one noise family, noise level, no faulty sensors, no "
                         "shared errors, one sensor quality, correct tier labels, the p-Laplacian law, p constant "
                         "between jumps, the number of jumps, h and t; one, several, all or the reference set of them",
                         group="data")
    width: int = param(384, min=8, help="token width; a stopped run widens by a whole factor or by added heads of the "
                       "same size", group="network")
    depth: int = param(8, min=1, help="encoder layers; a stopped run deepens by appended layers", group="network")
    heads: int = param(6, min=1, help="attention heads; must divide the width; a stopped run adds heads only with the "
                       "width", group="network")
    decoder: int = param(2, min=1, help="layers of the p(x) and joint decoders; a stopped run deepens by appended layers",
                         group="network")
    head: str = param("noise", choices=("legacy", "marginal", "joint", "noise", "faults", "errors", "tiers", "physics"),
                      help="outputs: legacy (runs before the fine h bins), marginal (with the noise head), joint "
                      "(marginal plus the joint head over the prior's parameters), noise (joint plus σ(x) and the "
                      "noise type), faults (noise plus fault type and size per sensor), errors (faults plus the "
                      "presence of each noise class and of each shared error with its size), tiers (errors plus, "
                      "per sensor, the probability of the expensive tier and its noise multiplier) or physics (tiers "
                      "plus the probability of each trained law)", group="network")
    compile: bool = param(True, help="compile the network with torch.compile", group="network")
    bank: int = param(131072, min=1, help="exponent fields in the training bank", group="data")
    others: int = param(32768, min=1, help="fields of other laws in their training bank", group="data")
    times: int = param(32, min=16, help="stored times per field, in series of 16 readings", group="data")
    test: int = param(2048, min=1, help="snapshots per test set", group="data")
    fit_count: int = param(256, min=1, help="snapshots per test set for the table fit", group="data")
    memory: float = param(7.0, min=0.25, help="GPU memory cap in GiB", group="hardware")
    host_bank: bool = param(False, help="keep the solutions of the training banks in host memory: about 2 GiB less GPU "
                            "memory for about 2 GB more RAM", group="hardware")
    threads: int = param(16, min=1, help="solver threads", group="hardware")
    stream: int = param(8, live=True, min=0, help="solver threads that keep replacing the oldest bank fields; 0 keeps "
                        "the bank", group="hardware")


PRESETS = {
    "standard": {},
    "short": dict(steps=60_000, warmup=1000, eval_every=1000, width=256, depth=6, heads=8, stream=0),
    "smoke": dict(steps=300, batch=32, warmup=50, log_every=10, eval_every=100, width=32, depth=1, heads=2,
                  compile=False, bank=256, others=64, times=16, test=32, fit_count=8, threads=2, stream=0),
}


def saved(raw: dict) -> dict:
    """Return config.json values, mapping the no_compile flag of runs started before kit and legacy outputs."""
    raw = dict(raw)
    if "no_compile" in raw:
        raw.setdefault("compile", not raw.pop("no_compile"))
    if raw:
        raw.setdefault("head", "legacy")
    return raw
