import math
import time
from collections.abc import Callable

import numpy as np
import torch
from torch.nn import functional as F

from .data import (BLATANT, CELLS, CLAIMS, CLASSES, FACT_CHOICES, MAX_JUMPS, FACT_TITLES, FACTS, FAMILIES, FAULT_CLASSES,
                   FAULT_FAMILIES, FAULT_TITLES, FAULT_UNKNOWN, H_TRAIN, LAW_CLASS, LAWS, NOISE_FLOOR, P_TRAIN, QUERIES,
                   QUERY_CELLS, QUERY_X, REFERENCE, SHARED, SHARED_TITLES, SIZED, THETA, TITLES, UNKNOWN, Bank,
                   build_field, decode, fact_inputs, reference_stated, slot_labels, stateable, take_rows, truths)
from .model import (EXTRA, FAULT_AXES, FIELD, MULTIPLIER, SHARED_AXES, SPREAD, Attention, cdf, quantiles, slot_used,
                    slot_values)

LEVELS = (0.05, 0.5, 0.95)
COVERAGE = (0.5, 0.9, 0.95)
CURVE = 0.9
PIT_BINS = 10
FLAG = 0.05
RANGE_FLAG = 0.005
EDGE = 0.25
RANGE_LIMITS = {"h": 0.95, "p": 0.8}
METRICS = 2
NAMES = ("h", "t", "front", "remaining", "noise")
SHARED_ROWS = {"offset": "offset", "gain": "gain", "drift": "baseline drift", "clock": "clock rate",
               "censor": "detection limit"}
PICKS = {
    "standard": ["early", "midway", "after", "steady", "ramp", "correlated"],
    "many": ["midway"],
    "wiggly": ["midway"],
    "p_out": ["midway"],
    "interior": ["midway"],
    "dense": ["midway"],
    "cauchy": ["midway"],
    "drift": ["midway"],
    "saturated": ["midway"],
    "clean": ["midway"],
    "series": ["early", "midway", "after"],
    "latest": ["midway"],
    "long": ["midway"],
    "logspaced": ["midway"],
    "brief": ["midway"],
    "span": ["steady"],
    "faults": ["midway", "after"],
    "removed": ["midway"],
    "unseen": ["midway"],
    "mixed": ["midway"],
    "stack": ["midway"],
    "novel_mix": ["midway"],
    "shared": ["midway"],
    "calibration_out": ["midway"],
    "censored_out": ["midway"],
    "clock_out": ["midway"],
    "crowded": ["midway"],
    "big_faults": ["midway"],
    "tiers": ["midway"],
    "precise": ["easy", "medium", "hard"],
    "failing": ["easy", "medium", "hard"],
    "laws": ["violation", "porous", "absorption", "boundary"],
    "bump": ["easy", "medium", "hard"],
    "reversed": ["easy", "medium", "hard"],
    "transport": ["easy", "medium", "hard"],
    "growth": ["easy", "medium", "hard"],
}
LEVELS_OF = {"easy": 0.1, "medium": 0.5, "hard": 0.9}


class Sorted:
    """Values in ascending order along the first axis, for weighted quantiles under weights that change per call."""

    def __init__(self, values: torch.Tensor, device=None):
        order = values.argsort(0)
        self.order, self.values = order.to(device), values.gather(0, order).to(device)

    def quantiles(self, weights: torch.Tensor, levels=LEVELS) -> torch.Tensor:
        """Return weighted quantiles stacked on the last axis; weights index the first axis."""
        cdf = weights[self.order].cumsum(0)
        index = torch.stack([(cdf < q * cdf[-1:]).sum(0) for q in levels]).clamp(max=len(self.values) - 1)
        return self.values.gather(0, index).movedim(0, -1)


def finite(value):
    """Replace non-finite floats with None for JSON."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def times(batch: dict, rows=slice(None)) -> torch.Tensor | None:
    """Return the reading times of rows, or None for batches without them."""
    return batch["time"][rows] if "time" in batch else None


def told(batch: dict, rows=slice(None)) -> torch.Tensor | None:
    """Return the fact columns of rows, or None for batches without them."""
    return batch["facts"][rows] if "facts" in batch else None


def predict(net, batch: dict, chunk: int = 128) -> tuple[dict, dict]:
    """Return the raw network outputs and their quantiles; h is relative to the largest sample."""
    parts = []
    with torch.no_grad(), torch.autocast(batch["x"].device.type, dtype=torch.bfloat16, enabled=batch["x"].is_cuda):
        for i in range(0, batch["x"].shape[0], chunk):
            s = slice(i, i + chunk)
            part = net(batch["x"][s], batch["v"][s], batch["mask"][s], batch["scale"][s], time=times(batch, s),
                       facts=told(batch, s))
            if "fault_size" in part:
                label = batch["targets"]["fault"][s] if "targets" in batch else None
                part["fault_band"] = size_bands(part.pop("fault_size"), part["fault"], label)
            if "multiplier" in part:
                part["multiplier_band"] = quantiles(part.pop("multiplier"), MULTIPLIER, LEVELS)
            parts.append(part)
    out = {key: torch.cat([part[key] for part in parts]).float() for key in parts[0]}
    pred = {name: quantiles(out[name], axis, LEVELS) for name, axis in net.axes.items()}
    pred["field"] = quantiles(out["field"], FIELD, LEVELS)
    if "sigma" in out:
        pred["sigma"] = quantiles(out["sigma"], SPREAD, LEVELS)
        pred["kind"] = F.softmax(out["kind"], -1)
    pred["jumps"] = torch.sigmoid(out["jumps"])
    pred["arrived"] = torch.sigmoid(out["arrived"])
    if "fault" in out:
        pred["fault"] = F.softmax(out["fault"], -1)
        pred["fault_band"] = out.pop("fault_band")
    if "present" in out:
        pred["present"], pred["shared"] = torch.sigmoid(out["present"]), torch.sigmoid(out["shared"])
        pred["shared_band"] = shared_bands(out["shared_size"])
    if "tier" in out:
        pred["tier"], pred["multiplier"] = torch.sigmoid(out["tier"]), out.pop("multiplier_band")
    if "law" in out:
        pred["law"] = F.softmax(out["law"], -1)
    pred["axes"] = net.axes
    return out, pred


def sensor_quality(pred: dict, batch: dict) -> dict:
    """Return per sensor slot P(expensive), multiplier quantiles, P(unreliable), label and P(label wrong)."""
    expensive = pred["tier"]
    label = slot_labels(batch["time"], batch["mask"])[:, :expensive.shape[1]]
    wrong = torch.where(label == 2, 1 - expensive, torch.where(label == 1, expensive, math.nan))
    return {"expensive": expensive, "multiplier": 10 ** pred["multiplier"], "unreliable": 1 - pred["fault"][..., 0],
            "label": label, "wrong": wrong}


def size_bands(logits: torch.Tensor, classes: torch.Tensor, label: torch.Tensor | None) -> torch.Tensor:
    """Return 5, 50 and 95 % size quantiles per sensor for its true or most probable type."""
    kind = classes.argmax(-1) if label is None else label[:, :classes.shape[1]].long()
    band = torch.full((*kind.shape, 3), math.nan, device=logits.device)
    for k, name in enumerate(SIZED):
        own = kind == FAULT_CLASSES.index(name)
        band = torch.where(own[..., None], quantiles(logits[:, :, k], FAULT_AXES[name]), band)
    return band


def shared_bands(logits: torch.Tensor) -> torch.Tensor:
    """Return 5, 50 and 95 % size quantiles per shared error, shape (B, 5, 3)."""
    return torch.stack([quantiles(logits[:, k], SHARED_AXES[name]) for k, name in enumerate(SHARED)], 1)


def median(error: torch.Tensor, keep: torch.Tensor | None = None):
    error = error.abs().nan_to_num(nan=math.inf)
    if keep is not None:
        error = error[keep]
    return float(error.median()) if error.numel() else None


def seen(targets: dict) -> torch.Tensor:
    """Mark the query points behind the true front."""
    x = torch.tensor(QUERY_X, device=targets["front"].device, dtype=torch.float32)
    return x[None] < targets["front"][:, None]


def jump_score(pred: torch.Tensor, true: torch.Tensor, keep: torch.Tensor):
    """Return the F1 score of jump cells, counting a match within one neighbouring cell."""
    pred, true = pred & keep, true & keep
    if not (pred.any() or true.any()):
        return None
    near = lambda m: F.max_pool1d(m.float()[:, None], 3, 1, 1)[:, 0] > 0
    precision = float((pred & near(true)).sum()) / max(1, int(pred.sum()))
    recall = float((true & near(pred)).sum()) / max(1, int(true.sum()))
    return 2 * precision * recall / max(precision + recall, 1e-9)


def errors(point: dict, targets: dict) -> dict:
    """Median absolute errors; h, t and remaining in decades, front and remaining before arrival, p(x) by side of the front."""
    pre = targets["arrived"] < 0.5
    out = {name: median(point[name] - targets[name], pre if name in ("front", "remaining") else None) for name in NAMES if name in point}
    out["arrived"] = float(((point["arrived"] > 0.5) == (targets["arrived"] > 0.5)).float().mean())
    behind = seen(targets)
    diff = point["field"] - targets["field"]
    out["field"] = median(diff, behind)
    out["field_pre"] = median(diff, behind & pre[:, None])
    out["field_ahead"] = median(diff, ~behind)
    out["jumps"] = jump_score(point["jumps"] > 0.5, targets["jumps"] > 0.5, behind)
    if "sigma" in point:
        out["sigma"] = median(point["sigma"] - targets["sigma"])
    return out


def interval(q: torch.Tensor, axis) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the outer quantiles with those in an edge bin extended to the edge."""
    first = float(axis.unwarp(torch.tensor(axis.span[0] + axis.width)))
    last = float(axis.unwarp(torch.tensor(axis.span[1] - axis.width)))
    return torch.where(q[..., 0] < first, axis.lo, q[..., 0]), torch.where(q[..., -1] > last, axis.hi, q[..., -1])


def heads(net) -> list:
    return [*net.axes.items(), ("field", FIELD), *([("sigma", SPREAD)] if net.sigma is not None else [])]


def kept(name: str, targets: dict) -> torch.Tensor:
    """Mark the targets that count for a head: p(x) behind the front, the front before it arrives, finite values."""
    if name == "field":
        return seen(targets)
    if name == "sigma":
        return torch.isfinite(targets[name])
    y = targets[name]
    return torch.isfinite(y) & (y < 1.0) if name == "front" else torch.isfinite(y)


def band(logits: torch.Tensor, axis, level: float) -> tuple[torch.Tensor, torch.Tensor]:
    return interval(quantiles(logits, axis, ((1 - level) / 2, (1 + level) / 2)), axis)


def pit(out: dict, targets: dict, net) -> dict:
    """Return the predicted CDF at each true value, per head, over the targets that count."""
    result = {}
    for name, axis in heads(net):
        y = targets[name]
        keep = kept(name, targets)
        result[name] = cdf(out[name], axis, y.nan_to_num(axis.lo))[keep]
    return result


def uniformity(u: torch.Tensor) -> float | None:
    """Return the Kolmogorov-Smirnov distance of values from the uniform distribution."""
    if not u.numel():
        return None
    u = u.double().sort().values
    i = torch.arange(1, len(u) + 1, dtype=torch.float64, device=u.device) / len(u)
    return float(torch.maximum(i - u, u - (i - 1 / len(u))).max())


def curve_width(out: dict, targets: dict) -> float:
    """Return the per-point probability half-width that holds 90 % of whole p(x) curves inside the band."""
    u = cdf(out["field"], FIELD, targets["field"])
    return float(torch.quantile((u - 0.5).abs().amax(1).double(), CURVE))


def confidence(logits: torch.Tensor) -> torch.Tensor:
    """Return the largest probability among the trained noise classes, renormalized without unknown."""
    return F.softmax(logits[..., :UNKNOWN].float(), -1).amax(-1)


def threshold(out: dict) -> float | None:
    """Return the confidence below which the share FLAG of the calibration snapshots falls."""
    return float(torch.quantile(confidence(out["kind"]).double(), FLAG)) if "kind" in out else None


def latest_reading(batch: dict) -> dict:
    """Return the inputs of the latest reading alone, scaled by its largest sample, without facts."""
    keep = batch["mask"] & (batch["time"][..., 0] == 0) if "time" in batch else batch["mask"]
    u = torch.where(keep, batch["v"] * batch["scale"][:, None], 0.0)
    scale = u.abs().amax(1).clamp_min(1e-12)
    one = {"x": batch["x"], "v": u / scale[:, None], "mask": keep, "scale": scale}
    return one | ({"time": torch.where(keep[..., None], batch["time"], 0.0)} if "time" in batch else {})


def range_scores(net, batch: dict, out: dict, pred: dict) -> dict:
    """Return per snapshot the guard scores for h and p(x) outside the trained ranges."""
    lo, hi = (math.log10(v) for v in H_TRAIN[0])
    one = latest_reading(batch)
    ls = torch.log10(one["scale"])
    first = pred["h"][..., 1] + torch.log10(batch["scale"])
    moved = predict(net, one | {"scale": 10 ** (ls - first + (lo + hi) / 2)})[0]["h"]
    axis = net.axes["h"]
    h_low, h_high = cdf(moved, axis, lo - ls), 1 - cdf(moved, axis, hi - ls)
    field, (p_lo, p_hi) = out["field"], P_TRAIN[0]
    edge = lambda p: cdf(field, FIELD, torch.full(field.shape[:-1], p, device=field.device))
    behind = (torch.tensor(QUERY_X, device=field.device)[None] < pred["front"][:, None, 1]).float()
    behind[:, 0] = 1.0
    weight = behind / behind.sum(1, keepdim=True)
    p_low, p_high = (edge(p_lo + EDGE) * weight).sum(1), ((1 - edge(p_hi - EDGE)) * weight).sum(1)
    return {"h": h_low + h_high, "h_low": h_low, "h_high": h_high, "p": torch.maximum(p_low, p_high), "p_low": p_low,
            "p_high": p_high, "h_free": quantiles(moved, axis, LEVELS) + ls[:, None]}


def range_limits(scores: dict) -> dict:
    """Return the guard scores that the share RANGE_FLAG of calibration snapshots exceeds, at least 0.5."""
    return {key: max(0.5, float(torch.quantile(scores[key].double(), 1 - RANGE_FLAG))) for key in ("h", "p")}


def range_metrics(scores: dict, limits: dict, batch: dict) -> dict:
    """Return the shares flagged per guard and among snapshots inside and outside the trained ranges."""
    tg = batch["targets"]
    lh = tg["h"] + torch.log10(batch["scale"])
    (h_lo, h_hi), (p_lo, p_hi) = H_TRAIN[0], P_TRAIN[0]
    behind = seen(tg)
    behind[:, 0] = True
    p_out = ((tg["field"] < p_lo - 1e-3) | (tg["field"] > p_hi + 1e-3)) & behind
    outside = (lh < math.log10(h_lo)) | (lh > math.log10(h_hi)) | p_out.any(1)
    h, p = scores["h"] > limits["h"], scores["p"] > limits["p"]
    return {"h": float(h.float().mean()), "p": float(p.float().mean()), "alarm": _share(h | p, ~outside),
            "found": _share(h | p, outside)}


def range_summary(scores: dict, limits: dict, row: int = 0) -> dict:
    """Return one snapshot's guard scores, flags, unbounded h estimate and the trained ranges."""
    value = lambda key: float(scores[key][row])
    return {"h": value("h"), "h_side": "low" if value("h_low") > value("h_high") else "high",
            "p": value("p"), "p_side": "low" if value("p_low") > value("p_high") else "high",
            "h_free": scores["h_free"][row].tolist(), "flags": {key: value(key) > limits[key] for key in ("h", "p")},
            "limits": limits, "trained": {"h": list(H_TRAIN[0]), "p": list(P_TRAIN[0])}}


def kinds(out: dict, targets: dict, limit: float | None) -> dict:
    """Return noise-type accuracy on trained families and the shares called unknown or below threshold."""
    label, pick = targets["kind"].long(), out["kind"].argmax(-1)
    known = label != UNKNOWN
    result = {"accuracy": float((pick == label)[known].float().mean()) if known.any() else None,
              "unknown": float((pick == UNKNOWN).float().mean())}
    if limit is not None:
        result["flagged"] = float((confidence(out["kind"]) < limit).float().mean())
    return result


def law_scores(pred: dict, targets: dict, evidence: torch.Tensor | None = None) -> dict:
    """Return the shares flagged as another law by true law, and among evident violations."""
    other = 1 - pred["law"][:, 0]
    flagged, law = other > 0.5, targets["law"].long()
    alien, classes = law > 0, torch.tensor(LAW_CLASS, device=law.device)[law]
    result = {"alarm": _share(flagged, ~alien), "found": _share(flagged, alien), "mean": float(other.mean()),
              "type": _share(pred["law"].argmax(-1) == classes, alien & (classes >= 0)),
              "laws": {LAWS[i]: _share(flagged, law == i) for i in law.unique().tolist() if i > 0}}
    if evidence is not None:
        evident = alien & (evidence.to(law.device) >= BLATANT)
        result |= {"evident": _share(evident, alien), "blatant": _share(flagged, evident)}
    return result


def other_metrics(net, batch: dict, limit: float | None = None) -> dict:
    """Return the law and noise scores of a set without p-Laplacian rows."""
    out, pred = predict(net, batch)
    targets = batch["targets"]
    noise = pred["noise"][..., 1] - targets["noise"]
    low, high = band(out["noise"], net.axes["noise"], 0.9)
    inside = (low <= targets["noise"]) & (targets["noise"] <= high)
    result = {"noise": median(noise), "cover": {"noise": float(inside.float().mean())}}
    if "kind" in out:
        result["kind"] = kinds(out, targets, limit)
    if "law" in pred:
        result["law"] = law_scores(pred, targets, batch.get("evidence"))
    return finite(result)


def metrics(net, batch: dict, curve: float | None = None, limit: float | None = None,
            ranges: dict | None = None) -> dict:
    """Errors, coverage, widths, PIT uniformity, curve coverage, noise type and losses on one set."""
    targets = batch["targets"]
    if "law" in targets and bool((targets["law"] > 0).all()):
        return other_metrics(net, batch, limit)
    out, pred = predict(net, batch)
    point = {name: pred[name][..., 1] for name, _ in heads(net)}
    point |= {"arrived": pred["arrived"], "jumps": pred["jumps"]}
    result = errors(point, targets)
    cover, width = {}, {}
    levels = {f"{round(100 * level)}": {} for level in COVERAGE if level != 0.9}
    for name, axis in heads(net):
        y, keep = targets[name], kept(name, targets)
        for level in COVERAGE:
            low, high = band(out[name], axis, level)
            inside = float(((low <= y) & (y <= high))[keep].float().mean())
            if level == 0.9:
                cover[name], width[name] = inside, float((high - low)[keep].median())
            else:
                levels[f"{round(100 * level)}"][name] = inside
    ks = {name: uniformity(u) for name, u in pit(out, targets, net).items()}
    u = cdf(out["field"], FIELD, targets["field"])
    low, high = band(out["field"], FIELD, 0.9)
    curves = {"pointwise": float(((low <= targets["field"]) & (targets["field"] <= high)).all(1).float().mean())}
    if curve is not None:
        curves["calibrated"] = float(((u - 0.5).abs().amax(1) <= curve).float().mean())
    parts = net.losses(out, targets)
    loss = float(sum(value for key, value in parts.items() if key not in EXTRA))
    result.update(cover=cover, width=width, levels=levels, ks=ks, curve=curves, loss=loss)
    if "kind" in out:
        result["kind"] = kinds(out, targets, limit)
    if "fault" in pred and "fault" in targets:
        result["fault"] = fault_scores(pred, targets, batch.get("visible"))
    if "present" in pred and "present" in targets:
        result["present"], result["shared"] = presence_scores(pred, targets), shared_scores(pred, targets)
    if "tier" in pred and "tier" in targets and bool((targets["tier"] >= 0).any()):
        labels = batch["labels"] if "labels" in batch else slot_labels(batch["time"], batch["mask"])
        result["tier"] = tier_scores(pred, targets, labels, batch.get("visible"))
    if "law" in pred:
        result["law"] = law_scores(pred, targets)
    if net.joint is not None:
        result["joint"] = joint_score(net, batch)
    if ranges is not None:
        result["range"] = range_metrics(range_scores(net, batch, out, pred), ranges, batch)
    return finite(result)


def flex_scores(net, cases: dict) -> dict:
    """Return the p(x) error behind the front, its 90 % range coverage and the t error per flex and group means."""
    result, index = {}, 0
    for group, items in cases.items():
        rows = []
        for _, batch, targets in items:
            out, pred = predict(net, batch)
            behind = seen(targets)
            low, high = band(out["field"], FIELD, 0.9)
            y = targets["field"]
            rows.append({"field": median(pred["field"][..., 1] - y, behind),
                         "cover": float(((low <= y) & (y <= high))[behind].float().mean()),
                         "t": float((pred["t"][:, 1] - targets["t"]).abs()[0])})
            result[f"case{index}"] = rows[-1]
            index += 1
        result[group] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]} if rows else {}
    return finite(result)


def loss(net, batch: dict) -> float:
    """Return the summed loss of every head except the joint and fault heads."""
    out, _ = predict(net, batch)
    return float(sum(value for key, value in net.losses(out, batch["targets"]).items() if key not in EXTRA))


def _share(hit: torch.Tensor, among: torch.Tensor) -> float | None:
    return float((hit & among).sum()) / int(among.sum()) if among.any() else None


def fault_scores(pred: dict, targets: dict, visible: torch.Tensor | None = None) -> dict:
    """Return alarms, precision, hidden share, and found, type, unknown and size scores on visible faults."""
    p, band = pred["fault"], pred["fault_band"]
    label = targets["fault"][:, :p.shape[1]].long()
    y = targets["fault_size"][:, :p.shape[1]]
    valid = label >= 0
    flagged, pick = p[..., 0] < 0.5, p.argmax(-1)
    faulty, healthy = valid & (label > 0), valid & (label == 0)
    shown = faulty if visible is None else faulty & visible[:, :p.shape[1]]
    known = shown & (label != FAULT_UNKNOWN)
    sized = known & torch.isfinite(y) & torch.isfinite(band[..., 0])
    inside = (band[..., 0] <= y) & (y <= band[..., 2])
    return {"alarm": _share(flagged, healthy), "found": _share(flagged, shown), "precision": _share(faulty, flagged & valid),
            "type": _share(pick == label, known), "unknown": _share(pick == FAULT_UNKNOWN, shown & (label == FAULT_UNKNOWN)),
            "size_cover": _share(inside, sized), "hidden": None if visible is None else _share(~shown, faulty)}


def tier_scores(pred: dict, targets: dict, labels: torch.Tensor, visible: torch.Tensor | None = None) -> dict:
    """Return tier accuracy, wrong labels contradicted, right labels doubted, multiplier coverage, unreliable scores."""
    p = pred["tier"]
    width = p.shape[1]
    tier, label = targets["tier"][:, :width].long(), labels[:, :width]
    on = tier >= 0
    said = (p > 0.5).long()
    given = on & (label > 0)
    wrong = given & (label - 1 != tier)
    contradicts = said != label - 1
    y, band = targets["multiplier"][:, :width], pred["multiplier"]
    inside = (band[..., 0] <= y) & (y <= band[..., 2])
    faulty = on & (targets["fault"][:, :width] > 0)
    shown = faulty if visible is None else faulty & visible[:, :width]
    flagged = on & (pred["fault"][..., 0] < 0.5)
    return {"accuracy": _share(said == tier, on), "wrong": _share(contradicts, wrong),
            "doubted": _share(contradicts, given & ~wrong), "cover": _share(inside, on & torch.isfinite(y)),
            "precision": _share(faulty, flagged), "recall": _share(flagged, shown)}


def presence_scores(pred: dict, targets: dict) -> dict:
    """Return the micro-F1 of noise-class presence at 50 % and the share fully right."""
    said, true = pred["present"] > 0.5, targets["present"] > 0.5
    hits, wrong = int((said & true).sum()), int((said ^ true).sum())
    return {"f1": 2 * hits / (2 * hits + wrong) if hits or wrong else None,
            "exact": float((said == true).all(1).float().mean())}


def shared_scores(pred: dict, targets: dict) -> dict:
    """Return shared errors found, false alarms and the 90 % size coverage of present errors."""
    said, on, y, band = pred["shared"] > 0.5, targets["shared"] > 0.5, targets["shared_size"], pred["shared_band"]
    inside = (band[..., 0] <= y) & (y <= band[..., 2])
    return {"found": _share(said, on), "alarm": _share(said, ~on), "cover": _share(inside, on & torch.isfinite(y))}


def error_report(net, sets: dict) -> dict:
    """Return presence scores per noise class and detection and size scores per shared error."""
    noise, shared, quiet = [], None, []
    for key in ("standard", "mixed", "stack", "series", "shared"):
        if key not in sets or "present" not in sets[key]["targets"]:
            continue
        _, pred = predict(net, sets[key])
        if "present" not in pred:
            return {}
        targets = sets[key]["targets"]
        if key in ("standard", "mixed", "stack"):
            noise.append((pred["present"] > 0.5, targets["present"] > 0.5))
        else:
            quiet.append((pred["shared"] > 0.5, targets["shared"] > 0.5))
            if key == "shared":
                shared = (pred["shared"] > 0.5, targets["shared"] > 0.5, targets["shared_size"], pred["shared_band"])
    report = {}
    if noise:
        said, true = (torch.cat(parts) for parts in zip(*noise))
        report["families"] = [{"family": name, "label": TITLES[name], "count": int(true[:, k].sum()),
                               "found": _share(said[:, k], true[:, k]), "alarm": _share(said[:, k], ~true[:, k])}
                              for k, name in enumerate(CLASSES)]
    if shared is not None:
        said, on, y, band = shared
        flagged, present = (torch.cat(parts) for parts in zip(*quiet))
        rows = []
        for k, name in enumerate(SHARED):
            sized = on[:, k] & torch.isfinite(y[:, k])
            inside = (band[:, k, 0] <= y[:, k]) & (y[:, k] <= band[:, k, 2])
            rows.append({"name": name, "label": SHARED_TITLES[name], "count": int(on[:, k].sum()),
                         "found": _share(said[:, k], on[:, k]), "alarm": _share(flagged[:, k], ~present[:, k]),
                         "size_error": median(band[:, k, 1] - y[:, k], sized), "size_cover": _share(inside, sized)})
        report["shared"] = rows
    return finite(report)


def fault_report(net, sets: dict) -> dict:
    """Return confusion, scores and hidden share per family, reliability and scores by readings."""
    rows, first = [], None
    for key in ("faults", "unseen"):
        batch = sets.get(key)
        if batch is None or "faults" not in batch:
            continue
        _, pred = predict(net, batch)
        if "fault" not in pred:
            return {}
        p, band = pred["fault"], pred["fault_band"]
        width = p.shape[1]
        label, family = batch["targets"]["fault"][:, :width].long(), batch["faults"][:, :width]
        y = batch["targets"]["fault_size"][:, :width]
        visible = batch["visible"][:, :width] if "visible" in batch else label > 0
        valid, flagged = label >= 0, p[..., 0] < 0.5
        rows.append((family[valid], p.argmax(-1)[valid], flagged[valid], label[valid], y[valid], band[valid], visible[valid]))
        if key == "faults":
            readings = batch["readings"][:, None].expand_as(label)
            first = (readings[valid], (label > 0)[valid], visible[valid], flagged[valid], (1 - p[..., 0])[valid])
    if not rows:
        return {}
    family, pick, flagged, label, y, band, visible = (torch.cat(parts) for parts in zip(*rows))
    shown = visible | (label == 0)
    present = [f for f in range(len(FAULT_FAMILIES)) if (family == f).any()]
    confusion = [[_share(pick == c, (family == f) & shown) for c in range(len(FAULT_CLASSES))] for f in present]
    types = []
    for f in present:
        name, own = FAULT_FAMILIES[f], family == f
        entry = {"family": name, "label": FAULT_TITLES[name], "count": int(own.sum()), "found": _share(flagged, own & shown),
                 "type": _share(pick == label, own & shown),
                 "hidden": None if name == "healthy" else _share(~visible, own)}
        if name in SIZED:
            sized = own & visible & torch.isfinite(y) & torch.isfinite(band[:, 0])
            if sized.any():
                entry["size_error"] = float((band[:, 1] - y)[sized].abs().median())
                entry["size_cover"] = _share((band[:, 0] <= y) & (y <= band[:, 2]), sized)
        types.append(entry)
    edges = torch.linspace(0, 1, 11)
    reliability, strata = [], []
    if first is not None:
        readings, bad, seen_bad, flag, probs = first
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = (probs >= lo) & ((probs < hi) | (hi == 1))
            if inside.any():
                reliability.append({"lo": float(lo), "hi": float(hi), "count": int(inside.sum()),
                                    "predicted": float(probs[inside].mean()), "observed": float(bad[inside].float().mean())})
        for title, lo, hi in (("1", 1, 1), ("2–4", 2, 4), ("5–8", 5, 8), ("9–16", 9, 16)):
            own = (readings >= lo) & (readings <= hi)
            if own.any():
                strata.append({"label": title, "sensors": int(own.sum()), "found": _share(flag, own & seen_bad),
                               "alarm": _share(flag, own & ~bad)})
    return finite({"families": [FAULT_FAMILIES[f] for f in present], "classes": list(FAULT_CLASSES),
                   "titles": FAULT_TITLES, "confusion": confusion, "types": types, "reliability": reliability,
                   "readings": strata})


def attention_peaks(net, batch: dict, rows: int = 256) -> dict:
    """Return the largest attention logit over real keys per encoder layer and over every attention layer."""
    mask = batch["mask"][:rows]
    keys = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
    found, hooks = {}, []

    def hook(name):
        def measure(module, args, kwargs):
            memory = args[1] if len(args) > 1 else kwargs.get("memory")
            q, k, _ = module.project(args[0], memory)
            score = (q.float() @ k.float().transpose(-1, -2)).abs() / math.sqrt(q.shape[-1])
            if score.shape[-1] == keys.shape[1]:
                score = score.masked_fill(~keys[:, None, None, :], 0.0)
            found[name] = float(score.amax())
        return measure

    for name, module in net.named_modules():
        if isinstance(module, Attention):
            hooks.append(module.register_forward_pre_hook(hook(name), with_kwargs=True))
    try:
        with torch.no_grad(), torch.autocast(mask.device.type, dtype=torch.bfloat16, enabled=mask.is_cuda):
            net(batch["x"][:rows], batch["v"][:rows], mask, batch["scale"][:rows], time=times(batch, slice(rows)),
                facts=told(batch, slice(rows)))
    finally:
        for handle in hooks:
            handle.remove()
    layers = {name.split(".")[2]: value for name, value in found.items() if name.startswith("blocks.layers.")}
    return layers | {"max": max(found.values())}


def joint_rows(net, batch: dict, chunk: int = 128) -> torch.Tensor:
    """Return each snapshot's negative joint log density of its true parameters; NaN where unrepresentable."""
    targets = batch["targets"]
    values = slot_values(targets["theta"], targets["h"], targets["t"]).float()
    rows = slot_used(values)[:, 0]
    out = torch.full((values.shape[0],), math.nan, device=values.device)
    with torch.no_grad():
        for i in range(0, values.shape[0], chunk):
            s = slice(i, i + chunk)
            if not rows[s].any():
                continue
            keep = rows[s]
            time, facts = times(batch, s), told(batch, s)
            memory = net.encode(batch["x"][s][keep], batch["v"][s][keep], batch["mask"][s][keep], batch["scale"][s][keep],
                                None if time is None else time[keep], facts=None if facts is None else facts[keep])
            out[i:i + chunk][keep] = -net.log_q(memory, batch["mask"][s][keep], values[s][keep]).float()
    return out


def joint_score(net, batch: dict, chunk: int = 128) -> float | None:
    """Return the mean negative joint log density of the true parameters, h and t over representable rows."""
    rows = joint_rows(net, batch, chunk)
    known = ~rows.isnan()
    return float(rows[known].mean()) if known.any() else None


def fact_scores(net, batch: dict) -> dict:
    """Return per snapshot the joint score, p(x) error and band share behind the front, t error."""
    out, pred = predict(net, batch)
    targets = batch["targets"]
    behind = seen(targets).float()
    count = behind.sum(1)
    per_row = lambda v: torch.where(count > 0, (v.float() * behind).sum(1) / count.clamp_min(1), math.nan)
    low, high = band(out["field"], FIELD, 0.9)
    y = targets["field"]
    return {"joint": joint_rows(net, batch) if net.joint is not None else None,
            "field": per_row((pred["field"][..., 1] - y).abs()), "cover": per_row((low <= y) & (y <= high)),
            "t": (pred["t"][:, 1] - targets["t"]).abs()}


def _middle(values: torch.Tensor, rows: torch.Tensor, mean: bool = False) -> float | None:
    v = values[rows]
    v = v[torch.isfinite(v)]
    return None if not v.numel() else float(v.mean() if mean else v.median())


def fact_gain(before: dict, after: dict, rows: torch.Tensor) -> dict:
    """Return the joint gain in nats and p(x), t and coverage without and with stated facts."""
    out = {"count": int(rows.sum()), "nats": None}
    if before["joint"] is not None:
        both = rows & torch.isfinite(before["joint"]) & torch.isfinite(after["joint"])
        out["nats"] = float((before["joint"] - after["joint"])[both].mean()) if both.any() else None
    for key in ("field", "t", "cover"):
        out[key] = [_middle(before[key], rows, key == "cover"), _middle(after[key], rows, key == "cover")]
    return out


def falsehood(truth: dict, name: str, gen: torch.Generator) -> tuple[dict, torch.Tensor]:
    """Return claims that make one fact group false and the snapshots where they are."""
    rows = torch.ones_like(truth["law"])
    other = lambda value, size: (value + 1 + torch.randint(size - 1, value.shape, generator=gen, device=value.device)) % size
    if name in CLAIMS:
        return truth | {name: ~truth[name]}, rows
    if name == "noise":
        return truth | {"noise": 1 - truth["noise"]}, rows
    if name in ("family", "jumps"):
        size = FACT_CHOICES[name] if name == "family" else MAX_JUMPS + 1
        return truth | {name: other(truth[name].clamp_min(0), size)}, truth[name] >= 0
    shift = {"level": 0.5, "h": 0.3, "t": 0.5}[name]
    return truth | {name: truth[name] + shift}, truth["noise"] > 0 if name == "level" else rows


def fact_report(net, batch: dict, told: dict, count: int = 1024, reference: int = 512) -> dict:
    """Return the value of each fact stated where true, of all together, of false ones, and of the reference world's."""
    batch = take_rows(batch, torch.arange(min(count, batch["x"].shape[0]), device=batch["x"].device))
    truth = truths(batch)
    able = stateable(truth)
    nothing = torch.zeros_like(able)
    run = lambda claims, stated: fact_scores(net, batch | {"facts": fact_inputs(claims, stated)})
    base = run(truth, nothing)
    gen = torch.Generator(able.device).manual_seed(0)
    groups = []
    for g, name in enumerate(FACTS):
        only = nothing.clone()
        only[:, g] = able[:, g]
        entry = {"key": name, "title": FACT_TITLES[name]} | fact_gain(base, run(truth, only), able[:, g])
        claims, wrong = falsehood(truth, name, gen)
        if wrong.any():
            stated = nothing.clone()
            stated[:, g] = wrong
            entry["wrong"] = fact_gain(base, run(claims, stated), wrong)
        groups.append(entry)
    every = torch.ones_like(truth["law"])
    told = take_rows(told, torch.arange(min(reference, told["x"].shape[0]), device=told["x"].device))
    known = truths(told)
    stated = reference_stated(known)
    scores = lambda s: fact_scores(net, told | {"facts": fact_inputs(known, s)})
    gain = fact_gain(scores(torch.zeros_like(stated)), scores(stated), stated.any(1))
    return finite({"rows": int(every.sum()), "groups": groups, "all": fact_gain(base, run(truth, able), every),
                   "reference": {"stated": [*REFERENCE, "level"]} | gain})


def scorer(net, batch: dict):
    """Return a function that scores coverage, width, error and noise type on snapshot subsets."""
    out, pred = predict(net, batch)
    targets = batch["targets"]
    right = (out["kind"].argmax(-1) == targets["kind"].long()) if "kind" in out else None
    behind = seen(targets)
    low, high = band(out["field"], FIELD, 0.9)
    field_in = (low <= targets["field"]) & (targets["field"] <= high)
    field_error = (pred["field"][..., 1] - targets["field"]).abs()
    scalars = {name: band(out[name], net.axes[name], 0.9) for name in ("h", "t")}

    def row(label: str, snaps: torch.Tensor, points: torch.Tensor | None = None, typed: bool = True) -> dict:
        points = (behind if points is None else points) & snaps[:, None]
        entry = {"label": label, "count": int(snaps.sum()), "points": int(points.sum())}
        if points.any():
            entry |= {"field": float(field_in[points].float().mean()), "width": float((high - low)[points].median()),
                      "error": float(field_error[points].median())}
        for name, (lo, hi) in scalars.items():
            y = targets[name]
            if snaps.any():
                entry[name] = float(((lo <= y) & (y <= hi))[snaps].float().mean())
        if typed and right is not None and snaps.any():
            entry["kind"] = float(right[snaps].float().mean())
        if snaps.any():
            entry["t_error"] = float((pred["t"][..., 1] - targets["t"]).abs()[snaps].median())
        return entry

    return row


def _standard(net, batch: dict) -> tuple[dict, Callable]:
    """Return strata by noise level, sample count, time and slope, and the row scorer."""
    row, targets = scorer(net, batch), batch["targets"]
    noise, n, stage = 10 ** targets["noise"].double(), batch["mask"].sum(1), batch["stage"]
    noise = torch.where(targets["noise"] <= NOISE_FLOOR + 1e-6, 0.0, noise)
    profile = batch["profile"].double()
    cells = profile.shape[1] - 1
    query = torch.from_numpy((QUERY_X * cells).astype(int)).to(profile.device)
    slope = (profile[:, query + 1] - profile[:, query]).abs() * cells
    behind = seen(targets)
    groups = {
        "noise": [("none", noise == 0), ("below 0.1 %", (noise > 0) & (noise < 1e-3)),
                  ("0.1–1 %", (noise >= 1e-3) & (noise < 1e-2)), ("1–3 %", (noise >= 1e-2) & (noise < 3e-2)),
                  ("3 % and more", noise >= 3e-2)],
        "samples": [("4–15", n < 16), ("16–40", (n >= 16) & (n <= 40)), ("41–80", (n > 40) & (n <= 80)),
                    ("81 and more", n > 80)],
        "time": [("front moving", stage < 1), ("1–3 hit times", (stage >= 1) & (stage < 3)),
                 ("3–10 hit times", (stage >= 3) & (stage < 10)), ("10–30 hit times", stage >= 10)],
    }
    result = {key: [row(label, snaps) for label, snaps in items] for key, items in groups.items()}
    every = torch.ones_like(stage, dtype=torch.bool)
    result["slope"] = [row(label, every, points, False) for label, points in [
        ("ahead of the front", ~behind), ("|u′| below 0.5", behind & (slope < 0.5)),
        ("|u′| 0.5–2", behind & (slope >= 0.5) & (slope <= 2)), ("|u′| above 2", behind & (slope > 2))]]
    return result, row


def _series(net, batch: dict) -> dict:
    """Return strata by reading count and window."""
    row, count, window = scorer(net, batch), batch["readings"], batch["window"]
    return {"readings": [row("1", count == 1), row("2–4", (count >= 2) & (count <= 4)),
                         row("5–8", (count >= 5) & (count <= 8)), row("9–16", (count >= 9) & (count <= 16)),
                         row("17 and more", count > 16)],
            "window": [row("below 0.01 hit", window < 0.01), row("0.01–0.1", (window >= 0.01) & (window < 0.1)),
                       row("0.1–1", (window >= 0.1) & (window < 1)), row("1 hit and more", window >= 1)]}


def _history(net, series: dict, latest: dict) -> dict:
    """Return Series and Latest reading scores by the series' reading count and window."""
    full, last = scorer(net, series), scorer(net, latest)
    count, window = series["readings"], series["window"]
    pair = lambda label, snaps: {"label": label, "series": full(label, snaps), "latest": last(label, snaps)}
    return {"history": [pair("1", count == 1), pair("2–4", (count >= 2) & (count <= 4)),
                        pair("5–8", (count >= 5) & (count <= 8)), pair("9–16", count >= 9)],
            "span": [pair("below 0.01 hit", window < 0.01), pair("0.01–0.1", (window >= 0.01) & (window < 0.1)),
                     pair("0.1–1", (window >= 0.1) & (window < 1)), pair("1 hit and more", window >= 1)]}


def layers(batch: dict) -> torch.Tensor:
    """Return the noise-family count per snapshot; without the layers extra, 0 or 1."""
    return batch["layers"] if "layers" in batch else (batch["targets"]["kind"] != 0).long()


def _shared(net, batch: dict) -> list[dict]:
    """Return strata by shared error component; a snapshot counts in every component it has."""
    row = scorer(net, batch)
    flags = batch.get("shared")
    if flags is None:
        return [row("none", torch.ones_like(batch["scale"], dtype=torch.bool))]
    return [row("none", ~flags.any(1)), *(row(SHARED_ROWS[name], flags[:, k]) for k, name in enumerate(SHARED))]


def strata(net, sets: dict) -> dict:
    """Return coverage, error and noise type by condition on four test sets."""
    result = {}
    if "standard" in sets:
        standard, row = _standard(net, sets["standard"])
        result |= standard
        if "mixed" in sets:
            mixed = scorer(net, sets["mixed"])
            result["families"] = [row("1", layers(sets["standard"]) == 1), mixed("2–3", layers(sets["mixed"]) >= 2)]
    if "series" in sets and "readings" in sets["series"]:
        result |= _series(net, sets["series"])
        latest = sets.get("latest")
        if latest is not None and torch.equal(latest["targets"]["t"], sets["series"]["targets"]["t"]):
            result |= _history(net, sets["series"], latest)
    if "shared" in sets:
        result["shared"] = _shared(net, sets["shared"])
    return finite(result)


def classes(net, batch: dict, limit: float | None = None) -> list[dict]:
    """Return per noise class the shares correct, unknown and flagged and the commonest wrong answer."""
    out, _ = predict(net, batch)
    if "kind" not in out:
        return []
    label, pick = batch["targets"]["kind"].long(), out["kind"].argmax(-1)
    low = confidence(out["kind"]) < limit if limit is not None else None
    rows = []
    for k, name in enumerate(CLASSES):
        chosen = label == k
        total = int(chosen.sum())
        if not total:
            continue
        answers = torch.bincount(pick[chosen], minlength=len(CLASSES)).double() / total
        other = int(torch.where(torch.arange(len(CLASSES), device=answers.device) == k, -1.0, answers).argmax())
        rows.append({"label": TITLES[name], "count": total, "correct": float(answers[k]), "unknown": float(answers[UNKNOWN]),
                     "other": TITLES[CLASSES[other]], "other_share": float(answers[other]),
                     "flagged": None if low is None else float(low[chosen].float().mean())})
    return rows


def histograms(net, batch: dict) -> dict:
    """Return the share of true values in each tenth of the predicted distribution, per head."""
    out, _ = predict(net, batch)
    result = {}
    for name, u in pit(out, batch["targets"], net).items():
        counts = torch.histc(u.float(), PIT_BINS, 0.0, 1.0)
        result[name] = (counts / counts.sum().clamp_min(1)).tolist()
    return result


def samples(net, batch: dict, rows: list[int], count: int, gen: torch.Generator) -> list[list[list[float]]]:
    """Return count joint sample curves p(x) at the query points for each row."""
    if net.joint is None:
        return [[] for _ in rows]
    index = torch.tensor(rows, device=batch["x"].device)
    with torch.no_grad():
        memory = net.encode(batch["x"][index], batch["v"][index], batch["mask"][index], batch["scale"][index],
                            times(batch, index), facts=told(batch, index))
        values, _ = net.sample(memory, batch["mask"][index], count, gen)
    theta = values[..., :THETA].double().cpu().numpy()
    return build_field(theta)[..., QUERY_CELLS].round(4).tolist()


def speed(net, batch: dict) -> float:
    """Return network microseconds per snapshot on a fixed batch."""
    predict(net, batch)
    if batch["x"].is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    predict(net, batch)
    if batch["x"].is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / batch["x"].shape[0] * 1e6


def table_fit(bank: Bank, batch: dict, count: int, chunk: int = 1 << 19) -> tuple[dict, dict, float]:
    """Fit the first latest readings by the closest bank profile; return predictions, targets, ms."""
    times = bank.t.shape[1]
    profiles = bank.u.reshape(-1, bank.cells + 1)
    h = bank.h.repeat_interleave(times).float()
    count = min(count, batch["x"].shape[0])
    pick = torch.empty(count, dtype=torch.long, device=profiles.device)
    start = time.perf_counter()
    for b in range(count):
        m = batch["mask"][b] & (batch["time"][b, :, 0] == 0) if "time" in batch else batch["mask"][b]
        x = batch["x"][b, m]
        u = batch["v"][b, m] * batch["scale"][b]
        cell = (x * CELLS).floor().clamp(max=CELLS - 1).long()
        w = x * CELLS - cell
        best, where = math.inf, 0
        for s in range(0, profiles.shape[0], chunk):
            rows = profiles[s:s + chunk]
            a = (decode(rows[:, cell]) * (1 - w) + decode(rows[:, cell + 1]) * w) * h[s:s + chunk, None]
            sse = ((a - u) ** 2).sum(1)
            i = int(sse.argmin())
            if float(sse[i]) < best:
                best, where = float(sse[i]), s + i
        pick[b] = where
    elapsed = (time.perf_counter() - start) / count * 1e3
    j, k = pick // times, pick % times
    t, hit = bank.t[j, k], bank.hit[j]
    arrived = t >= hit
    scale = batch["scale"][:count].double()
    point = {
        "h": (torch.log10(bank.h[j]) - torch.log10(scale)).float(),
        "t": torch.log10(t).float(),
        "front": bank.front[j, k],
        "remaining": torch.where(arrived, torch.nan, torch.log10((hit - t).clamp_min(1e-300))).float(),
        "arrived": arrived.float(),
        "field": bank.field[j][:, bank.query_cells()],
        "jumps": bank.jumps[j].float(),
    }
    targets = {name: value[:count] for name, value in batch["targets"].items()}
    return point, targets, elapsed


def choose(batch: dict, kind: str) -> int:
    """Return the first snapshot matching an example kind or noise family, preferring fields with jumps."""
    stage, front = batch["stage"], batch["targets"]["front"]
    rules = {
        "early": (stage < 1) & (front < 0.5),
        "midway": (stage < 1) & (front > 0.6),
        "after": (stage > 1.2) & (stage < 3),
        "steady": stage > 12,
        "any": torch.ones_like(stage, dtype=torch.bool),
    }
    family = batch["family"] == FAMILIES.index(kind) if kind in FAMILIES else rules["any"]
    if kind in FAMILIES:
        rules[kind] = family & (batch["targets"]["noise"] > -2.5) & (stage < 1) & (front > 0.4)
    rule = rules[kind]
    jumps = batch["targets"]["jumps"].sum(1) > 0
    many = batch["readings"] >= 4 if "readings" in batch else rules["any"]
    for hits in ((rule & jumps & many).nonzero(), (rule & many).nonzero(), (rule & jumps).nonzero(), rule.nonzero(),
                 family.nonzero()):
        if hits.numel():
            return int(hits[0])
    return 0


def legible(batch: dict) -> torch.Tensor:
    """Mark snapshots whose latest reading has at least 8 samples, or 16 without earlier readings."""
    latest = batch["mask"] & (batch["time"][..., 0] == 0) if "time" in batch else batch["mask"]
    single = batch["readings"] == 1 if "readings" in batch else torch.ones_like(batch["mask"][:, 0])
    return latest.sum(1) >= torch.where(single, 16, 8)


def difficulty(batch: dict, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a per-snapshot hardness of a set's tested property and the snapshots eligible as examples."""
    t = batch["targets"]
    rows = legible(batch)
    many = rows & (batch["readings"] >= 4) if "readings" in batch else rows
    if key in ("bump", "reversed"):
        seen = -torch.log10(batch["evidence"].clamp(1e-12, 1e3)) - batch["strength"]
        return seen, rows & (batch["evidence"] >= BLATANT)
    if key in ("transport", "growth"):
        short = torch.where(batch["readings"] > 1, -torch.log10(batch["window"].clamp(1e-2, 1.0)), 2.0)
        return -torch.log10(batch["strength"].abs().clamp_min(1e-12)) + short, rows
    real = t["tier"] >= 0
    known = ((batch["labels"] == 1 + t["tier"]) & real).sum(1) / real.sum(1).clamp_min(1)
    if key == "precise":
        return (1 - known) + (-t["noise"] - 1) / 4, many & real.any(1)
    faulty = ((t["fault"] > 0) & real).sum(1) / real.sum(1).clamp_min(1)
    return faulty + (1 - known), many & real.any(1)


def pick(batch: dict, key: str, kind: str) -> int:
    """Return the example of a kind: a hardness quantile, the clearest series of a law or a stage rule."""
    if kind in LEVELS_OF:
        score, eligible = difficulty(batch, key)
        rows = eligible.nonzero()[:, 0]
        rows = rows[score[rows].argsort(stable=True)]
        return int(rows[round(LEVELS_OF[kind] * (len(rows) - 1))]) if len(rows) else 0
    if kind in LAWS:
        own = (batch["targets"]["law"] == LAWS.index(kind)) & (batch["readings"] >= 4) & legible(batch)
        size = torch.where(own, batch["strength"].abs(), -math.inf)
        return int(size.argmax())
    return choose(batch, kind)


def history(batch: dict, i: int) -> list[dict]:
    """Return the earlier readings, earliest first, with log10 gap, samples, sensor slots and true profile."""
    if "profiles" not in batch:
        return []
    m, reading = batch["mask"][i], batch["time"][i, :, 0].long()
    out = []
    for r in sorted(set(reading[m].tolist()) - {0}, reverse=True):
        keep = m & (reading == r)
        out.append({"lag": float(batch["time"][i, keep, 1][0]), "x": batch["x"][i, keep].tolist(),
                    "u": (batch["v"][i, keep] * batch["scale"][i]).tolist(),
                    "sensor": batch["time"][i, keep, 3].long().tolist(),
                    "profile": batch["profiles"][i, r].tolist()})
    return out


def frame(batch: dict, i: int) -> dict:
    """Return the samples, true profile, field, jumps, noise, earlier readings and targets of one snapshot."""
    m = batch["mask"][i] & (batch["time"][i, :, 0] == 0) if "time" in batch else batch["mask"][i]
    truth = {name: float(value[i]) for name, value in batch["targets"].items() if value.dim() == 1}
    truth["h"] += math.log10(float(batch["scale"][i]))
    law = int(truth.get("law", 0))
    if law:
        truth |= dict.fromkeys(("h", "t", "front", "remaining", "arrived"))
    truth["sigma"] = batch["targets"]["sigma"][i].round(decimals=4).tolist()
    if "present" in batch["targets"]:
        truth["present"] = batch["targets"]["present"][i].long().tolist()
        truth["shared"] = batch["targets"]["shared"][i].long().tolist()
        truth["shared_size"] = batch["targets"]["shared_size"][i].round(decimals=5).tolist()
    tiered = "tier" in batch["targets"] and bool((batch["targets"]["tier"][i] >= 0).any())
    if tiered:
        truth["tier"] = batch["targets"]["tier"][i].long().tolist()
        truth["multiplier"] = batch["targets"]["multiplier"][i].round(decimals=4).tolist()
    earlier = history(batch, i)
    return {
        "index": i, "family": FAMILIES[int(batch["family"][i])],
        "x": batch["x"][i, m].tolist(),
        "u": (batch["v"][i, m] * batch["scale"][i]).tolist(),
        "profile": batch["profile"][i].tolist(),
        "cells": None if law else batch["cells"][i].cpu().numpy().round(4).tolist(),
        "jumps": [] if law else
        ((np.flatnonzero(batch["targets"]["jumps"][i].cpu().numpy() > 0.5) + 0.5) / QUERIES).tolist(),
        "strength": float(batch["strength"][i]) if "strength" in batch else None,
        "level": float(batch["level"][i]),
        "stage": float(batch["stage"][i]),
        "truth": finite(truth),
        "history": earlier,
        "window": float(batch["window"][i]) if earlier else None,
        "sensor": batch["time"][i, m, 3].long().tolist() if "time" in batch else None,
        "faults": batch["faults"][i].tolist() if "faults" in batch else None,
        "layers": int(batch["layers"][i]) if "layers" in batch else None,
        "shared": [SHARED_ROWS[name] for k, name in enumerate(SHARED) if batch["shared"][i, k]]
        if "shared" in batch else None,
        "labels": slot_labels(batch["time"][i:i + 1], batch["mask"][i:i + 1])[0].tolist() if tiered else None,
        "facts": [FACT_TITLES[name] for g, name in enumerate(FACTS) if batch["stated"][i, g]] if "stated" in batch else None,
    }


def example_frames(sets: dict, titles: dict) -> list[dict]:
    """Return the fixed part of the example snapshots."""
    return [{"set": key, "kind": kind, "title": titles[key]} | frame(sets[key], pick(sets[key], key, kind))
            for key, kinds in PICKS.items() if key in sets for kind in kinds]


def summary(pred: dict, log_scale: float) -> dict:
    """Return the first snapshot's quantiles with edge intervals, absolute log10 h, bands and class probabilities."""
    out = {}
    for name, axis in [*pred["axes"].items(), ("field", FIELD), *([("sigma", SPREAD)] if "sigma" in pred else [])]:
        low, high = interval(pred[name][0], axis)
        q = torch.stack([low, pred[name][0][..., 1], high], -1) + (log_scale if name == "h" else 0.0)
        out[name] = q.round(decimals=5).tolist()
    if "curve" in pred:
        out["curve"] = torch.stack(pred["curve"], -1)[0].round(decimals=5).tolist()
    out["arrived"] = float(pred["arrived"][0])
    out["jumps"] = pred["jumps"][0].round(decimals=4).tolist()
    if "kind" in pred:
        out["kind"] = pred["kind"][0].round(decimals=4).tolist()
    if "fault" in pred:
        out["fault"] = torch.stack([1 - pred["fault"][0, :, 0], pred["fault"][0].argmax(-1).float()], -1).round(decimals=3).tolist()
    if "present" in pred:
        out["present"] = pred["present"][0].round(decimals=4).tolist()
        band = pred["shared_band"][0]
        out["shared"] = torch.stack([pred["shared"][0], band[:, 1], band[:, 0], band[:, 2]], -1).round(decimals=5).tolist()
    if "tier" in pred:
        band = pred["multiplier"][0]
        out["tier"] = torch.stack([pred["tier"][0], band[:, 1], band[:, 0], band[:, 2]], -1).round(decimals=4).tolist()
    if "law" in pred:
        out["law"] = pred["law"][0].round(decimals=4).tolist()
    return out


def describe(net, batch: dict, rows: list[int], curve: float | None, draws: int = 0, seed: int = 0,
             ranges: dict | None = None) -> list[dict]:
    """Return row summaries with the curve-wide band, joint sample curves and range guard."""
    gen = torch.Generator(batch["x"].device).manual_seed(seed)
    curves = samples(net, batch, rows, draws, gen) if draws else [[] for _ in rows]
    result = []
    for i, drawn in zip(rows, curves):
        one = {key: batch[key][i:i + 1] for key in ("x", "v", "mask", "scale", "time", "facts") if key in batch}
        out, pred = predict(net, one)
        if curve is not None:
            pred["curve"] = band(out["field"], FIELD, 2 * curve)
        entry = summary(pred, math.log10(float(batch["scale"][i])))
        entry["range"] = range_summary(range_scores(net, one, out, pred), ranges or RANGE_LIMITS)
        result.append(entry | ({"samples": drawn} if drawn else {}))
    return result


def example_predictions(net, sets: dict, frames: list[dict], curve: float | None = None,
                        ranges: dict | None = None) -> list[dict]:
    """Return the network's quantiles, p(x) bands, jump probabilities, sample curves and range guard per example."""
    return [describe(net, sets[frame["set"]], [frame["index"]], curve, draws=6, ranges=ranges)[0] for frame in frames]
