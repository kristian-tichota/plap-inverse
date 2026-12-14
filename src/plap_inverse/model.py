import math
import re
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from .data import (BREAKS, CELLS, CLASSES, FACT_COLUMNS, FAULT_CLASSES, GAP, LAW_CLASS, MAX_JUMPS, NOISE_FLOOR,
                   PHYSICS, PIECE, QUERY_X, SHARED, SIZED, TIME, TRAIN, VALUE_AT)

@dataclass(frozen=True)
class Axis:
    """Histogram bins on [lo, hi], uniform in y or, with a scale, in asinh(y / scale)."""

    lo: float
    hi: float
    bins: int
    scale: float = 0.0

    def warp(self, y: torch.Tensor) -> torch.Tensor:
        return torch.asinh(y / self.scale) if self.scale else y

    def unwarp(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sinh(z) * self.scale if self.scale else z

    @property
    def span(self) -> tuple[float, float]:
        return (math.asinh(self.lo / self.scale), math.asinh(self.hi / self.scale)) if self.scale else (self.lo, self.hi)

    @property
    def width(self) -> float:
        lo, hi = self.span
        return (hi - lo) / self.bins

    def position(self, y: torch.Tensor) -> torch.Tensor:
        """Return y in bin units from lo."""
        return (self.warp(y.clamp(self.lo, self.hi)) - self.span[0]) / self.width


AXES = {
    "h": Axis(-1.0, 12.0, 512, scale=0.002),
    "t": Axis(-34.0, 26.0, 960),
    "front": Axis(0.0, 1.0, 512),
    "remaining": Axis(-34.0, 26.0, 960),
    "noise": Axis(NOISE_FLOOR, 0.0, 250),
}
LEGACY = {
    "h": Axis(-1.0, 2.5, 448),
    "t": Axis(-34.0, 26.0, 960),
    "front": Axis(0.0, 1.0, 128),
    "remaining": Axis(-34.0, 26.0, 960),
}
FIELD = Axis(2.0, 16.0, 224)
SPREAD = Axis(NOISE_FLOOR, 0.0, 125)
HEADS = ("legacy", "marginal", "joint", "noise", "faults", "errors", "tiers", "physics")
FAULT_BINS = 64
FAULT_AXES = {"offset": Axis(-0.25, 0.25, FAULT_BINS, scale=0.005), "gain": Axis(-0.35, 0.35, FAULT_BINS),
              "drift": Axis(-0.25, 0.25, FAULT_BINS, scale=0.005), "position": Axis(-0.06, 0.06, FAULT_BINS, scale=0.002),
              "noisy": Axis(-3.0, 0.0, FAULT_BINS), "spikes": Axis(0.0, 1.0, FAULT_BINS), "lag": Axis(-1.5, 0.7, FAULT_BINS),
              "step": Axis(-0.25, 0.25, FAULT_BINS, scale=0.005)}
SHARED_BINS = 128
SHARED_AXES = {"offset": Axis(-0.25, 0.25, SHARED_BINS, scale=0.002), "gain": Axis(-0.3, 0.3, SHARED_BINS, scale=0.004),
               "drift": Axis(-0.25, 0.25, SHARED_BINS, scale=0.002), "clock": Axis(-0.5, 0.5, SHARED_BINS),
               "censor": Axis(-3.5, -0.5, SHARED_BINS)}
MULTIPLIER = Axis(-3.5, 0.5, 80)
EXTRA = ("joint", "fault", "fault_size", "present", "shared", "shared_size", "tier", "multiplier", "law")
SMOOTHING = 0.75
JUMP_WEIGHT = 4.0
INPUTS = ("embed.0.weight", "context.0.weight", "fact_embed.0.weight")
OCTAVES = 14
CLASS_ROWS = ("law.2.weight", "law.2.bias")
STREAMS = ("embed.2", "context.2", "query.2", "fact_in", "fact_query")
LOGIT_LIMIT = 50.0
FLEX_TILES = dict(BLOCK_M=64, BLOCK_N=32, BLOCK_M1=16, BLOCK_N1=32, BLOCK_M2=32, BLOCK_N2=16, num_warps=2, num_stages=1)
SPARSE_BLOCK = (64, 32)
# Workaround: hipBLASLt reads past the end of GEMM operands with unaligned rows and faults at a page boundary.
PACK_ALIGN = 128
_LO, _HI = TRAIN.p[0]
CHOICES = {"count": MAX_JUMPS + 1, "break": BREAKS[1] - BREAKS[0] + 1, "kind": 3}
SLOT_AXES = {"level": Axis(_LO, _HI, 256), "end": Axis(_LO, _HI, 256), "amplitude": Axis(0.3, 2.0, 64),
             "frequency": Axis(*TRAIN.waves, 64), "phase": Axis(0.0, 2 * math.pi, 64), "h": AXES["h"], "t": AXES["t"]}
SLOTS = (("count", 0), *(("break", 1 + i) for i in range(MAX_JUMPS)),
         *((name, j) for j in range(MAX_JUMPS + 1) for name in PIECE), ("h", None), ("t", None))
KIND_USES = {"level": (0, 1, 2), "end": (1,), "amplitude": (2,), "frequency": (2,), "phase": (2,)}


def includes(head: str, level: str) -> bool:
    """Return whether the outputs of head contain those of level."""
    return HEADS.index(head) >= HEADS.index(level)


def slot_values(theta: torch.Tensor, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Append log10 h over the scale and log10 t to field parameters; slot positions equal parameter indices."""
    return torch.cat([theta, h[:, None], t[:, None]], 1)


def slot_used(values: torch.Tensor) -> torch.Tensor:
    """Mark the slots that a row's jump count and piece kinds use; rows without a jump count use none."""
    count = values[:, 0]
    valid = torch.isfinite(count)
    used = []
    for position, (name, _) in enumerate(SLOTS):
        if name in ("count", "h", "t"):
            used.append(valid)
        elif name == "break":
            used.append(valid & (position - 1 < count))
        else:
            piece = (position - 1 - MAX_JUMPS) // len(PIECE)
            alive = valid & (piece <= count)
            kind = values[:, 1 + MAX_JUMPS + len(PIECE) * piece]
            used.append(alive if name == "kind" else alive & torch.stack([kind == k for k in KIND_USES[name]]).any(0))
    return torch.stack(used, 1)


def break_choices(values: torch.Tensor, position: int) -> torch.Tensor:
    """Return the break cells allowed at a break slot given the jump count and the earlier breaks, shape (B, cells)."""
    low, high = BREAKS
    gap = int(round(GAP * CELLS))
    cell = torch.arange(low, high + 1, device=values.device)
    i = position - 1
    count = values[:, 0].nan_to_num(0)
    previous = values[:, position - 1].nan_to_num(low - gap) if i else torch.full_like(count, low - gap)
    later = (count - 1 - i).clamp(min=0)
    return (cell[None] >= previous[:, None] + gap) & (cell[None] <= high - gap * later[:, None])


def padding(mask: torch.Tensor, queries: int, flex: bool) -> torch.Tensor | BlockMask:
    """Return the key mask over the context token and the samples; a flex block mask when compiled on a GPU."""
    if flex and torch.compiler.is_compiling() and mask.is_cuda:
        # Workaround: inductor fails to lower a block mask that reads a tensor computed inside the graph.
        keep = lambda b, h, i, j: (j == 0) | mask[b, (j - 1).clamp(min=0)]
        # Workaround: inductor fails to lower finer sparse blocks when query and key counts differ.
        size = {"BLOCK_SIZE": SPARSE_BLOCK} if queries == mask.shape[1] + 1 else {}
        return create_block_mask(keep, mask.shape[0], None, queries, mask.shape[1] + 1, device=mask.device, **size)
    return torch.cat([torch.ones_like(mask[:, :1]), mask], 1)


def packing(mask: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return each packed position's token, each token's position and each position's row."""
    keep = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
    last = -(-(capacity + 1) // PACK_ALIGN) * PACK_ALIGN - 1
    position = torch.arange(last + 1, device=mask.device)
    before = keep.flatten().long().cumsum(0)
    source = torch.searchsorted(before, position + 1).clamp(max=before.shape[0] - 1)
    slot = torch.where(keep.flatten(), before - 1, last).clamp(max=last).view_as(keep)
    doc = torch.searchsorted(keep.sum(1).cumsum(0), position, right=True)
    return source, slot, doc


def documents(doc: torch.Tensor, flex: bool) -> torch.Tensor | BlockMask:
    """Return a packed-sequence mask in which tokens attend only within their own row."""
    if flex and torch.compiler.is_compiling() and doc.is_cuda:
        same = lambda b, h, i, j: doc[i] == doc[j]
        return create_block_mask(same, None, None, doc.shape[0], doc.shape[0], device=doc.device,
                                 BLOCK_SIZE=SPARSE_BLOCK)
    return (doc[:, None] == doc[None, :])[None, None]


def deviations(x: torch.Tensor, v: torch.Tensor, mask: torch.Tensor,
               reading: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return asinh deviations from neighbours in each reading over its median, and a pooled median."""
    n = v.shape[1]
    if n < 3:
        return torch.zeros_like(v), torch.ones_like(v[:, 0])
    group = torch.zeros_like(mask, dtype=torch.long) if reading is None else reading
    key = torch.where(mask, x + 2 * group, math.inf)
    by_value = v.argsort(dim=1, stable=True)
    order = by_value.gather(1, key.gather(1, by_value).argsort(dim=1, stable=True))
    xs, vs, gs, ms = (t.gather(1, order) for t in (x, v, group, mask))
    left, right = xs[:, 1:-1] - xs[:, :-2], xs[:, 2:] - xs[:, 1:-1]
    span = left + right
    a = torch.where(span > 0, right / span.clamp_min(1e-12), 0.5)
    b = 1 - a
    e = (a * vs[:, :-2] + b * vs[:, 2:] - vs[:, 1:-1]) * torch.rsqrt(1 + a * a + b * b)
    centre = gs[:, 1:-1]
    inner = ms[:, :-2] & ms[:, 2:] & (gs[:, :-2] == centre) & (gs[:, 2:] == centre)
    slot = torch.where(inner, centre, n)
    size = torch.zeros((v.shape[0], n + 1), device=v.device, dtype=torch.long).scatter_add(1, slot, inner.long())[:, :n]
    magnitude = e.abs().masked_fill(~inner, math.inf)
    first = magnitude.argsort(dim=1, stable=True)
    ranked = magnitude.gather(1, first.gather(1, slot.gather(1, first).argsort(dim=1, stable=True)))
    middle = (size.cumsum(1) - size + (size - 1).clamp_min(0) // 2).clamp(max=n - 3)
    medians = (1.4826 * ranked.gather(1, middle)).clamp(1e-7, 10.0)
    shape = F.pad(torch.where(inner, torch.asinh(e / medians.gather(1, centre.clamp(max=n - 1))), 0.0), (1, 1))
    used = size > 0
    pooled = 10 ** ((torch.log10(medians) * used).sum(1) / used.sum(1).clamp_min(1))
    median = torch.where(used.sum(1) > 1, pooled, medians[:, 0])
    return torch.zeros_like(v).scatter(1, order, shape), median


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, keep: torch.Tensor | BlockMask | None, causal: bool = False):
    if keep is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    if isinstance(keep, BlockMask):
        return flex_attention(q, k, v, block_mask=keep, kernel_options=FLEX_TILES)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep if keep.dim() == 4 else keep[:, None, None, :])


class Product(torch.autograd.Function):
    """x @ w.T whose weight gradient takes the faster GEMM layout for wide inputs."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return x @ w.t()

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        wide = w.shape[1] > w.shape[0]
        dx = None
        if ctx.needs_input_grad[0]:
            # Workaround: hipBLASLt picks a slow kernel for g @ w of a wide w at 3,585-4,096 rows.
            dx = (w.t() @ g.t()).t() if wide and 3584 < g.shape[0] <= 4096 else g @ w
        return dx, (x.t() @ g).t().contiguous() if wide else g.t() @ x


def linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
    """Return F.linear; compiled on a GPU, the bias joins the next fused kernel."""
    if not (x.is_cuda and torch.compiler.is_compiling()):
        return F.linear(x, w, b)
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        x, w, b = x.to(dtype), w.to(dtype), None if b is None else b.to(dtype)
    y = Product.apply(x.flatten(0, -2), w).unflatten(0, x.shape[:-1])
    return y if b is None else y + b


class Linear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class HeadNorm(nn.Module):
    """RMS normalization over each head's channels with a gain per head and channel."""

    def __init__(self, heads: int, size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(heads, size))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(t, (t.shape[-1],)) * self.weight.to(t.dtype)[:, None, :]

    def bound(self) -> None:
        """Clamp the gains so that no query-key logit exceeds LOGIT_LIMIT."""
        cap = math.sqrt(LOGIT_LIMIT / math.sqrt(self.weight.shape[1]))
        self.weight.data.clamp_(-cap, cap)


class Attention(nn.Module):
    """Multi-head attention with the parameter names of nn.MultiheadAttention."""

    def __init__(self, width: int, heads: int, normed: bool = False):
        super().__init__()
        self.heads = heads
        self.in_proj_weight = nn.Parameter(nn.init.xavier_uniform_(torch.empty(3 * width, width)))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * width))
        self.out_proj = Linear(width, width)
        nn.init.zeros_(self.out_proj.bias)
        self.q_norm = HeadNorm(heads, width // heads) if normed else None
        self.k_norm = HeadNorm(heads, width // heads) if normed else None

    def project(self, x: torch.Tensor, memory: torch.Tensor | None = None) -> tuple:
        """Return queries, keys and values per head; queries and keys normalized when the layer normalizes."""
        width = x.shape[-1]
        if memory is None:
            q, k, v = linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, -1)
        else:
            q = linear(x, self.in_proj_weight[:width], self.in_proj_bias[:width])
            k, v = linear(memory, self.in_proj_weight[width:], self.in_proj_bias[width:]).chunk(2, -1)
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        q, k, v = split(q), split(k), split(v)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        return q, k, v

    def forward(self, x: torch.Tensor, memory: torch.Tensor | None = None, keep: torch.Tensor | None = None,
                causal: bool = False):
        q, k, v = self.project(x, memory)
        return self.out_proj(attend(q, k, v, keep, causal).transpose(1, 2).flatten(2))


class Block(nn.Module):
    """Pre-norm transformer layer with the parameter names and order of nn.TransformerEncoderLayer or DecoderLayer."""

    def __init__(self, width: int, heads: int, cross: bool = False, causal: bool = False, normed: bool = False):
        super().__init__()
        self.causal = causal
        self.self_attn = Attention(width, heads, normed)
        if cross:
            self.multihead_attn = Attention(width, heads, normed)
        self.linear1, self.linear2 = Linear(width, 4 * width), Linear(4 * width, width)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        if cross:
            self.norm3 = nn.LayerNorm(width)

    def forward(self, x, keep=None, memory=None, memory_keep=None):
        x = x + self.self_attn(self.norm1(x), keep=keep, causal=self.causal)
        if memory is not None:
            x = x + self.multihead_attn(self.norm2(x), memory, memory_keep)
        last = self.norm3 if memory is not None else self.norm2
        return x + self.linear2(F.gelu(self.linear1(last(x))))


class Stack(nn.Module):
    def __init__(self, width: int, heads: int, depth: int, cross: bool = False, causal: bool = False, normed: bool = False):
        super().__init__()
        self.layers = nn.ModuleList(Block(width, heads, cross, causal, normed) for _ in range(depth))


def mlp(width: int, out: int, norm: bool = False) -> nn.Sequential:
    return nn.Sequential(*([nn.LayerNorm(width)] if norm else []), Linear(width, width), nn.GELU(), Linear(width, out))


class Joint(nn.Module):
    """Causal decoder over the slots of the prior's parameters, h and t, cross-attending to the sample tokens."""

    def __init__(self, width: int, heads: int, depth: int, freqs: int, normed: bool = False):
        super().__init__()
        self.register_buffer("freqs", math.pi * torch.arange(1, freqs + 1, dtype=torch.float32))
        self.slot = nn.Parameter(torch.randn(len(SLOTS), width) * 0.02)
        self.start = nn.Parameter(torch.zeros(width))
        self.none = nn.Parameter(torch.zeros(width))
        self.choice = nn.ModuleDict({name: nn.Embedding(n, width) for name, n in CHOICES.items()})
        self.value = nn.ModuleDict({name: Linear(1 + 2 * freqs, width) for name in SLOT_AXES})
        self.decoder = Stack(width, heads, depth, cross=True, causal=True, normed=normed)
        self.heads = nn.ModuleDict({name: mlp(width, n, norm=True) for name, n in CHOICES.items()})
        self.heads.update({name: mlp(width, axis.bins, norm=True) for name, axis in SLOT_AXES.items()})
        names = [name for name, _ in SLOTS]
        self.groups = {name: [i for i, n in enumerate(names) if n == name] for name in dict.fromkeys(names)}
        order = [i for positions in self.groups.values() for i in positions]
        self.register_buffer("order", torch.tensor(order).argsort(), persistent=False)

    def embed(self, values: torch.Tensor, used: torch.Tensor) -> torch.Tensor:
        parts = []
        for name, positions in self.groups.items():
            v = values[:, positions].nan_to_num(0.0)
            if name in CHOICES:
                index = (v - (BREAKS[0] if name == "break" else 0)).clamp(0, CHOICES[name] - 1).long()
                parts.append(self.choice[name](index))
            else:
                axis = SLOT_AXES[name]
                unit = (axis.position(v.float()) / axis.bins)[..., None]
                angle = unit * self.freqs
                parts.append(self.value[name](torch.cat([unit, angle.sin(), angle.cos()], -1)))
        emb = torch.cat(parts, 1)[:, self.order]
        return torch.where(used[..., None], emb, self.none)

    def forward(self, memory: torch.Tensor, keep, values: torch.Tensor, used: torch.Tensor, flex: bool) -> dict:
        """Return the logits of every slot group given the earlier slots, teacher-forced from values."""
        previous = self.embed(values, used)
        start = self.start.expand(values.shape[0], 1, -1).to(previous.dtype)
        x = self.slot + torch.cat([start, previous[:, :-1]], 1)
        cross = padding(keep, x.shape[1], flex)
        for layer in self.decoder.layers:
            x = layer(x, memory=memory, memory_keep=cross)
        return {name: self.heads[name](x[:, positions]) for name, positions in self.groups.items()}


def slot_log_probs(logits: dict, values: torch.Tensor, smooth: bool) -> torch.Tensor:
    """Return the per-slot log probability or log density of values, or minus the smoothed cross-entropy, shape (B, slots)."""
    out = torch.zeros(values.shape, device=values.device, dtype=torch.float32)
    groups = {name: [i for i, (n, _) in enumerate(SLOTS) if n == name] for name, _ in SLOTS}
    for name, positions in groups.items():
        raw = logits[name].float()
        v = values[:, positions].float()
        if name in CHOICES:
            if name == "break":
                allowed = torch.stack([break_choices(values, p) for p in positions], 1)
                raw = raw.masked_fill(~allowed, -1e9)
            index = (v - (BREAKS[0] if name == "break" else 0)).nan_to_num(0).clamp(0, CHOICES[name] - 1).long()
            score = F.log_softmax(raw, -1).gather(-1, index[..., None])[..., 0]
        elif smooth:
            score = (soft_targets(v.nan_to_num(SLOT_AXES[name].lo), SLOT_AXES[name]) * F.log_softmax(raw, -1)).sum(-1)
        else:
            score = log_density(raw, SLOT_AXES[name], v.nan_to_num(SLOT_AXES[name].lo))
        out[:, positions] = score
    return out


class Network(nn.Module):
    """Transformer over samples with scalar, field, σ(x), noise-type and joint heads."""

    def __init__(self, width: int = 256, depth: int = 6, heads: int = 8, freqs: int = 16, decoder: int = 2,
                 head: str = "noise", normed: bool = True):
        super().__init__()
        self.head = head
        self.axes = LEGACY if head == "legacy" else AXES
        self.register_buffer("freqs", math.pi * torch.arange(1, freqs + 1, dtype=torch.float32))
        self.register_buffer("query_x", torch.tensor(QUERY_X, dtype=torch.float32))
        self.embed = nn.Sequential(Linear(8 + 4 * freqs, width), nn.GELU(), Linear(width, width))
        self.context = nn.Sequential(Linear(5 + FACT_COLUMNS, width), nn.GELU(), Linear(width, width))
        self.cls = nn.Parameter(torch.zeros(width))
        # Workaround: compiled flex attention yields wrong gradients with more than 8 heads on ROCm.
        self.flex = heads <= 8
        self.blocks = Stack(width, heads, depth, normed=normed)
        self.norm = nn.LayerNorm(width)
        self.heads = nn.ModuleDict({name: mlp(width, axis.bins) for name, axis in self.axes.items()})
        self.arrived = mlp(width, 1)
        self.query = nn.Sequential(Linear(1 + 2 * freqs, width), nn.GELU(), Linear(width, width))
        self.decoder = Stack(width, heads, decoder, cross=True, normed=normed)
        self.field = mlp(width, FIELD.bins + 1, norm=True)
        self.joint = Joint(width, heads, decoder, freqs, normed) if includes(head, "joint") else None
        self.sigma = mlp(width, SPREAD.bins, norm=True) if includes(head, "noise") else None
        self.kind = mlp(width, len(CLASSES)) if includes(head, "noise") else None
        self.fault = mlp(width, len(FAULT_CLASSES), norm=True) if includes(head, "faults") else None
        self.fault_size = mlp(width, len(SIZED) * FAULT_BINS, norm=True) if includes(head, "faults") else None
        self.present = mlp(width, len(CLASSES)) if includes(head, "errors") else None
        self.shared = mlp(width, len(SHARED)) if includes(head, "errors") else None
        self.shared_size = mlp(width, len(SHARED) * SHARED_BINS) if includes(head, "errors") else None
        self.quality = mlp(width, MULTIPLIER.bins + 1, norm=True) if includes(head, "tiers") else None
        self.law = mlp(width, len(PHYSICS)) if includes(head, "physics") else None
        self.register_buffer("octaves", math.pi * 2.0 ** torch.arange(OCTAVES, dtype=torch.float32), persistent=False)
        self.register_buffer("value_at", torch.tensor(VALUE_AT), persistent=False)
        self.fact_embed = nn.Sequential(Linear(FACT_COLUMNS + 2 * OCTAVES * len(VALUE_AT), width), nn.GELU(),
                                        Linear(width, width))
        self.fact_in, self.fact_out = Linear(width, width), Linear(width, width)
        self.fact_query = Linear(width, width)
        for layer in (self.fact_in, self.fact_out, self.fact_query):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @classmethod
    def load(cls, state: dict, device="cpu", key: str | None = None) -> "Network":
        """Build the network of a checkpoint with the weights it serves, or the weights under key."""
        config = state["config"]
        weights = state[key or state.get("serve") or ("ema" if state.get("ema") else "model")]
        net = cls(config["width"], config["depth"], config["heads"], decoder=config.get("decoder", 2),
                  head=config.get("head", "legacy"), normed=any(name.endswith("q_norm.weight") for name in weights))
        net.load_state_dict(net.padded(weights))
        return net.to(device).eval()

    @torch.no_grad()
    def bound(self) -> None:
        """Clamp every query and key gain to LOGIT_LIMIT."""
        for module in self.modules():
            if isinstance(module, HeadNorm):
                module.bound()

    def padded(self, weights: dict) -> dict:
        """Return weights with zero input columns, silent law rows and own values for missing modules."""
        own = self.state_dict()
        out = {name: F.pad(value, (0, own[name].shape[1] - value.shape[1])) if name in INPUTS else value
               for name, value in weights.items()}
        out |= {name: value for name, value in own.items() if name.startswith("fact_") and name not in out}
        for name in CLASS_ROWS:
            if name in out and name in own and out[name].shape[0] < own[name].shape[0]:
                fill = -30.0 if name.endswith("bias") else 0.0
                extra = torch.full((own[name].shape[0] - out[name].shape[0], *out[name].shape[1:]), fill,
                                   dtype=out[name].dtype, device=out[name].device)
                out[name] = torch.cat([out[name], extra])
        return out

    def features(self, x: torch.Tensor) -> torch.Tensor:
        angle = x[..., None] * self.freqs
        return torch.cat([x[..., None], angle.sin(), angle.cos()], -1)

    def fact_features(self, facts: torch.Tensor) -> torch.Tensor:
        """Return the fact columns with sine and cosine octaves of each stated value."""
        angle = facts[:, self.value_at + 1, None] * self.octaves
        waves = torch.cat([angle.sin(), angle.cos()], -1) * facts[:, self.value_at, None]
        return torch.cat([facts, waves.flatten(1)], -1)

    def told(self, facts: torch.Tensor | None, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the fact columns, zero when none are given, and their embedding."""
        facts = x.new_zeros((x.shape[0], FACT_COLUMNS)) if facts is None else facts.to(x.dtype)
        return facts, self.fact_embed(self.fact_features(facts))

    def encode(self, x: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor,
               time: torch.Tensor | None = None, pack: tuple | None = None,
               facts: torch.Tensor | None = None) -> torch.Tensor:
        """Return context and sample tokens; time holds data.TIME columns, facts data.fact_inputs columns."""
        if time is None:
            time = torch.zeros((*x.shape, 3), device=x.device, dtype=x.dtype)
        reading = time[..., 0].long()
        shape, median = deviations(x, v, mask, reading)
        later = (reading > 0) & mask
        on = later[..., None].to(x.dtype)
        label = time[..., 4:6] if time.shape[-1] >= len(TIME) else x.new_zeros((*x.shape, 2))
        tokens = self.embed(torch.cat([self.features(x), v[..., None], shape[..., None], on,
                                       on * time[..., 1:2] / 10, on * self.features(time[..., 2]), label], -1))
        size = mask.sum(1, keepdim=True) / 128
        level = torch.log10(scale)[:, None].clamp(-6, 3) / 3
        count = (torch.zeros_like(x).scatter_add(1, reading, mask.to(x.dtype)) > 0).sum(1, keepdim=True)
        span = torch.where(later, time[..., 1], -math.inf).amax(1, keepdim=True)
        span = torch.where(later.any(1, keepdim=True), span, 0.0)
        facts, told = self.told(facts, x)
        context = self.context(torch.cat([level, size, torch.log10(median)[:, None] / 3, (count - 1) / 15, span / 10,
                                          facts], -1)) + self.cls + self.fact_in(told)
        memory = torch.cat([context[:, None], tokens], 1)
        if pack is None:
            own = padding(mask, memory.shape[1], self.flex)
            for layer in self.blocks.layers:
                memory = layer(memory, own)
            memory = self.norm(memory)
        else:
            source, slot, doc = pack
            flat = memory.flatten(0, 1)[source][None]
            own = documents(doc, self.flex)
            for layer in self.blocks.layers:
                flat = layer(flat, own)
            memory = self.norm(flat[0])[slot]
        return torch.cat([memory[:, :1] + self.fact_out(told)[:, None], memory[:, 1:]], 1)

    def forward(self, x: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor,
                slots: torch.Tensor | None = None, time: torch.Tensor | None = None, pack: tuple | None = None,
                facts: torch.Tensor | None = None) -> dict:
        memory = self.encode(x, v, mask, scale, time, pack, facts)
        z = memory[:, 0]
        out = {name: head(z) for name, head in self.heads.items()}
        out["arrived"] = self.arrived(z)[:, 0]
        told = self.fact_query(self.told(facts, x)[1])[:, None]
        field = self.query(self.features(self.query_x)).expand(x.shape[0], -1, -1) + told
        cross = padding(mask, field.shape[1], self.flex)
        for layer in self.decoder.layers:
            field = layer(field, memory=memory, memory_keep=cross)
        if self.sigma is not None:
            out["sigma"], out["kind"] = self.sigma(field), self.kind(z)
        field = self.field(field)
        out["field"], out["jumps"] = field[..., :-1], field[..., -1]
        if self.fault is not None:
            pooled = sensors(memory[:, 1:], mask, time)
            out["fault"] = self.fault(pooled)
            out["fault_size"] = self.fault_size(pooled).unflatten(-1, (len(SIZED), FAULT_BINS))
            if self.quality is not None:
                quality = self.quality(pooled)
                out["tier"], out["multiplier"] = quality[..., -1], quality[..., :-1]
        if self.present is not None:
            out["present"], out["shared"] = self.present(z), self.shared(z)
            out["shared_size"] = self.shared_size(z).unflatten(-1, (len(SHARED), SHARED_BINS))
        if self.law is not None:
            out["law"] = self.law(z)
        if self.joint is not None and slots is not None:
            out["joint"] = self.joint(memory, mask, slots, slot_used(slots), self.flex)
        return out

    def losses(self, out: dict, targets: dict) -> dict:
        """Return the cross-entropy of every head; p-Laplacian targets count only for p-Laplacian rows."""
        parts = {}
        plap = targets["law"] < 0.5 if "law" in targets else torch.ones_like(targets["t"], dtype=torch.bool)
        for name, axis in self.axes.items():
            y = targets[name]
            parts[name] = cross_entropy(out[name], y, axis, torch.isfinite(y) & plap)
        parts["field"] = cross_entropy(out["field"], targets["field"], FIELD, plap[:, None].expand_as(targets["field"]))
        parts["jumps"] = JUMP_WEIGHT * masked_bce(out["jumps"], targets["jumps"], plap[:, None])
        parts["arrived"] = masked_bce(out["arrived"], targets["arrived"], plap)
        if "law" in out:
            law = torch.tensor(LAW_CLASS, device=out["law"].device)[targets["law"].long()]
            parts["law"] = F.cross_entropy(out["law"].float(), law, ignore_index=-100)
        if "sigma" in out:
            parts["sigma"] = cross_entropy(out["sigma"], targets["sigma"], SPREAD)
            parts["kind"] = F.cross_entropy(out["kind"].float(), targets["kind"].long())
        if "fault" in out and "fault" in targets:
            parts["fault"], parts["fault_size"] = fault_losses(out, targets)
        if "present" in out and "present" in targets:
            parts["present"] = F.binary_cross_entropy_with_logits(out["present"].float(), targets["present"])
            parts["shared"], parts["shared_size"] = shared_losses(out, targets)
        if "tier" in out and "tier" in targets:
            parts["tier"], parts["multiplier"] = quality_losses(out, targets)
        if "joint" in out:
            values = slot_values(targets["theta"], targets["h"], targets["t"])
            used = slot_used(values)
            rows = used[:, 0] & plap
            score = torch.where(used, slot_log_probs(out["joint"], values, smooth=True), 0.0).sum(1)
            parts["joint"] = -torch.where(rows, score, 0.0).sum() / rows.sum().clamp_min(1)
        return parts

    @torch.no_grad()
    def sample(self, memory: torch.Tensor, mask: torch.Tensor, count: int, gen: torch.Generator | None = None,
               jumps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw count joint samples per row; return slot values (B, count, slots) and their log densities, given jumps if set."""
        memory, mask = memory.repeat_interleave(count, 0), mask.repeat_interleave(count, 0)
        values = torch.full((memory.shape[0], len(SLOTS)), torch.nan, device=memory.device)
        for position, (name, _) in enumerate(SLOTS):
            if position == 0 and jumps is not None:
                values[:, 0] = jumps
                continue
            used = slot_used(values)
            logits = self.joint(memory, mask, values, used, False)[name]
            raw = logits[:, self.joint.groups[name].index(position)].float()
            if name == "break":
                raw = raw.masked_fill(~break_choices(values, position), -1e9)
            pick = torch.multinomial(F.softmax(raw, -1), 1, generator=gen)[:, 0]
            if name in CHOICES:
                value = pick.float() + (BREAKS[0] if name == "break" else 0)
            else:
                axis = SLOT_AXES[name]
                inside = torch.rand(pick.shape, generator=gen, device=pick.device)
                value = axis.unwarp(axis.span[0] + (pick + inside) * axis.width)
            values[:, position] = value if position == 0 else torch.where(used[:, position], value, torch.nan)
        log_q = self.log_q(memory, mask, values, conditional=jumps is not None)
        return values.unflatten(0, (-1, count)), log_q.unflatten(0, (-1, count))

    def log_q(self, memory: torch.Tensor, mask: torch.Tensor, values: torch.Tensor, conditional: bool = False) -> torch.Tensor:
        """Return the joint log density of slot values (B, slots), or the density given the jump count."""
        used = slot_used(values)
        logits = self.joint(memory, mask, values, used, False)
        score = torch.where(used, slot_log_probs(logits, values, smooth=False), 0.0)
        return score[:, int(conditional):].sum(1)


def law_classes(weights: dict) -> int | None:
    """Return the number of law classes of a checkpoint's weights, or None without the law output."""
    return weights[CLASS_ROWS[1]].shape[0] if CLASS_ROWS[1] in weights else None


def masked_bce(logits: torch.Tensor, y: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Mean binary cross-entropy over the entries marked in keep."""
    keep = keep.expand_as(y)
    ce = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
    return torch.where(keep, ce, 0.0).sum() / keep.sum().clamp_min(1)


def sensors(tokens: torch.Tensor, mask: torch.Tensor, time: torch.Tensor | None) -> torch.Tensor:
    """Return the mean token of each sensor in its sensor slot, shape (B, N, width)."""
    if time is None:
        sensor = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    else:
        sensor = time[..., 3].long().clamp(0, mask.shape[1] - 1)
    weight = mask.to(tokens.dtype)
    total = torch.zeros_like(tokens).scatter_add(1, sensor[..., None].expand_as(tokens), tokens * weight[..., None])
    count = torch.zeros_like(weight).scatter_add(1, sensor, weight)
    return total / count.clamp_min(1)[..., None]


def fault_losses(out: dict, targets: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the per-row mean fault-class cross-entropy and the size cross-entropy of sized faults."""
    width = out["fault"].shape[1]
    label = targets["fault"][:, :width]
    valid = label >= 0
    ce = F.cross_entropy(out["fault"].float().flatten(0, 1), label.clamp_min(0).long().flatten(), reduction="none")
    ce = torch.where(valid, ce.view_as(label), 0.0)
    rows = valid.any(1)
    fault = torch.where(rows, ce.sum(1) / valid.sum(1).clamp_min(1), 0.0).sum() / rows.sum().clamp_min(1)
    if "fault_size" not in out:
        return fault, torch.zeros((), device=label.device)
    y = targets["fault_size"][:, :width]
    logits = F.log_softmax(out["fault_size"].float(), -1)
    size = torch.zeros((), device=y.device)
    sized = torch.zeros_like(valid)
    for k, name in enumerate(SIZED):
        own = valid & (label == FAULT_CLASSES.index(name)) & torch.isfinite(y)
        soft = soft_targets(torch.where(own, y, FAULT_AXES[name].lo), FAULT_AXES[name])
        size = size - torch.where(own, (soft * logits[:, :, k]).sum(-1), 0.0).sum()
        sized = sized | own
    return fault, size / sized.sum().clamp_min(1)


def shared_losses(out: dict, targets: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the shared-error presence cross-entropy and the size cross-entropy of present errors."""
    on = targets["shared"]
    presence = F.binary_cross_entropy_with_logits(out["shared"].float(), on)
    y = targets["shared_size"]
    logits = F.log_softmax(out["shared_size"].float(), -1)
    size, count = torch.zeros((), device=y.device), torch.zeros((), device=y.device)
    for k, name in enumerate(SHARED):
        own = (on[:, k] > 0.5) & torch.isfinite(y[:, k])
        soft = soft_targets(torch.where(own, y[:, k], SHARED_AXES[name].lo), SHARED_AXES[name])
        size = size - torch.where(own, (soft * logits[:, k]).sum(-1), 0.0).sum()
        count = count + own.sum()
    return presence, size / count.clamp_min(1)


def quality_losses(out: dict, targets: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the per-row mean tier cross-entropy and the noise-multiplier cross-entropy of tiered sensors."""
    width = out["tier"].shape[1]
    tier = targets["tier"][:, :width]
    valid = tier >= 0
    ce = F.binary_cross_entropy_with_logits(out["tier"].float(), tier.clamp_min(0), reduction="none")
    ce = torch.where(valid, ce, 0.0)
    rows = valid.any(1)
    loss = torch.where(rows, ce.sum(1) / valid.sum(1).clamp_min(1), 0.0).sum() / rows.sum().clamp_min(1)
    if "multiplier" not in out:
        return loss, torch.zeros((), device=tier.device)
    y = targets["multiplier"][:, :width]
    own = valid & torch.isfinite(y)
    size = cross_entropy(out["multiplier"], torch.where(own, y, MULTIPLIER.lo), MULTIPLIER, own)
    return loss, size


def growth(old: dict, new: dict) -> str | None:
    """Return why a network of config old cannot grow into config new without changing its outputs, or None."""
    head = old.get("head", "legacy")
    if (head == "legacy") != (new["head"] == "legacy"):
        return "legacy outputs use other bins and cannot be mixed with the current outputs"
    if new["depth"] < old["depth"]:
        return f"the depth can only grow from {old['depth']}"
    if new.get("decoder", 2) < old.get("decoder", 2):
        return f"the decoder can only grow from {old.get('decoder', 2)} layers"
    size = old["width"] // old["heads"]
    if new["heads"] != old["heads"]:
        if new["heads"] < old["heads"] or new["width"] != new["heads"] * size:
            return f"added heads keep {size} channels each, so the width must be {size} times the heads"
        return None
    if new["width"] % old["width"] or new["width"] < old["width"]:
        return f"the width can only grow by a whole factor of {old['width']} or by added heads of {size} channels"
    return None


def grown(state: dict, width: int, depth: int, head: str, key: str = "model", seed: int = 0,
          heads: int | None = None, decoder: int | None = None) -> dict:
    """Return weights under key widened and deepened with the same outputs, and with normalized attention."""
    old = Network.load(state, key=key)
    torch.manual_seed(seed)
    count = old.blocks.layers[0].self_attn.heads
    new = Network(width, depth, heads or count, decoder=decoder or len(old.decoder.layers), head=head)
    weights = added(old, new) if (heads or count) != count else duplicated(old, new, seed)
    layers = {"blocks": len(old.blocks.layers), "decoder": len(old.decoder.layers),
              "joint.decoder": len(old.joint.decoder.layers) if old.joint is not None else 0}
    for name, value in weights.items():
        found = re.match(r"(blocks|decoder|joint\.decoder)\.layers\.(\d+)\.(self_attn\.out_proj|multihead_attn\.out_proj"
                         r"|linear2)\.", name)
        if found and int(found[2]) >= layers[found[1]]:
            value.zero_()
    return weights


def placed(name: str, value: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return target with value at its old positions, and those positions per axis; q, k and v keep their thirds."""
    index = []
    for axis, (n, size) in enumerate(zip(value.shape, target.shape)):
        at = torch.arange(n, device=target.device)
        if name.endswith(("in_proj_weight", "in_proj_bias")) and axis == 0:
            at = at // (n // 3) * (size // 3) + at % (n // 3)
        index.append(at)
    out = target.clone()
    out[torch.meshgrid(*index, indexing="ij")] = value.to(out.dtype)
    return out, index


def added(old: Network, new: Network) -> dict:
    """Return old weights with added heads; added residual channels hold the mean of the old ones."""
    ratio = math.sqrt(old.norm.normalized_shape[0] / new.norm.normalized_shape[0])
    before, weights = old.state_dict(), new.state_dict()
    hidden = {f"{name}.{i}.weight" for name, module in new.named_modules() if isinstance(module, nn.Sequential)
              for i in range(1, len(module)) if isinstance(module[i - 1], nn.GELU)}
    norms = {name for name, module in new.named_modules() if isinstance(module, nn.LayerNorm)}
    fresh = lambda at, size: ~torch.isin(torch.arange(size), at)
    for name, target in weights.items():
        if name not in before:
            continue
        value, index = placed(name, before[name], target)
        module = name.rpartition(".")[0]
        if name in hidden or name.endswith(("out_proj.weight", "linear2.weight")):
            value[:, fresh(index[1], value.shape[1])] = 0.0
        if module in norms and name.endswith("weight"):
            value[index[0]] *= ratio
        if module in ("fact_out", "fact_embed.2"):
            value[fresh(index[0], value.shape[0])] = 0.0
        if (axis := streamed(name, module)) is not None:
            rows = value.movedim(axis, 0)
            rows[fresh(index[axis], rows.shape[0])] = rows[index[axis]].mean(0)
        weights[name] = value
    return weights


def streamed(name: str, module: str) -> int | None:
    """Return the axis along which a weight writes into a residual stream, or None."""
    if module in STREAMS or module.endswith(("out_proj", "linear2")) or module.startswith("joint.value."):
        return 0
    if name in ("cls", "joint.slot", "joint.start", "joint.none") or module.startswith("joint.choice."):
        return -1
    return None


def duplicated(old: Network, new: Network, seed: int) -> dict:
    """Return old weights in a network widened by a whole factor, each unit copied with a random outgoing split."""
    width, base = new.norm.normalized_shape[0], old.norm.normalized_shape[0]
    k = width // base
    per_head = base // old.blocks.layers[0].self_attn.heads
    gen = torch.Generator().manual_seed(seed)
    linear = {f"{name}.weight" for name, module in new.named_modules() if isinstance(module, nn.Linear)}

    def source(size: int, layout: str) -> torch.Tensor:
        index = torch.arange(size)
        if layout == "qkv":
            chunk, rest = index // (k * base), index % (k * base)
            return chunk * base + source(k * base, "head")[rest]
        if layout == "head":
            return index // (k * per_head) * per_head + index % (k * per_head) % per_head
        return index % (size // k)

    def layouts(name: str, dims: int) -> list[str]:
        if name.endswith("in_proj_weight"):
            return ["qkv", "block"]
        if name.endswith("in_proj_bias"):
            return ["qkv"]
        if name.endswith("out_proj.weight"):
            return ["block", "head"]
        return ["block"] * dims

    weights, before = new.state_dict(), old.state_dict()
    for name, target in weights.items():
        if name not in before:
            continue
        value = before[name].double()
        for axis, layout in enumerate(layouts(name, value.dim())):
            if target.shape[axis] != value.shape[axis]:
                value = value.index_select(axis, source(target.shape[axis], layout))
        if (name in linear or name.endswith("in_proj_weight")) and target.shape[1] != before[name].shape[1]:
            split = 1 / k + 0.1 / k * torch.randn(value.shape, generator=gen, dtype=torch.float64)
            columns = source(target.shape[1], layouts(name, 2)[1])
            mean = torch.zeros(value.shape[0], before[name].shape[1], dtype=torch.float64).index_add_(1, columns, split) / k
            value = value * (split - mean.index_select(1, columns) + 1 / k)
        if name.endswith(("in_proj_weight", "in_proj_bias")) and k > 1:
            value[:target.shape[0] // 3] /= math.sqrt(k)
        if name.endswith("q_norm.weight"):
            value /= math.sqrt(k)
        weights[name] = value.to(target.dtype)
    return weights


def soft_targets(y: torch.Tensor, axis: Axis) -> torch.Tensor:
    """Spread each target over its bins with a Gaussian of 0.75 bin widths."""
    edges = torch.arange(axis.bins + 1, device=y.device)
    cdf = torch.special.ndtr((edges - axis.position(y)[..., None]) / SMOOTHING)
    mass = cdf[..., 1:] - cdf[..., :-1]
    return mass / mass.sum(-1, keepdim=True).clamp_min(1e-12)


def cross_entropy(logits: torch.Tensor, y: torch.Tensor, axis: Axis, keep: torch.Tensor | None = None):
    """Mean cross-entropy against soft targets, over the rows marked in keep."""
    if keep is None:
        return -(soft_targets(y, axis) * F.log_softmax(logits.float(), -1)).sum(-1).mean()
    y = torch.where(keep, y, axis.lo)
    ce = -(soft_targets(y, axis) * F.log_softmax(logits.float(), -1)).sum(-1)
    return torch.where(keep, ce, 0.0).sum() / keep.sum().clamp_min(1)


def log_density(logits: torch.Tensor, axis: Axis, y: torch.Tensor) -> torch.Tensor:
    """Return the log density of y under a histogram head, uniform within each bin of the warped axis."""
    position = axis.position(y)
    index = position.floor().clamp(0, axis.bins - 1).long()
    mass = F.log_softmax(logits.float(), -1).gather(-1, index[..., None])[..., 0]
    jacobian = -0.5 * torch.log(axis.scale ** 2 + y.clamp(axis.lo, axis.hi) ** 2) if axis.scale else 0.0
    inside = (y >= axis.lo) & (y <= axis.hi)
    return torch.where(inside, mass - math.log(axis.width) + jacobian, -torch.inf)


def cdf(logits: torch.Tensor, axis: Axis, y: torch.Tensor) -> torch.Tensor:
    """Return the predicted probability below y, linear within bins of the warped axis."""
    probs = F.softmax(logits.float(), -1)
    position = axis.position(y)
    index = position.floor().clamp(0, axis.bins - 1).long()
    below = probs.cumsum(-1) - probs
    return (below.gather(-1, index[..., None]) + probs.gather(-1, index[..., None]) * (position - index)[..., None])[..., 0].clamp(0, 1)


def quantiles(logits: torch.Tensor, axis: Axis, levels=(0.05, 0.5, 0.95)) -> torch.Tensor:
    """Return the quantiles of histogram heads, shape (..., len(levels))."""
    bins = axis.bins
    shape = logits.shape[:-1]
    probs = F.softmax(logits.float().reshape(-1, bins), -1)
    cum = probs.cumsum(-1)
    q = torch.tensor(levels, device=logits.device).expand(cum.shape[0], -1).contiguous()
    index = torch.searchsorted(cum, q).clamp(max=bins - 1)
    before = torch.where(index > 0, cum.gather(1, (index - 1).clamp(min=0)), 0.0)
    inside = ((q - before) / probs.gather(1, index).clamp_min(1e-12)).clamp(0, 1)
    return axis.unwarp(axis.span[0] + (index + inside) * axis.width).reshape(*shape, len(levels))
