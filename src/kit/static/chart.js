import { icon } from "./icons.js";
import { css, fmt, h } from "./ui.js";

const PAD = { l: 52, r: 12, t: 24, b: 24 };
const SPREAD = 0.05;
const BANDS = 3;
let palette = null;

export function colors() {
	if (palette) return palette;
	palette = { grid: css("--grid"), axis: css("--axis"), muted: css("--muted"), ink: css("--ink"), ink2: css("--ink-2"), surface: css("--surface"),
		sunken: css("--sunken"), accent: css("--accent"), warn: css("--warn"), font: css("--sans") };
	for (let i = 1; i <= 10; i++) palette["s" + i] = css("--s" + i);
	return palette;
}

function color(p, name) {
	if (p[name]) return p[name];
	if (name.startsWith("--")) return (p[name] = css(name));
	const token = css("--" + name);
	return (p[name] = token || name);
}

const charts = new Set();
const spans = new Map();

export function setSpan(span, x) {
	spans.set(x, span);
	for (const c of charts) if (c.x === x) c.setSpan(span);
}
const queue = new Set();
const BUDGET = 4;
let scheduled = false;

function pump() {
	scheduled = false;
	const start = performance.now();
	for (const c of queue) {
		queue.delete(c);
		c._draw();
		c._overlay();
		if (performance.now() - start > BUDGET) break;
	}
	if (queue.size) schedule();
}

function schedule() {
	if (!scheduled) { scheduled = true; requestAnimationFrame(pump); }
}

function refreshTheme() {
	palette = null;
	for (const c of charts) c.dirty();
}

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", refreshTheme);
new MutationObserver(refreshTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

export function nice(lo, hi, count) {
	const span = hi - lo;
	if (!(span > 0) || !Number.isFinite(span)) return [lo];
	const raw = span / count, mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
	const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
	const out = [];
	for (let v = Math.ceil(lo / step) * step, k = 0; v <= hi + step * 1e-9 && k < 64; v += step, k++) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
	return out;
}

export function label(v, step) {
	const a = Math.abs(v);
	if (v === 0) return "0";
	if (step && (a < 1e4 || step * 1000 < a) && step >= 1e-6) return v.toFixed(Math.max(0, Math.min(8, -Math.floor(Math.log10(step) + 1e-9))));
	if (a >= 1e4) return fmt.si(v, 3);
	if (a < 1e-3) return v.toExponential(1).replace(".0e", "e");
	return +v.toPrecision(4) + "";
}

export function wilson(score, games, z = 1.96) {
	if (score == null || !Number.isFinite(+score) || !(games > 0)) return [null, null];
	const z2 = z * z, mid = (score + z2 / (2 * games)) / (1 + z2 / games);
	const half = z * Math.sqrt(Math.max(score * (1 - score), 0) / games + z2 / (4 * games * games)) / (1 + z2 / games);
	return [mid - half, mid + half];
}

function exact(v) {
	return Number.isInteger(v) && Math.abs(v) < 1e7 ? v.toLocaleString("en-US") : label(v);
}

function logTicks(lo, hi) {
	const out = [];
	if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi - lo > 300) return out;
	if (hi - lo < 0.5) return nice(10 ** lo, 10 ** hi, 4).filter(v => v > 0).map(v => Math.log10(v));
	const span = hi - lo;
	const mult = span < 1.2 ? [1, 2, 5] : span < 2.5 ? [1, 3] : [1];
	for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) for (const m of mult) {
		const v = Math.log10(m) + e;
		if (v >= lo - 1e-9 && v <= hi + 1e-9) out.push(v);
	}
	return out;
}

function lower(xs, n, x) {
	let lo = 0, hi = n;
	while (lo < hi) { const mid = (lo + hi) >> 1; if (xs[mid] < x) lo = mid + 1; else hi = mid; }
	return lo;
}

function blur(a, r) {
	const n = a.length, pre = new Float64Array(n + 1), out = new Float64Array(n);
	for (let pass = 0; pass < 3; pass++) {
		for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + a[i];
		for (let i = 0; i < n; i++) out[i] = pre[Math.min(n, i + r + 1)] - pre[Math.max(0, i - r)];
		a.set(out);
	}
	return a;
}

function grow(a, cap) {
	const b = new Float64Array(cap).fill(NaN);
	b.set(a);
	return b;
}

export class Chart {
	constructor(parent, { series = [], x = "step", xName = null, height = 260, log = false, smooth = 0, xFormat = label, yFormat = fmt.num, yMin = null, yMax = null, robust = 0, legend = true, filter = null, refs = [], marks = [] } = {}) {
		this.filter = filter;
		this.refs = refs;
		this.marks = marks;
		this.x = x;
		this.span = spans.get(x) ?? 1;
		this.xName = xName;
		this.robust = robust;
		this.log = log;
		this.smoothing = smooth;
		this.xFormat = xFormat;
		this.yFormat = yFormat;
		this.yMin = yMin;
		this.yMax = yMax;
		this.view = null;
		this.hover = null;
		this.drag = null;
		this.el = h("div", { class: "chart", style: { height: `calc(${height}px * var(--chart-scale, 1))` } });
		this.base = this.el.appendChild(h("canvas"));
		this.over = this.el.appendChild(h("canvas"));
		this.legend = this.el.appendChild(h("div", { class: "legend" + (legend ? "" : " hidden") }));
		this.resetBtn = this.el.appendChild(h("button", { class: "btn quiet small icon reset", title: "Reset zoom", "aria-label": "Reset zoom", hidden: true, onclick: () => this._setView(null) }, icon("zoom-reset", 14)));
		this.w = 0; this.hgt = height;
		this.hidden = false;
		this._hoverRaf = 0;
		this.setSeries(series);
		parent.append(this.el);
		this._ro = new ResizeObserver(([e]) => {
			const r = e.contentRect;
			this.hidden = !r.width;
			if (this.hidden) return;
			this.w = r.width; this.hgt = r.height;
			const dpr = devicePixelRatio || 1;
			for (const c of [this.base, this.over]) { c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr); }
			this.dirty();
		});
		this._ro.observe(this.el);
		this.over.addEventListener("pointermove", e => this._move(e));
		this.over.addEventListener("pointerleave", () => { this.hover = null; this._overlay(); });
		this.over.addEventListener("pointerdown", e => { if (e.button === 0) { this.drag = { x0: e.offsetX, x1: e.offsetX }; this.over.setPointerCapture(e.pointerId); } });
		this.over.addEventListener("pointerup", () => this._zoom());
		this.over.addEventListener("dblclick", () => this._setView(null));
		this.over.style.cursor = "crosshair";
		charts.add(this);
	}

	setSeries(series) {
		const was = new Map((this.series || []).map(s => [s.key, s.on]));
		this.series = series.map((s, i) => ({ key: s.key, label: s.label || s.key, color: s.color || `s${(i % 8) + 1}`, on: was.get(s.key) ?? s.on !== false, get: s.get,
			exact: s.smooth === false || !!s.whisk, dots: !!s.dots || !!s.whisk, band: s.band || null, whisk: s.whisk || null }));
		this.legend.replaceChildren();
		this.values = this.series.map(s => {
			const b = h("b");
			s.span = h("span", { class: s.on ? null : "off", onclick: () => this.show(s.key, !s.on) }, h("i"), s.label + " ", b);
			this.legend.append(s.span);
			return b;
		});
		this.clear();
	}

	show(key, on) {
		for (const s of this.series) if (s.key === key) { s.on = on; s.span.classList.toggle("off", !on); }
		this.dirty();
	}

	setRefs(refs) {
		this.refs = refs || [];
		this.dirty();
	}

	setMarks(marks) {
		this.marks = marks || [];
		this.dirty();
	}

	destroy() {
		this._ro.disconnect();
		charts.delete(this);
		queue.delete(this);
		this.el.remove();
	}

	setSpan(span) {
		this.span = span;
		this.dirty();
	}

	setSmooth(v) {
		this.smoothing = v;
		this.dirty();
	}

	_setView(view) {
		this.view = view;
		this.resetBtn.hidden = !view;
		this.dirty();
	}

	clear() {
		this.n = 0;
		this.cap = 1024;
		this.view = null;
		this.resetBtn.hidden = true;
		this.filled = false;
		this.xs = new Float64Array(this.cap);
		for (const s of this.series) {
			s.ys = new Float64Array(this.cap).fill(NaN);
			s.cols = null;
			if (s.band || s.whisk) { s.lo = new Float64Array(this.cap).fill(NaN); s.hi = new Float64Array(this.cap).fill(NaN); }
		}
		this.dirty();
	}

	_grow() {
		this.cap *= 2;
		this.xs = grow(this.xs, this.cap);
		for (const s of this.series) { s.ys = grow(s.ys, this.cap); if (s.lo) { s.lo = grow(s.lo, this.cap); s.hi = grow(s.hi, this.cap); } }
	}

	push(rows) {
		const from = this.n;
		for (const row of rows) {
			if (this.filter && !this.filter(row)) continue;
			const x = row[this.x];
			if (x == null || !Number.isFinite(+x)) continue;
			if (this.n && +x < this.xs[this.n - 1]) continue;
			if (this.n === this.cap) this._grow();
			this.xs[this.n] = +x;
			for (const s of this.series) {
				const v = s.get ? s.get(row) : row[s.key];
				const y = v == null ? NaN : +v;
				s.ys[this.n] = y;
				if (Number.isFinite(y)) this.filled = true;
				const pair = s.band || s.whisk;
				if (pair) {
					const lo = row[pair[0]], hi = row[pair[1]];
					s.lo[this.n] = lo == null ? NaN : +lo;
					s.hi[this.n] = hi == null ? NaN : +hi;
				}
			}
			this.n++;
		}
		if (this.n !== from) this.dirty();
	}

	dirty() {
		if (this.hidden) return;
		queue.add(this);
		schedule();
	}

	_t(y) {
		return this.log ? (y > 0 ? Math.log10(y) : NaN) : y;
	}

	_smoothed(s) {
		return this.smoothing > 0 && !s.exact;
	}

	_columns(s, r, L, R) {
		const W = Math.max(1, Math.round(R - L) + 1), kx = (W - 1) / (r.x1 - r.x0);
		const cnt = new Float64Array(W), sum = new Float64Array(W), sq = new Float64Array(W), raw = new Uint8Array(W);
		let points = 0;
		for (let i = r.i0; i < r.i1; i++) {
			const x = this.xs[i], y = this._t(s.ys[i]);
			if (!Number.isFinite(y) || x < r.x0 || x > r.x1) continue;
			const c = Math.round((x - r.x0) * kx);
			cnt[c]++; sum[c] += y; sq[c] += y * y; raw[c] = 1; points++;
		}
		const radius = Math.round(W * SPREAD * this.smoothing * this.smoothing);
		if (radius >= 1) { blur(cnt, radius); blur(sum, radius); blur(sq, radius); }
		const mean = new Float64Array(W).fill(NaN), sd = new Float64Array(W).fill(NaN);
		for (let c = 0; c < W; c++) {
			if (!raw[c] || !(cnt[c] > 0)) continue;
			const m = sum[c] / cnt[c];
			mean[c] = m;
			sd[c] = Math.sqrt(Math.max(0, sq[c] / cnt[c] - m * m));
		}
		return { mean, sd, kx, W, points };
	}

	_range() {
		const n = this.n;
		if (!n || this.w < 80) return null;
		const from = typeof this.span === "object" ? this.span.from : null;
		const last = this.xs[n - 1], whole = !this.view && from == null && !(this.span < 1);
		const x0 = this.view ? this.view[0] : from != null ? Math.min(Math.max(from, this.xs[0]), last) : whole ? this.xs[0] : last - (last - this.xs[0]) * this.span;
		const x1raw = this.view ? this.view[1] : last;
		const x1 = x1raw > x0 ? x1raw : x0 + 1;
		const i0 = Math.max(0, lower(this.xs, n, x0) - 1), i1 = Math.min(n, lower(this.xs, n, x1) + 1);
		const r = { x0, x1, i0, i1 };
		const L = PAD.l, R = this.w - PAD.r;
		let lo = Infinity, hi = -Infinity;
		const take = t => { if (Number.isFinite(t)) { if (t < lo) lo = t; if (t > hi) hi = t; } };
		const cut = this.robust > 0 && whole ? x0 + (x1 - x0) * this.robust : -Infinity;
		for (const s of this.series) {
			s.cols = null;
			if (!s.on) continue;
			if (this._smoothed(s)) {
				s.cols = this._columns(s, r, L, R);
				const skip = this.robust > 0 && whole ? Math.floor(s.cols.W * this.robust) : 0;
				const sds = [];
				let a = Infinity, b = -Infinity;
				for (let c = skip; c < s.cols.W; c++) {
					const t = s.cols.mean[c];
					if (!Number.isFinite(t)) continue;
					if (t < a) a = t;
					if (t > b) b = t;
					sds.push(s.cols.sd[c]);
				}
				if (!sds.length) continue;
				sds.sort((u, v) => u - v);
				const sd = sds[sds.length >> 1];
				take(a - sd); take(b + sd);
				continue;
			}
			for (let i = i0; i < i1; i++) {
				if (this.xs[i] < cut) continue;
				take(this._t(s.ys[i]));
				if (s.lo) { take(this._t(s.lo[i])); take(this._t(s.hi[i])); }
			}
		}
		if (!Number.isFinite(lo)) { lo = this.log ? -1 : 0; hi = this.log ? 1 : 1; }
		for (const ref of this.refs) if (ref.range !== false) take(this._t(ref.y));
		if (this.yMin != null) lo = this._t(this.yMin);
		if (this.yMax != null) hi = this._t(this.yMax);
		if (hi - lo <= Math.max(Math.abs(hi), Math.abs(lo)) * 1e-3) { const d = Math.abs(lo) * 0.05 || 0.5; hi += d; lo -= d; }
		const pad = (hi - lo) * 0.06;
		if (this.yMin == null) lo -= pad;
		if (this.yMax == null) hi += pad;
		return { ...r, lo, hi };
	}

	_map(r) {
		const L = PAD.l, R = this.w - PAD.r, T = PAD.t, B = this.hgt - PAD.b;
		const kx = (R - L) / (r.x1 - r.x0), ky = (B - T) / (r.hi - r.lo);
		const ty = t => B - (t - r.lo) * ky;
		return { L, R, T, B, sx: x => L + (x - r.x0) * kx, ty, sy: y => ty(this._t(y)), ix: px => r.x0 + (px - L) / kx };
	}

	_draw() {
		const c = this.base.getContext("2d"), dpr = devicePixelRatio || 1, p = colors();
		c.setTransform(dpr, 0, 0, dpr, 0, 0);
		c.clearRect(0, 0, this.w, this.hgt);
		const r = this.r = this._range();
		if (!r) {
			this.m = null;
			c.fillStyle = p.muted; c.font = `12px ${p.font}`; c.textAlign = "center";
			c.fillText("No data yet", this.w / 2, this.hgt / 2);
			return;
		}
		const m = this.m = this._map(r);
		c.font = `11px ${p.font}`;
		c.lineWidth = 1;
		c.strokeStyle = p.grid;
		c.fillStyle = p.muted;
		c.textAlign = "right"; c.textBaseline = "middle";
		const count = Math.max(2, Math.floor((m.B - m.T) / 44));
		const yt = this.log ? logTicks(r.lo, r.hi) : nice(r.lo, r.hi, count);
		const ystep = !this.log && yt.length > 1 ? yt[1] - yt[0] : 0;
		c.beginPath();
		for (const v of yt) {
			const y = Math.round(m.ty(v)) + 0.5;
			if (y < m.T - 1 || y > m.B + 1) continue;
			c.moveTo(m.L, y); c.lineTo(m.R, y);
			c.fillText(this.log ? label(10 ** v) : label(v, ystep), m.L - 6, y);
		}
		c.stroke();
		c.textAlign = "center"; c.textBaseline = "top";
		const xt = nice(r.x0, r.x1, Math.max(2, Math.floor((m.R - m.L) / 90)));
		const xstep = xt.length > 1 ? xt[1] - xt[0] : 0;
		for (const v of xt) {
			const s = this.xFormat(v, xstep), half = c.measureText(s).width / 2;
			c.fillText(s, Math.min(this.w - 2 - half, Math.max(m.L + half, m.sx(v))), m.B + 6);
		}
		c.strokeStyle = p.axis;
		c.beginPath(); c.moveTo(m.L, m.B + 0.5); c.lineTo(m.R, m.B + 0.5); c.stroke();
		c.save();
		c.beginPath(); c.rect(m.L, m.T - 2, m.R - m.L, m.B - m.T + 4); c.clip();
		for (const ref of this.refs) {
			const t = this._t(ref.y);
			if (!Number.isFinite(t)) continue;
			const y = Math.round(m.ty(t)) + 0.5;
			c.strokeStyle = color(p, ref.color || "axis"); c.setLineDash([4, 4]); c.lineWidth = 1;
			c.beginPath(); c.moveTo(m.L, y); c.lineTo(m.R, y); c.stroke(); c.setLineDash([]);
			if (ref.label) { c.fillStyle = color(p, ref.color || "muted"); c.textAlign = "right"; c.textBaseline = "bottom"; c.fillText(ref.label, m.R - 2, y - 2); }
		}
		const bands = this.series.filter(s => s.on && s.cols).length <= BANDS;
		for (const s of this.series) {
			if (!s.on) continue;
			const col = color(p, s.color);
			if (s.cols) {
				if (bands) this._spread(c, m, s.cols, col);
				this._curve(c, m, s.cols, col);
				continue;
			}
			if (s.band) this._band(c, m, r, s, col);
			if (s.whisk) this._whisk(c, m, r, s, col);
			this._line(c, m, r, s.ys, col);
			if (s.dots) this._dots(c, m, r, s.ys, col);
		}
		c.restore();
		this._ticks(c, m, r, p);
		this.series.forEach((s, i) => { this.legend.children[i].firstChild.style.background = color(p, s.color); });
		if (!this.hover) this._legend(-1);
		this.cramped = this.legend.classList.contains("hidden") || this.legend.scrollWidth > this.legend.clientWidth + 1;
	}

	_ticks(c, m, r, p) {
		for (const mark of this.marks) {
			if (!(mark.x >= r.x0 && mark.x <= r.x1)) continue;
			const x = Math.round(m.sx(mark.x)) + 0.5;
			c.fillStyle = color(p, mark.color || "ink-2");
			c.globalAlpha = 0.8;
			c.beginPath(); c.moveTo(x - 4, m.T - 7); c.lineTo(x + 4, m.T - 7); c.lineTo(x, m.T - 1); c.closePath(); c.fill();
		}
		c.globalAlpha = 1;
	}

	_curve(c, m, cols, color) {
		c.strokeStyle = color; c.lineWidth = 1.75; c.lineJoin = "round";
		c.beginPath();
		let pen = false;
		for (let k = 0; k < cols.W; k++) {
			const t = cols.mean[k];
			if (!Number.isFinite(t)) continue;
			const x = m.L + k * (m.R - m.L) / Math.max(1, cols.W - 1), y = m.ty(t);
			if (pen) c.lineTo(x, y); else { c.moveTo(x, y); pen = true; }
		}
		c.stroke();
	}

	_spread(c, m, cols, color) {
		const top = [], bottom = [];
		const step = (m.R - m.L) / Math.max(1, cols.W - 1);
		for (let k = 0; k < cols.W; k++) {
			const t = cols.mean[k], d = cols.sd[k];
			if (!Number.isFinite(t) || !Number.isFinite(d)) continue;
			top.push([m.L + k * step, m.ty(t + d)]);
			bottom.push([m.L + k * step, m.ty(t - d)]);
		}
		if (top.length < 2) return;
		c.fillStyle = color; c.globalAlpha = 0.1;
		c.beginPath();
		top.forEach(([x, y], k) => k ? c.lineTo(x, y) : c.moveTo(x, y));
		for (let k = bottom.length - 1; k >= 0; k--) c.lineTo(bottom[k][0], bottom[k][1]);
		c.closePath(); c.fill();
		c.globalAlpha = 1;
	}

	_line(c, m, r, ys, color) {
		const xs = this.xs;
		c.strokeStyle = color; c.lineWidth = 1.6; c.lineJoin = "round";
		c.beginPath();
		let col = -1, first = 0, mn = 0, mx = 0, last = 0, pen = false;
		const flush = () => {
			if (col < 0) return;
			const x = col + 0.5;
			if (!pen) { c.moveTo(x, first); pen = true; } else c.lineTo(x, first);
			if (mn !== mx) { c.lineTo(x, mn); c.lineTo(x, mx); }
			c.lineTo(x, last);
		};
		for (let i = r.i0; i < r.i1; i++) {
			const t = this._t(ys[i]);
			if (!Number.isFinite(t)) continue;
			const px = Math.floor(m.sx(xs[i])), py = m.ty(t);
			if (px !== col) { flush(); col = px; first = mn = mx = last = py; }
			else { if (py < mn) mn = py; if (py > mx) mx = py; last = py; }
		}
		flush();
		c.stroke();
	}

	_band(c, m, r, s, color) {
		const top = [], bottom = [];
		let col = null, a = 0, b = 0;
		const flush = () => { if (col !== null) { top.push([col + 0.5, m.ty(b)]); bottom.push([col + 0.5, m.ty(a)]); } };
		for (let i = r.i0; i < r.i1; i++) {
			const lo = this._t(s.lo[i]), hi = this._t(s.hi[i]);
			if (!Number.isFinite(lo) || !Number.isFinite(hi)) continue;
			const px = Math.floor(m.sx(this.xs[i]));
			if (px !== col) { flush(); col = px; a = lo; b = hi; } else { if (lo < a) a = lo; if (hi > b) b = hi; }
		}
		flush();
		if (top.length < 2) return;
		c.fillStyle = color; c.globalAlpha = 0.14;
		c.beginPath();
		top.forEach(([x, y], k) => k ? c.lineTo(x, y) : c.moveTo(x, y));
		for (let k = bottom.length - 1; k >= 0; k--) c.lineTo(bottom[k][0], bottom[k][1]);
		c.closePath(); c.fill();
		c.globalAlpha = 1;
	}

	_whisk(c, m, r, s, color) {
		c.strokeStyle = color; c.lineWidth = 1; c.globalAlpha = 0.6;
		c.beginPath();
		let last = -6;
		for (let i = r.i0; i < r.i1; i++) {
			const lo = this._t(s.lo[i]), hi = this._t(s.hi[i]);
			if (!Number.isFinite(lo) || !Number.isFinite(hi)) continue;
			const px = Math.round(m.sx(this.xs[i])) + 0.5;
			if (px - last < 6) continue;
			last = px;
			c.moveTo(px, m.ty(lo)); c.lineTo(px, m.ty(hi));
			c.moveTo(px - 2.5, m.ty(lo)); c.lineTo(px + 2.5, m.ty(lo));
			c.moveTo(px - 2.5, m.ty(hi)); c.lineTo(px + 2.5, m.ty(hi));
		}
		c.stroke();
		c.globalAlpha = 1;
	}

	_dots(c, m, r, ys, color) {
		let points = 0;
		for (let i = r.i0; i < r.i1; i++) if (Number.isFinite(this._t(ys[i]))) points++;
		if (points > (m.R - m.L) / 7) return;
		c.fillStyle = color;
		for (let i = r.i0; i < r.i1; i++) {
			const t = this._t(ys[i]);
			if (!Number.isFinite(t)) continue;
			c.beginPath(); c.arc(m.sx(this.xs[i]), m.ty(t), 2.2, 0, 7); c.fill();
		}
	}

	_value(s, i) {
		if (s.cols && this.r) {
			const k = Math.round((this.xs[Math.min(i, this.n - 1)] - this.r.x0) * s.cols.kx);
			for (let d = 0; d < 6; d++) for (const j of [k - d, k + d]) {
				const t = s.cols.mean[j];
				if (j >= 0 && j < s.cols.W && Number.isFinite(t)) return this.log ? 10 ** t : t;
			}
			if (i < this.n - 1) return NaN;
		}
		for (let k = Math.min(i, this.n - 1); k >= 0 && k > i - 4096; k--) if (Number.isFinite(s.ys[k])) return s.ys[k];
		return NaN;
	}

	_latest(s) {
		if (s.cols) for (let k = s.cols.W - 1; k >= 0; k--) if (Number.isFinite(s.cols.mean[k])) return this.log ? 10 ** s.cols.mean[k] : s.cols.mean[k];
		return this._value(s, this.n - 1);
	}

	_legend(i) {
		this.series.forEach((s, k) => {
			const v = i < 0 ? this._latest(s) : this._value(s, i);
			const t = Number.isFinite(v) ? this.yFormat(v) : "–";
			if (this.values[k]._t !== t) { this.values[k]._t = t; this.values[k].textContent = t; }
		});
	}

	_move(e) {
		this.hover = { x: e.offsetX, y: e.offsetY };
		if (this.drag) this.drag.x1 = e.offsetX;
		if (this._hoverRaf) return;
		this._hoverRaf = requestAnimationFrame(() => { this._hoverRaf = 0; this._overlay(); });
	}

	_zoom() {
		const d = this.drag;
		this.drag = null;
		if (d && this.m && Math.abs(d.x1 - d.x0) > 6) {
			const a = this.m.ix(Math.min(d.x0, d.x1)), b = this.m.ix(Math.max(d.x0, d.x1));
			this._setView([a, b]);
		} else this._overlay();
	}

	notes(x, reach) {
		return this.marks.filter(mark => Math.abs(mark.x - x) <= reach).map(mark => mark.text);
	}

	_pill(c, p, text, x, y, align) {
		c.font = `11px ${p.font}`;
		const w = c.measureText(text).width + 10, hgt = 17;
		const left = align === "left" ? x : Math.min(this.w - w - 1, Math.max(1, x - w / 2));
		c.fillStyle = p.ink; c.globalAlpha = 0.86;
		c.beginPath(); c.roundRect(left, y, w, hgt, 4); c.fill();
		c.globalAlpha = 1;
		c.fillStyle = p.surface; c.textAlign = "left"; c.textBaseline = "middle";
		c.fillText(text, left + 5, y + hgt / 2 + 0.5);
		return w;
	}

	_dock(c, p, i, px) {
		const rows = this.series.filter(s => s.on).map(s => [s, this._value(s, i)]).filter(([, v]) => Number.isFinite(v)).sort((a, b) => b[1] - a[1]);
		if (!rows.length) return;
		c.font = `11px ${p.font}`;
		const lines = rows.slice(0, 12).map(([s, v]) => [s, `${s.label} ${this.yFormat(v)}`]);
		const w = Math.max(...lines.map(([, t]) => c.measureText(t).width)) + 24, hgt = lines.length * 15 + 8;
		const left = px > (this.m.L + this.m.R) / 2 ? this.m.L + 4 : this.m.R - w - 4, top = this.m.T + 2;
		c.fillStyle = p.surface; c.globalAlpha = 0.9;
		c.beginPath(); c.roundRect(left, top, w, hgt, 5); c.fill();
		c.globalAlpha = 1; c.strokeStyle = p.grid; c.lineWidth = 1; c.stroke();
		c.textAlign = "left"; c.textBaseline = "middle";
		lines.forEach(([s, t], k) => {
			const y = top + 11 + k * 15;
			c.fillStyle = color(p, s.color); c.fillRect(left + 7, y - 1.5, 9, 3);
			c.fillStyle = p.ink; c.fillText(t, left + 20, y);
		});
	}

	_overlay() {
		const c = this.over.getContext("2d"), dpr = devicePixelRatio || 1, p = colors();
		c.setTransform(dpr, 0, 0, dpr, 0, 0);
		c.clearRect(0, 0, this.w, this.hgt);
		const m = this.m, r = this.r;
		if (!m || !r || !this.hover || !this.n) { this._legend(-1); return; }
		if (this.drag) {
			c.fillStyle = p.accent; c.globalAlpha = 0.12;
			c.fillRect(Math.min(this.drag.x0, this.drag.x1), m.T, Math.abs(this.drag.x1 - this.drag.x0), m.B - m.T);
			c.globalAlpha = 1;
		}
		const x = m.ix(this.hover.x);
		let i = lower(this.xs, this.n, x);
		if (i >= this.n || (i > 0 && x - this.xs[i - 1] < this.xs[i] - x)) i--;
		i = Math.max(0, i);
		const px = Math.round(m.sx(this.xs[i])) + 0.5;
		c.strokeStyle = p.axis; c.lineWidth = 1;
		c.beginPath(); c.moveTo(px, m.T); c.lineTo(px, m.B); c.stroke();
		for (const s of this.series) {
			if (!s.on) continue;
			const v = this._value(s, i), t = this._t(v);
			if (!Number.isFinite(t)) continue;
			c.fillStyle = color(p, s.color); c.strokeStyle = p.surface; c.lineWidth = 2;
			c.beginPath(); c.arc(px, m.ty(t), 3.5, 0, 7); c.fill(); c.stroke();
		}
		this._legend(i);
		const fmtX = this.xFormat === label ? exact : this.xFormat;
		this._pill(c, p, `${this.xName ?? this.x} ${fmtX(this.xs[i])}`, px, m.B + 3, "center");
		if (this.cramped) this._dock(c, p, i, px);
		const reach = 8 * (r.x1 - r.x0) / Math.max(1, m.R - m.L);
		const lines = this.notes(x, reach).filter(Boolean);
		const shown = lines.slice(0, 2);
		if (lines.length > 2) shown.push(`and ${lines.length - 2} more`);
		shown.forEach((line, k) => this._pill(c, p, line, m.L + 4, m.T + 2 + k * 19, "left"));
	}
}
