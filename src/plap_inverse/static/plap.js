import { attr, css, frame, h, hint, shown, t, text, toggle } from "/kit/kit.js";

export const QUERY_X = Array.from({ length: 64 }, (_, i) => (i + 0.5) / 64);
export const TRAINED_P = [2.3, 12];
export const fixed = (v, d) => v == null || !Number.isFinite(+v) ? "–" : Number(v).toFixed(d);
export const sci = v => v == null || !Number.isFinite(+v) ? "–" : Math.abs(v) >= 0.01 && Math.abs(v) < 1e4 ? Number(v).toPrecision(3) : Number(v).toExponential(2);
export const share = (v, d = 0) => v == null || !Number.isFinite(+v) ? "–" : (100 * v).toFixed(d) + " %";
export const inside = (q, v) => v == null ? "" : q[0] <= v && v <= q[2] ? "✓ inside" : "✗ outside";

export function load(key) {
	try { return JSON.parse(localStorage.getItem(key)); } catch { return null; }
}

export function store(key, value) {
	try { localStorage.setItem(key, JSON.stringify(value)); } catch { }
}

let palette = null;
const plots = new Set();

function colors() {
	return palette ||= { ink: css("--ink"), ink2: css("--ink-2"), muted: css("--muted"), grid: css("--grid"), axis: css("--axis"), surface: css("--surface"), s1: css("--s1"), s2: css("--s2"), s3: css("--s3"), s4: css("--s4"), warn: css("--warn"), good: css("--good"), bad: css("--bad"), font: css("--sans") };
}

function retheme() {
	palette = null;
	for (const p of plots) if (p.el.isConnected) p.dirty(); else plots.delete(p);
}

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", retheme);
new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

export class Plot {
	constructor(parent, height, draw) {
		this.draw = draw;
		this.data = null;
		this.geometry = null;
		this.w = 0;
		this.h = height;
		this.pending = false;
		this.el = h("div", { class: "plot", style: { height: height + "px" } });
		this.canvas = this.el.appendChild(h("canvas"));
		parent.append(this.el);
		new ResizeObserver(([e]) => { this.w = e.contentRect.width; this.h = e.contentRect.height; this.dirty(); }).observe(this.el);
		plots.add(this);
	}

	set(data) {
		this.data = data;
		this.dirty();
	}

	show(data) {
		this.data = data;
		this.paint();
	}

	dirty() {
		if (this.pending) return;
		this.pending = true;
		frame(() => { this.pending = false; this.paint(); });
	}

	paint() {
		const dpr = devicePixelRatio || 1, cw = Math.round(this.w * dpr), ch = Math.round(this.h * dpr);
		if (this.canvas.width !== cw) this.canvas.width = cw;
		if (this.canvas.height !== ch) this.canvas.height = ch;
		const c = this.canvas.getContext("2d");
		c.setTransform(dpr, 0, 0, dpr, 0, 0);
		c.clearRect(0, 0, this.w, this.h);
		this.geometry = null;
		if (!this.data || this.w < 80) return;
		const p = colors();
		if (this.data.empty) label(c, p, this.data.empty, this.w / 2, this.h / 2, "center", p.muted, 12);
		else this.geometry = this.draw(c, this.w, this.h, this.data, p);
	}
}

export class Table {
	constructor(cls = "kit") {
		this.el = h("table", { class: cls });
		this.key = "";
		this.cells = [];
	}

	render(head, body) {
		const rows = body.map(row => row.section != null ? [row.section] : row);
		const key = head.join("|") + "#" + body.map(r => r.section != null ? "s" : r.length).join(",");
		if (key !== this.key) {
			this.key = key;
			this.cells = rows.map(row => row.map(() => [h("span"), h("span", { class: "alt" })]));
			this.el.replaceChildren(h("thead", null, h("tr", null, head.map(s => h("th", { text: s })))),
				h("tbody", null, this.cells.map((row, i) => body[i].section != null
					? h("tr", { class: "section" }, h("td", { colspan: String(head.length) }, ...row[0]))
					: h("tr", null, row.map(([a, b]) => h("td", null, a, b))))));
		}
		rows.forEach((row, i) => row.forEach((cell, j) => {
			const c = cell && typeof cell === "object" ? cell : { text: cell };
			const [a, b] = this.cells[i][j];
			text(a, c.text);
			text(b, c.alt);
			attr(a, "title", c.tip);
			attr(a, "class", c.tip ? [c.cls, "hint"].filter(Boolean).join(" ") : c.cls);
			attr(b, "class", c.altCls ? "alt " + c.altCls : "alt");
		}));
	}
}

function line(c, x1, y1, x2, y2, color, width = 1, dash = null) {
	c.strokeStyle = color; c.lineWidth = width;
	c.setLineDash(dash || []);
	c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
	c.setLineDash([]);
}

function path(c, points, color, width) {
	c.strokeStyle = color; c.lineWidth = width; c.lineJoin = "round";
	c.beginPath();
	points.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y));
	c.stroke();
}

function rect(c, x, y, w, hgt, color, alpha) {
	c.globalAlpha = alpha; c.fillStyle = color;
	c.fillRect(x, y, w, hgt);
	c.globalAlpha = 1;
}

function label(c, p, s, x, y, align = "center", color = p.muted, size = 10.5) {
	c.font = `${size}px ${p.font}`; c.fillStyle = color; c.textAlign = align; c.textBaseline = "middle";
	c.fillText(shown(s), x, y);
}

const crisp = v => Math.round(v) + 0.5;
const TIER_COLORS = ["s3", "s4"];

function marker(c, x, y, r, label) {
	c.beginPath();
	if (label === 2) { const d = r * 1.35; c.moveTo(x, y - d); c.lineTo(x + d, y); c.lineTo(x, y + d); c.lineTo(x - d, y); c.closePath(); }
	else if (label === 1) { const d = r * 1.3; c.moveTo(x, y - d); c.lineTo(x + d, y + 0.75 * d); c.lineTo(x - d, y + 0.75 * d); c.closePath(); }
	else c.arc(x, y, r, 0, 7);
}

export const doubted = (label, tier) => tier == null || !label ? false : label === 2 ? 1 - tier[0] > 0.5 : tier[0] > 0.5;

export const sensorMarks = {
	get on() { try { return localStorage.getItem("plap.marks") !== "false"; } catch { return true; } },
	set on(value) { try { localStorage.setItem("plap.marks", String(!!value)); } catch { } },
};

const KEY = [
	["healthy", "healthy", "dot"], ["faulty", "faulty", "dot faulty"], ["flagged", "flagged as faulty", "ring"],
	["unknown", "label unknown", "dot"], ["cheap", "labeled cheap", "tri"], ["expensive", "labeled expensive", "dia"],
	["doubted", "label doubted", "doubt"], ["placed", "placed cheap or expensive", "tri hollow", "dia hollow"],
	["suggested", "suggested cheap or expensive, on the axis", "tri hollow", "dia hollow"],
];

export function sensorKey() {
	const el = h("p", { class: "sensor-key hidden" }), spans = {};
	for (const [key, label, ...icons] of KEY) el.append(spans[key] = h("span", { class: "hidden" }, ...icons.map(cls => h("i", { class: cls })), label));
	hint(el, "Rings and question marks mark a probability above 50 %.");
	el.update = present => {
		for (const [key] of KEY) toggle(spans[key], "hidden", !present[key]);
		toggle(el, "hidden", !KEY.some(([key]) => present[key]));
	};
	return el;
}

export function keyOf(marks, history = [], extra = {}, shapes = true) {
	const all = [...(marks ?? []), ...history.flatMap(r => r.marks ?? [])];
	const labeled = shapes && all.some(m => m?.label > 0), faulty = all.some(m => m?.faulty);
	return { healthy: faulty, faulty, flagged: all.some(m => m?.flagged), unknown: labeled && all.some(m => !m?.label), cheap: labeled && all.some(m => m?.label === 1),
		expensive: labeled && all.some(m => m?.label === 2), doubted: shapes && all.some(m => m?.doubted), ...extra };
}

export function solution(c, W, H, { profile, x, u, front, band, history = [], marks = null, placed = null, suggested = null, shapes = true, compact = false }, p) {
	const L = 44, R = W - 10, top = compact ? 6 : 10, base = H - (compact ? 4 : 22);
	const earlier = history.flatMap(r => r.u), extra = (placed ?? []).map(s => s.u);
	const peak = Math.max(...profile, ...u, ...earlier, ...extra, 1e-12), ymax = peak * 1.08, ymin = Math.min(0, ...u, ...earlier, ...extra);
	const sx = v => L + v * (R - L), sy = v => base - (v - ymin) / (ymax - ymin) * (base - top);
	const shape = m => shapes ? m?.label ?? 0 : 0;
	for (const v of [0, peak]) line(c, L, crisp(sy(v)), R, crisp(sy(v)), p.grid);
	if (band) {
		rect(c, sx(band[0]), top, Math.max(1.5, sx(band[2]) - sx(band[0])), base - top, p.s1, 0.14);
		line(c, sx(band[1]), top, sx(band[1]), base, p.s1, 2);
	}
	if (front != null) line(c, sx(front), top, sx(front), base, p.ink, 1, [3, 3]);
	const n = profile.length - 1;
	const healthyFirst = (count, bad) => [...Array(count).keys()].sort((a, b) => !!bad(a) - !!bad(b));
	history.forEach((r, k) => {
		c.globalAlpha = 0.12 + 0.4 * (k + 1) / history.length;
		path(c, r.profile.map((v, i) => [sx(i / n), sy(v)]), p.muted, 1);
		for (const i of healthyFirst(r.x.length, i => r.marks?.[i]?.faulty)) {
			c.fillStyle = r.marks?.[i]?.faulty ? p.s2 : p.s1;
			marker(c, sx(r.x[i]), sy(r.u[i]), 2.2, shape(r.marks?.[i])); c.fill();
		}
	});
	c.globalAlpha = 1;
	path(c, profile.map((v, i) => [sx(i / n), sy(v)]), p.ink2, 1.5);
	c.strokeStyle = p.surface; c.lineWidth = 1.5;
	for (const i of healthyFirst(x.length, i => marks?.[i]?.faulty)) {
		c.fillStyle = marks?.[i]?.faulty ? p.s2 : p.s1;
		marker(c, sx(x[i]), sy(u[i]), 3.2, shape(marks?.[i])); c.fill(); c.stroke();
	}
	c.strokeStyle = p.ink; c.lineWidth = 1.5;
	marks?.forEach((m, i) => { if (m?.flagged) { c.beginPath(); c.arc(sx(x[i]), sy(u[i]), 6.5, 0, 7); c.stroke(); } });
	if (shapes) marks?.forEach((m, i) => { if (m?.doubted) label(c, p, "?", sx(x[i]) + 6, sy(u[i]) - 8, "center", p.warn, 11); });
	c.fillStyle = p.surface; c.lineWidth = 1.6;
	for (const s of placed ?? []) { c.strokeStyle = p[TIER_COLORS[s.tier] ?? "s1"]; marker(c, sx(s.x), sy(s.u), 3.8, 1 + s.tier); c.fill(); c.stroke(); }
	for (const s of suggested ?? []) {
		c.strokeStyle = p[TIER_COLORS[s.tier] ?? "s1"];
		marker(c, sx(s.x), sy(ymin) - 6, 3.6, 1 + s.tier); c.fill(); c.stroke();
	}
	line(c, L, crisp(sy(ymin)), R, crisp(sy(ymin)), p.axis);
	if (!compact) { label(c, p, "0", sx(0), base + 12); label(c, p, "x", sx(0.5), base + 12); label(c, p, "1", sx(1), base + 12); }
	label(c, p, "0", L - 5, sy(0), "right"); label(c, p, sci(peak), L - 5, sy(peak), "right");
	return { sx, sy, L, R, top, base };
}

export function field(c, W, H, { cells, jumps, band, base: other = null, curve, samples, jumpProb, front, lo = 2, hi = 14, tone = "s1" }, p) {
	const L = 44, R = W - 10, top = 10, strip = 24, floor = H - 22, base = floor - strip;
	const sx = v => L + v * (R - L), sy = q => base - (Math.min(hi, Math.max(lo, q)) - lo) / (hi - lo) * (base - top);
	for (const [a, b] of [[lo, TRAINED_P[0]], [TRAINED_P[1], hi]]) if (b > a) rect(c, L, sy(b), R - L, sy(a) - sy(b), p.grid, 0.55);
	if (front != null && front < 1) {
		rect(c, sx(front), top, sx(1) - sx(front), base - top, p.muted, 0.12);
		if (sx(1) - sx(front) > 90) label(c, p, "not reached yet", (sx(front) + sx(1)) / 2, top + 12);
	}
	const tick = [2, 1, 0.5, 0.2, 0.1].find(v => (hi - lo) / v >= 3) ?? 0.05;
	for (let q = Math.ceil(lo / tick - 1e-6) * tick; q <= hi + 1e-6; q += tick) {
		line(c, L, crisp(sy(q)), R, crisp(sy(q)), p.grid);
		label(c, p, String(+q.toFixed(2)), L - 5, sy(q), "right");
	}
	if (band) {
		c.globalAlpha = 0.22; c.fillStyle = p[tone];
		c.beginPath();
		band.forEach((q, i) => i ? c.lineTo(sx(QUERY_X[i]), sy(q[2])) : c.moveTo(sx(QUERY_X[i]), sy(q[2])));
		for (let i = band.length - 1; i >= 0; i--) c.lineTo(sx(QUERY_X[i]), sy(band[i][0]));
		c.closePath(); c.fill();
		c.globalAlpha = 1;
	}
	if (curve) for (const k of [0, 1]) {
		c.setLineDash([4, 3]);
		path(c, curve.map((q, i) => [sx(QUERY_X[i]), sy(q[k])]), p[tone], 1);
		c.setLineDash([]);
	}
	if (samples?.length) {
		c.globalAlpha = 0.45;
		for (const s of samples) path(c, s.map((q, i) => [sx(QUERY_X[i]), sy(q)]), p.s2, 1);
		c.globalAlpha = 1;
	}
	if (other) for (const k of [0, 1, 2]) {
		c.setLineDash(k === 1 ? [5, 3] : [2, 3]);
		path(c, other.map((q, i) => [sx(QUERY_X[i]), sy(q[k])]), p.ink2, k === 1 ? 1.5 : 1);
		c.setLineDash([]);
	}
	if (cells) {
		const n = cells.length;
		path(c, [[0, cells[0]], ...cells.map((q, i) => [(i + 0.5) / n, q]), [1, cells.at(-1)]].map(([x, q]) => [sx(x), sy(q)]), p.ink, 1.5);
	}
	if (band) path(c, band.map((q, i) => [sx(QUERY_X[i]), sy(q[1])]), p[tone], 2);
	line(c, L, crisp(floor), R, crisp(floor), p.axis);
	if (jumpProb) {
		c.fillStyle = p.s2;
		const w = Math.max(1, sx(1 / 64) - sx(0) - 1);
		jumpProb.forEach((v, i) => { const hgt = v * (strip - 6); if (hgt > 0.3) c.fillRect(sx(i / 64) + 0.5, floor - hgt, w, hgt); });
	}
	c.fillStyle = p.ink;
	for (const b of jumps ?? []) { c.beginPath(); c.moveTo(sx(b) - 4, floor + 7); c.lineTo(sx(b) + 4, floor + 7); c.lineTo(sx(b), floor + 1); c.closePath(); c.fill(); }
	label(c, p, "0", sx(0), H - 7); label(c, p, "x", sx(0.5), H - 7); label(c, p, "1", sx(1), H - 7);
	label(c, p, "jump", L - 5, floor - 6, "right", p.muted, 9.5);
	return { sx, sy, L, R, top, base, floor, lo, hi };
}

export function gains(c, W, H, { x, curves, bought = [] }, p) {
	const L = 48, R = W - 10, top = 24, base = H - 22;
	const series = [0, 1].map(k => curves[["cheap", "expensive"][k]] ?? {});
	const values = series.flatMap(s => [...(s.horizon ?? []).map((v, i) => v + (s.se?.[i] ?? 0)), ...(s.horizon ?? []).map((v, i) => v - (s.se?.[i] ?? 0)), ...(s.immediate ?? [])]).filter(Number.isFinite);
	const ymax = Math.max(0.05, ...values), ymin = Math.min(0, ...values), span = ymax - ymin || 1;
	const sx = v => L + v * (R - L), sy = v => base - (v - ymin) / span * (base - top);
	const ticks = [0, ymax, ymin].reduce((kept, v) => kept.every(k => Math.abs(sy(k) - sy(v)) > 12) ? [...kept, v] : kept, []);
	for (const v of ticks) {
		line(c, L, crisp(sy(v)), R, crisp(sy(v)), v === 0 ? p.axis : p.grid);
		label(c, p, fixed(v, 2), L - 5, sy(v), "right");
	}
	series.forEach((s, k) => {
		const color = p[TIER_COLORS[k]];
		if (s.horizon && s.se) {
			c.globalAlpha = 0.16; c.fillStyle = color; c.beginPath();
			s.horizon.forEach((v, i) => i ? c.lineTo(sx(x[i]), sy(v + s.se[i])) : c.moveTo(sx(x[i]), sy(v + s.se[i])));
			for (let i = s.horizon.length - 1; i >= 0; i--) c.lineTo(sx(x[i]), sy(s.horizon[i] - s.se[i]));
			c.closePath(); c.fill(); c.globalAlpha = 1;
		}
		if (s.immediate) { c.setLineDash([4, 3]); path(c, s.immediate.map((v, i) => [sx(x[i]), sy(v)]), color, 1.2); c.setLineDash([]); }
		if (s.horizon) path(c, s.horizon.map((v, i) => [sx(x[i]), sy(v)]), color, 2);
	});
	c.fillStyle = p.surface; c.lineWidth = 1.6;
	for (const b of bought) for (const v of b.x) { c.strokeStyle = p[TIER_COLORS[b.tier === "expensive" ? 1 : 0]]; marker(c, sx(v), 9, 3.6, b.tier === "expensive" ? 2 : 1); c.fill(); c.stroke(); }
	label(c, p, "0", sx(0), base + 12); label(c, p, "x", sx(0.5), base + 12); label(c, p, "1", sx(1), base + 12);
	return { sx, sy, L, R, top, base };
}

export function ranges(c, W, H, { rows }, p) {
	const L = 58, R = W - 12, rowH = H / rows.length;
	rows.forEach((row, i) => {
		const mid = i * rowH + rowH / 2 - 6, axis = mid + 18;
		label(c, p, row.label, L - 10, mid, "right", p.ink, 11.5);
		if (row.stated) {
			label(c, p, t`stated: ${row.format(row.truth)}`, (L + R) / 2, mid, "center", p.muted, 11);
			return;
		}
		const values = [row.truth, ...(row.ref ?? []), ...(row.net ?? [])].filter(Number.isFinite);
		if (!values.length) return;
		const spread = Math.max(...values) - Math.min(...values), pad = Math.max(0.12 * spread, row.pad ?? 0.02);
		const lo = Math.max(row.lo ?? -Infinity, Math.min(...values) - pad), hi = Math.min(row.hi ?? Infinity, Math.max(...values) + pad);
		const sx = v => L + (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo || 1) * (R - L);
		const clear = v => !Number.isFinite(row.truth) || Math.abs(sx(v) - sx(row.truth)) > 40;
		line(c, L, crisp(axis), R, crisp(axis), p.axis);
		if (clear(lo)) label(c, p, row.format(lo), L, axis + 10, "left");
		if (clear(hi)) label(c, p, row.format(hi), R, axis + 10, "right");
		for (const [q, tone, dy] of [[row.ref, p.s4, -6], [row.net, p.s1, 6]]) {
			if (!q?.every(Number.isFinite)) continue;
			rect(c, sx(q[0]), mid + dy - 4, Math.max(2, sx(q[2]) - sx(q[0])), 8, tone, 0.4);
			line(c, sx(q[1]), mid + dy - 6, sx(q[1]), mid + dy + 6, tone, 2.5);
		}
		if (Number.isFinite(row.truth)) {
			line(c, crisp(sx(row.truth)), mid - 13, crisp(sx(row.truth)), axis, p.ink, 1.5);
			label(c, p, row.format(row.truth), sx(row.truth), axis + 10, "center", p.ink, 10.5);
		}
	});
}

export function densities(c, W, H, { ref, net, front }, p) {
	const L = 44, R = W - 10, top = 10, base = H - 22;
	const values = [...ref, ...net].filter(Number.isFinite);
	if (!values.length) return null;
	const hi = Math.ceil(Math.max(...values) + 0.25), lo = Math.max(hi - 12, Math.floor(Math.min(...values) - 0.25));
	const sx = v => L + v * (R - L), sy = v => base - (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo) * (base - top);
	if (front != null && front < 1) rect(c, sx(front), top, sx(1) - sx(front), base - top, p.muted, 0.12);
	const step = hi - lo > 6 ? 2 : 1;
	for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
		line(c, L, crisp(sy(v)), R, crisp(sy(v)), p.grid);
		label(c, p, String(v), L - 5, sy(v), "right");
	}
	c.globalAlpha = 0.16; c.fillStyle = p.bad;
	for (let i = 0; i < QUERY_X.length; i++) {
		const a = ref[i], b = net[i];
		if (Number.isFinite(a) && Number.isFinite(b) && a > b) c.fillRect(sx(i / 64), sy(a), sx(1 / 64) - sx(0), sy(b) - sy(a));
	}
	c.globalAlpha = 1;
	for (const [values, tone] of [[ref, p.s4], [net, p.s1]]) {
		c.strokeStyle = tone; c.lineWidth = 2; c.lineJoin = "round"; c.beginPath();
		let open = false;
		values.forEach((v, i) => {
			if (!Number.isFinite(v)) { open = false; return; }
			if (open) c.lineTo(sx(QUERY_X[i]), sy(v)); else c.moveTo(sx(QUERY_X[i]), sy(v));
			open = true;
		});
		c.stroke();
	}
	line(c, L, crisp(base), R, crisp(base), p.axis);
	label(c, p, "0", sx(0), base + 12); label(c, p, "x", sx(0.5), base + 12); label(c, p, "1", sx(1), base + 12);
	return { sx, sy, L, R, top, base };
}

export function gapStrip(c, W, H, { gaps, order, selected, scale = 1 }, p) {
	const L = 4, R = W - 4, top = 4, base = H - 4, n = order.length, w = (R - L) / Math.max(1, n);
	order.forEach((k, j) => {
		const v = gaps[k], x = L + j * w;
		rect(c, x + 0.5, top, Math.max(1, w - 1), base - top, p.grid, 0.7);
		if (Number.isFinite(v)) rect(c, x + 0.5, top, Math.max(1, w - 1), base - top, v > 0 ? p.bad : p.good, Math.min(0.9, 0.12 + Math.abs(v) / scale * 0.78));
	});
	const j = order.indexOf(selected);
	if (j >= 0) { c.strokeStyle = p.ink; c.lineWidth = 2; c.strokeRect(L + j * w + 1, top - 2, Math.max(2, w - 2), base - top + 4); }
	return { L, R, n, w };
}

export const NOISE_FLOOR = -5;
export const noiseText = v => v == null ? "–" : v <= NOISE_FLOOR + 0.01 ? t("none") : sci(100 * 10 ** v) + " %";

const decade = d => d <= NOISE_FLOOR ? "none" : (100 * 10 ** d).toFixed(Math.max(0, -d - 2)) + " %";

export function spread(c, W, H, { truth, band }, p) {
	const L = 54, R = W - 10, top = 10, base = H - 22;
	const values = [...(truth ?? []), ...(band ?? []).flatMap(q => [q[0], q[2]])].filter(Number.isFinite);
	const hi = Math.min(0, Math.ceil(Math.max(-2, ...values) + 0.05));
	const lo = Math.max(NOISE_FLOOR, Math.min(hi - 2, Math.floor(Math.min(...values, hi - 2) - 0.05)));
	const sx = v => L + v * (R - L), sy = q => base - (Math.min(hi, Math.max(lo, q)) - lo) / (hi - lo) * (base - top);
	for (let d = lo; d <= hi; d++) {
		line(c, L, crisp(sy(d)), R, crisp(sy(d)), p.grid);
		label(c, p, decade(d), L - 5, sy(d), "right");
	}
	if (band) {
		c.globalAlpha = 0.22; c.fillStyle = p.s1;
		c.beginPath();
		band.forEach((q, i) => i ? c.lineTo(sx(QUERY_X[i]), sy(q[2])) : c.moveTo(sx(QUERY_X[i]), sy(q[2])));
		for (let i = band.length - 1; i >= 0; i--) c.lineTo(sx(QUERY_X[i]), sy(band[i][0]));
		c.closePath(); c.fill();
		c.globalAlpha = 1;
	}
	if (truth) path(c, truth.map((q, i) => [sx(QUERY_X[i]), sy(q)]), p.ink, 1.5);
	if (band) path(c, band.map((q, i) => [sx(QUERY_X[i]), sy(q[1])]), p.s1, 2);
	line(c, L, crisp(base), R, crisp(base), p.axis);
	label(c, p, "0", sx(0), base + 12); label(c, p, "σ(x) / h along x", sx(0.5), base + 12); label(c, p, "1", sx(1), base + 12);
	return { sx, sy, L, R, top, base };
}

export function kinds(c, W, H, { probs, names, truth }, p) {
	const rowH = (H - 4) / names.length, labelW = Math.min(190, Math.round(W * 0.5)), barW = W - labelW - 52;
	names.forEach((name, i) => {
		const y = 2 + (i + 0.5) * rowH, v = probs?.[i] ?? 0, mine = Array.isArray(truth) ? !!truth[i] : i === truth;
		label(c, p, name, labelW - 8, y, "right", mine ? p.ink : p.ink2, 11);
		rect(c, labelW, y - rowH * 0.3, barW, rowH * 0.6, p.grid, 0.6);
		rect(c, labelW, y - rowH * 0.3, Math.max(0, barW * v), rowH * 0.6, mine ? p.s2 : p.s1, 0.9);
		label(c, p, probs ? (100 * v).toFixed(0) + " %" : "–", W - 4, y, "right", mine ? p.ink : p.ink2, 10.5);
	});
	return { labelW };
}

export function topKinds(probs, names, count = 3) {
	return probs.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, count).map(([v, i]) => `${t(names[i])} ${(100 * v).toFixed(0)} %`);
}

export function rangeVerdict(r) {
	if (!r) return null;
	const [hLo, hHi] = r.trained.h, [pLo, pHi] = r.trained.p, parts = [];
	if (r.flags.h) parts.push(r.h_side === "low" ? `h < ${hLo}` : `h > ${hHi}`);
	if (r.flags.p) parts.push(r.p_side === "low" ? `p < ${pLo}?` : `p > ${pHi}?`);
	return { flagged: parts.length > 0, text: parts.length ? parts.join(" · ") : "inside", alt: r.flags.h ? `≈ ${sci(10 ** r.h_free[1])}` : "",
		tip: t`P(h outside) ${share(r.h)} · p(x) mass within 0.25 of a trained edge ${share(r.p)}` };
}

export const trainedText = trained => shown(`h ${trained.h[0]}–${trained.h[1]} · p ${trained.p[0]}–${trained.p[1]}`);

export function outsideTruth(h, cells, front, trained) {
	if (h == null || !cells) return null;
	const [hLo, hHi] = trained.h, [pLo, pHi] = trained.p;
	const reached = cells.filter((_, i) => i === 0 || (i + 0.5) / cells.length < front);
	return 10 ** h < hLo || 10 ** h > hHi || reached.some(p => p < pLo - 1e-3 || p > pHi + 1e-3);
}

export const SHARED_KEYS = ["offset", "gain", "drift", "clock", "censor"];
export const SHARED_TITLES = ["Offset", "Gain", "Baseline drift", "Clock rate", "Detection limit"];
export const SHARED_HEAD = ["Shared error", "true", "present", "estimate", ""];

export function sharedSize(k, v, unit = true) {
	if (v == null || !Number.isFinite(+v)) return "–";
	const name = SHARED_KEYS[k], signed = x => (x < 0 ? "−" : "+") + sci(Math.abs(x));
	if (name === "gain") return "×" + fixed(10 ** v, 3);
	if (name === "censor") return unit ? t`${sci(100 * 10 ** v)} % of h` : sci(100 * 10 ** v);
	return unit && name !== "clock" ? t`${signed(100 * v)} % of h` : signed(100 * v) + (unit ? " %" : "");
}

export function sharedRows(pred, truth, titles = SHARED_TITLES) {
	return SHARED_KEYS.map((_, k) => {
		const [p, mid, lo, hi] = pred?.[k] ?? [], t = truth?.[k], on = t ? !!t.on : null;
		const flagged = p > 0.5, show = p != null && (flagged || on);
		const mark = on && show && t.size != null ? inside([lo, mid, hi], t.size) : "";
		return [titles[k] ?? SHARED_TITLES[k], t == null ? "–" : on ? (t.size == null ? "yes" : sharedSize(k, t.size)) : "no",
			{ text: p == null ? "–" : (100 * p).toFixed(0) + " %", cls: on == null || p == null ? null : flagged === on ? "in" : "out" },
			show ? { text: sharedSize(k, mid), alt: `${sharedSize(k, lo, false)} – ${sharedSize(k, hi)}` } : "",
			mark ? { text: mark.slice(0, 1), cls: mark.startsWith("✓") ? "in" : "out" } : ""];
	});
}
