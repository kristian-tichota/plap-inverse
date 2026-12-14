import { Chart, Runs, above, attr, boot, fmt, frame, h, hint, icon, keyed, live, rise, seg, text, toggle, worse } from "/kit/kit.js";
import { FLEX, playground } from "/static/playground.js";
import { reference } from "/static/reference.js";
import { GROUPS, examplesTab, groupOf, model, scroll, tests, title } from "/static/examples.js";
import { Table, fixed, load, sci, share, store } from "/static/plap.js";

const TARGETS = [
	{ key: "field", name: "p(x) behind the front", kind: "abs" },
	{ key: "jumps", name: "Jump detection", kind: "score" },
	{ key: "h", name: "Boundary value h", kind: "pct" },
	{ key: "t", name: "Current time t", kind: "fac" },
	{ key: "front", name: "Front position", kind: "abs" },
	{ key: "remaining", name: "Time to reach x = 1", kind: "fac" },
	{ key: "noise", name: "Noise level", kind: "fac" },
	{ key: "sigma", name: "Noise level σ(x)", kind: "fac" },
];
const ARRIVED = { key: "arrived", name: "Arrived", kind: "share" };
const NOISE_TYPE = { key: "kind", name: "Noise type", kind: "class" };
const COVERED = ["field", "h", "t", "front", "remaining", "noise", "sigma"];
const OUTPUTS = ["field", "jumps", "h", "t", "front", "remaining", "noise", "sigma", "kind", "arrived", "joint", "fault", "fault_size", "present", "shared", "shared_size", "law"];
const OUTPUT_NAMES = { field: "p(x)", remaining: "time to 1", sigma: "σ(x)", kind: "noise type", present: "families", law: "other laws" };
const FILES = ["config.json", "tests.json", "baseline.json", "examples.json", "strong.json", "headroom.json", "calibration.json", "sample.json", "faults.json", "errors.json", "placement.json", "facts.json", "exact.json"];

const factor = d => { if (d == null) return "–"; const f = 10 ** d; return f < 10 ? "×" + f.toFixed(2) : f < 1e4 ? "×" + f.toFixed(0) : "×" + f.toExponential(0); };
const percent = d => { if (d == null) return "–"; const v = (10 ** d - 1) * 100; return (v < 10 ? v.toPrecision(2) : v < 1e4 ? v.toFixed(0) : v.toExponential(1)) + " %"; };
const showError = (kind, v) => v == null || !Number.isFinite(+v) ? "–" : kind === "score" ? v.toFixed(2) : kind === "share" ? share(v, 1) : kind === "abs" ? "±" + (v === 0 ? "0" : v < 0.01 ? v.toExponential(1) : v.toFixed(3)) : kind === "pct" ? "±" + percent(v) : factor(v);
const duration = s => s == null ? "–" : s < 1e-3 ? (s * 1e6).toFixed(0) + " µs" : s < 1 ? (s * 1e3).toFixed(1) + " ms" : s < 120 ? s.toFixed(1) + " s" : (s / 60).toFixed(1) + " min";
const tone = i => "s" + ((i % 10) + 1);

const better = (kind, net, ref) => kind === "score" ? net - ref : ref > 0 ? net / ref : null;
function versus(kind, net, ref) {
	if (net == null || ref == null || !Number.isFinite(+net) || !Number.isFinite(+ref)) return null;
	const v = better(kind, net, ref);
	if (v == null) return null;
	if (kind === "score") return { state: v >= 0.03 ? "good" : v <= -0.03 ? "bad" : "warn", text: `fit ${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}` };
	const pct = Math.round(100 * (v - 1));
	return { state: v <= 0.9 ? "good" : v <= 1.1 ? "warn" : "bad", text: `fit ${pct > 0 ? "+" : pct < 0 ? "−" : "±"}${Math.abs(pct)} %` };
}
const tint = state => state ? "is-" + state : null;
const honest = v => v == null || !Number.isFinite(+v) ? null : v >= 0.85 && v <= 0.95 ? "good" : v >= 0.75 && v <= 0.98 ? "warn" : "bad";
const FEATURED = ["standard", "series", "latest", "clean", "faults", "mixed", "shared"];
const ratio = (a, b, path = "field", kind = "abs") => { const x = val(last(), a, path), y = val(last(), b, path); return x == null || y == null ? null : better(kind, x, y); };
const gain = (path, kind = "abs") => ratio("series", "latest", path, kind);
const level = (v, good, warn, low = false) => v == null || !Number.isFinite(+v) ? null : (low ? v <= good : v >= good) ? "good" : (low ? v <= warn : v >= warn) ? "warn" : "bad";
const worst = (...states) => ["bad", "warn", "good"].find(x => states.includes(x)) ?? null;
const change = r => r == null || !Number.isFinite(r) ? "–" : `${r > 1 ? "+" : "−"}${Math.abs(Math.round(100 * (r - 1)))} %`;

const picks = new Map(load("plap.sets") ?? []);
const isOn = id => picks.get(id) ?? (id === "fit" || FEATURED.includes(id));
const boards = [];
const sets = () => Object.keys(tests());
const subtitle = key => [tests()[key]?.split, tests()[key]?.note].filter(Boolean).join(" · ");
const novel = () => sets().filter(k => tests()[k]?.unknown);
const mean = values => { const v = values.filter(x => x != null && Number.isFinite(+x)); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
const val = (row, set, path) => row?.[`sets.${set}.${path}`];
const last = () => model.evals.at(-1);

function base(set) {
	const b = model.files["baseline.json"]?.[set];
	return b && b.field == null && b.p != null ? { ...b, field: b.p } : b ?? {};
}

const setKey = () => sets().join(",");

function onSelect() {
	Object.assign(model, { evals: [], train: null, files: {} });
	model.version++;
	for (const b of boards) b.rebuild();
}

function subscribe(name, runs) {
	return FILES.map(file => live().sub({ sub: "json", run: name, file }, msg => {
		if (msg.kind !== "json") return;
		const before = setKey();
		model.files[file] = msg.value;
		model.version++;
		frame(() => {
			for (const b of boards) if (setKey() !== before) b.rebuild(); else if (file === "baseline.json") b.each(refs);
		});
		runs.paint();
	}));
}

function onRows(rows, runs, reset) {
	if (reset) {
		Object.assign(model, { evals: [], train: null });
		for (const b of boards) b.refill();
	}
	const fresh = [];
	for (const r of rows) {
		if (r.kind === "eval") {
			model.evals.push(r);
			fresh.push(r);
		} else if (r.kind === "train" && r.loss != null) model.train = r;
	}
	if (fresh.length) for (const b of boards) b.feed(fresh);
	if (model.marks !== runs.marks) {
		model.marks = runs.marks;
		for (const b of boards) b.each(c => c.chart.setMarks(model.marks));
	}
	model.version++;
}

const shown = () => sets().filter(isOn);
const colorOf = key => tone(Math.max(0, shown().indexOf(key)));
const swatch = key => key === "fit" ? "var(--muted)" : `var(--${colorOf(key)})`;
const PRESETS = [["Featured", () => FEATURED], ["Trained", () => sets().filter(k => groupOf(k) === "trained")], ["All", sets], ["None", () => []]];

function choose(changes) {
	for (const [id, on] of changes) picks.set(id, on);
	store("plap.sets", [...picks]);
	frame(() => { for (const b of boards) { b.each(sync); b.paintBar(); } });
}

class Board {
	constructor(grid, bar, specs, keys, { nested = false, fit = true } = {}) {
		Object.assign(this, { grid, bar, specs, keys, nested, fit, views: new Map() });
		boards.push(this);
		document.addEventListener("click", e => { if (this.menu && !this.menu.parentNode.contains(e.target)) toggle(this.menu, "open", false); });
		document.addEventListener("keydown", e => { if (e.key === "Escape" && this.menu) toggle(this.menu, "open", false); });
	}

	each(fn) {
		for (const view of this.views.values()) for (const c of view) fn(c);
	}

	rebuild() {
		this.each(c => { c.chart.destroy(); c.card.remove(); });
		this.views.clear();
		this.buildBar();
		this.show(this.keys);
	}

	buildBar() {
		const item = (id, label, tip) => h("label", { class: "pick", "data-id": id, title: tip || null },
			h("input", { type: "checkbox", onchange: e => choose([[id, e.target.checked]]) }), h("i"), label);
		const groups = Object.entries({ ...GROUPS, held: "Held out" }).map(([g, name]) => [name, sets().filter(k => groupOf(k) === g)]).filter(([, m]) => m.length);
		this.legend = h("div", { class: "kit-chips" });
		this.count = h("span");
		this.menu = h("div", { class: "kit-menu set-menu" },
			h("div", { class: "presets" }, PRESETS.map(([label, keys]) => h("button", { class: "btn small", text: label, onclick: () => { const on = keys(); choose(sets().map(k => [k, on.includes(k)])); } }))),
			this.fit ? item("fit", "Table fit on Standard", "Dashed reference line") : null,
			groups.flatMap(([name, members]) => [
				h("button", { class: "group", text: name, title: "Show or hide the whole group", onclick: () => { const on = !members.every(isOn); choose(members.map(k => [k, on])); } }),
				...members.map(k => item(k, title(k), subtitle(k)))]));
		const button = h("button", { class: "btn small", "aria-haspopup": "true", onclick: e => { e.stopPropagation(); toggle(this.menu, "open", !this.menu.classList.contains("open")); } }, this.count, icon("chevron-down", 14));
		this.bar.replaceChildren(this.legend, h("div", { class: "kit-switch" }, button, this.menu));
		this.paintBar();
	}

	paintBar() {
		if (!this.menu) return;
		text(this.count, `Sets ${shown().length} of ${sets().length}`);
		for (const el of this.menu.querySelectorAll("label.pick")) {
			const id = el.dataset.id;
			el.firstChild.checked = isOn(id);
			el.children[1].style.setProperty("--c", isOn(id) ? swatch(id) : "transparent");
		}
		keyed(this.legend, [...shown(), ...(this.fit && isOn("fit") ? ["fit"] : [])], k => k,
			k => h("button", { class: "kit-chip", title: "Hide", onclick: () => choose([[k, false]]) }, h("i"), k === "fit" ? "table fit" : title(k)),
			(node, k) => node.style.setProperty("--c", swatch(k)));
	}

	show(keys) {
		this.keys = keys;
		if (!sets().length) return;
		for (const k of keys) if (!this.views.has(k)) this.views.set(k, this.specs(k).map(spec => this.make(spec)));
		for (const [k, view] of this.views) for (const c of view) toggle(c.card, "hidden", !keys.includes(k));
	}

	make(spec) {
		const el = this.nested ? h("div", { class: "block" }, hint(h("h4", { text: spec.title }), spec.note)) : card(spec.title, spec.note);
		this.grid.append(el);
		const chart = new Chart(el, { series: spec.series, log: spec.log, yMin: spec.yMin, yMax: spec.yMax, yFormat: spec.format, height: 230, legend: false, marks: model.marks });
		chart.push(model.evals);
		const c = { card: el, chart, spec };
		sync(c);
		return c;
	}

	refill() {
		this.each(c => { c.chart.clear(); c.chart.push(model.evals); });
	}

	feed(rows) {
		this.each(c => c.chart.push(rows));
	}
}

function refs(c) {
	const y = c.spec.fit ? base("standard")[c.spec.fit] : null;
	c.chart.refs = [...(c.spec.refs || []), ...(y != null && isOn("fit") ? [{ y, label: "table fit", color: "muted" }] : [])];
	c.chart.dirty();
}

function sync(c) {
	for (const s of c.chart.series) {
		if (s.on !== isOn(s.key)) c.chart.show(s.key, isOn(s.key));
		s.color = colorOf(s.key);
	}
	refs(c);
}

const card = (heading, tip, ...kids) => h("div", { class: "card" }, h("header", null, hint(h("h3", { text: heading }), tip)), ...kids);

const targetTile = t => ({
	label: t.name,
	hint: t.kind === "score" ? "F1 score of the jump marks behind the front on Standard; 1 is best. Colour: against the table fit."
		: "Median error on Standard. Colour: against the table fit (green: at least 10 % lower), else the 90 % range (green: holds 85–95 %).",
	value: () => showError(t.kind, val(last(), "standard", t.key)),
	state: () => versus(t.kind, val(last(), "standard", t.key), base("standard")[t.key])?.state ?? honest(val(last(), "standard", "cover." + t.key)),
	line: () => [versus(t.kind, val(last(), "standard", t.key), base("standard")[t.key])?.text,
		t.kind === "score" ? null : "90 % " + share(val(last(), "standard", "cover." + t.key))].filter(Boolean).join(" · "),
});
const tiles = [
	...["field", "jumps", "h", "t", "front"].map(key => targetTile(TARGETS.find(t => t.key === key))),
	{ label: "Arrived", hint: "Share of Standard snapshots classified correctly as before or after the front reaches x = 1.", value: () => share(val(last(), "standard", "arrived"), 1), state: () => versus("score", val(last(), "standard", "arrived"), base("standard").arrived)?.state, line: () => `fit ${share(base("standard").arrived, 1)}` },
	{
		...targetTile(TARGETS.find(t => t.key === "noise")),
		hint: "Median error of the root-mean-square noise level on Standard; colour: its 90 % range (green: holds 85–95 %). Second line: the median error of σ(x) along x and the share of Standard snapshots whose noise type is classified correctly.",
		line: () => `σ(x) ${showError("fac", val(last(), "standard", "sigma"))} · type ${share(val(last(), "standard", "kind.accuracy"))}`,
	},
	{
		optional: true, label: "Series gain", hint: "Median p(x) error on Series against the same snapshots reduced to their latest reading (Latest reading set); negative means the earlier readings help. Second line: the same for t.",
		value: () => change(gain("field")), state: () => { const r = gain("field"); return r == null ? null : r <= 0.9 ? "good" : r <= 1.0 ? "warn" : "bad"; },
		line: () => `t ${change(gain("t", "fac"))}`,
	},
	{
		optional: true, label: "Robustness", hint: "Median p(x) error on Mixed noise against Standard, the same fields with one noise family; positive means the added noise families cost accuracy. Second line: Shared errors against Series, the same snapshots without errors common to all sensors. Colour: the larger ratio (green: at most 10 % higher, yellow: at most 30 %).",
		value: () => change(ratio("mixed", "standard")),
		state: () => { const r = [ratio("mixed", "standard"), ratio("shared", "series")].filter(Number.isFinite); return r.length ? level(Math.max(...r), 1.1, 1.3, true) : null; },
		line: () => `shared errors ${change(ratio("shared", "series"))}`,
	},
	{ optional: true, label: "Sensor faults", hint: "Share of visible faulty sensors flagged on the Sensor faults set (probability of a fault above 50 %); a fault is visible when it changes a reading by more than two storage steps (2/65535 of h). Second line: share of healthy sensors flagged on Series, which has no faults. Details in the Faults tab.", value: () => share(val(last(), "faults", "fault.found")), state: () => level(val(last(), "faults", "fault.found"), 0.8, 0.6), line: () => `false alarms ${share(val(last(), "series", "fault.alarm"), 1)}` },
	{
		optional: true, label: "Shared errors", hint: "Share of the present shared errors (offset, gain, baseline drift, clock rate, detection limit) detected on the Shared errors set (probability above 50 %). Second line: share of the absent ones flagged on the same set. A gain resembles a change of h and t and is often missed. Details in the Faults tab.",
		value: () => share(val(last(), "shared", "shared.found")),
		state: () => worst(level(val(last(), "shared", "shared.found"), 0.7, 0.5), level(val(last(), "shared", "shared.alarm"), 0.05, 0.1, true)),
		line: () => `false alarms ${share(val(last(), "shared", "shared.alarm"), 1)}`,
	},
	{
		optional: true, label: "Other laws", hint: "Share of the blatant held-out snapshots (Local bump, Reversed in time) flagged as another law (probability above 50 %); a snapshot counts as blatant when it rises along x or falls over time by at least 10 times its noise level, which no p(x) allows. Second line: the subtle held-out laws (Transport, Logistic growth), whose misses include snapshots that another p(x) explains, and the share of Standard snapshots flagged although they follow the p-Laplacian.",
		value: () => share(mean(["bump", "reversed"].map(k => val(last(), k, "law.blatant")))),
		state: () => worst(level(mean(["bump", "reversed"].map(k => val(last(), k, "law.blatant"))), 0.95, 0.8), level(val(last(), "standard", "law.alarm"), 0.02, 0.05, true)),
		line: () => `subtle ${share(mean(["transport", "growth"].map(k => val(last(), k, "law.found"))))} · alarms ${share(val(last(), "standard", "law.alarm"), 1)}`,
	},
	{
		optional: true, label: "Range guard", hint: "Share of the h outside set flagged as outside the trained h range 0.03–30; the guard reads h from the latest reading moved to the middle of the trained range, which the scaling of the p-Laplacian permits. Second line: the p outside set, many of whose snapshots fit an exponent inside the trained 2.3–12 just as well, and the share of Standard snapshots flagged. Each checkpoint sets both limits so that each guard flags 0.5 % of the calibration mix.",
		value: () => share(val(last(), "h_out", "range.found")),
		state: () => worst(level(val(last(), "h_out", "range.found"), 0.85, 0.6), level(val(last(), "standard", "range.alarm"), 0.02, 0.05, true)),
		line: () => `p ${share(val(last(), "p_out", "range.found"))} · alarms ${share(val(last(), "standard", "range.alarm"), 1)}`,
	},
	{
		label: "Training loss", hint: "Sum of every head except the joint head and the two fault heads (type and size) on the training batch; second line: Standard. The chart marks show where training batches start to include series, mixed noise, shared errors or faults.",
		value: () => fmt.num(model.train?.loss, 4),
		line: (row, st) => `test ${fmt.num(val(last(), "standard", "loss"), 4)}${st.params ? ` · ${(st.params / 1e6).toFixed(1)} M` : ""}`,
	},
];

const train = row => row.kind === "train";
const charts = [
	{ title: "Test sets", hint: "p(x) error and jump score per test set; Sets picks the sets, a click on a chip hides one; dashed: the table fit on Standard. Marks: hover for events such as a branch or a change of the training data.", wide: true, mount(el) {
		const bar = h("div", { class: "set-bar" }), grid = h("div", { class: "grid" });
		el.append(bar, grid);
		new Board(grid, bar, () => [targetCharts(TARGETS[0])[0], targetCharts(TARGETS[1])[0]], ["main"], { nested: true });
	} },
	{ title: "Loss", hint: "sum of every head except the joint head and the two fault heads (type and size), which have their own lines under Loss per output; training on random batches with the raw weights; Standard with the averaged weights and with the raw ones; evaluations use whichever has the lower loss on the calibration mix, a fixed set from the training distribution", series: [{ key: "loss", label: "training" }, { key: "test", label: "Standard, averaged", get: r => r["ema.loss"] ?? (r["raw.loss"] != null && r.averaged !== 0 ? r["sets.standard.loss"] : null), smooth: false, dots: true }, { key: "raw.loss", label: "Standard, raw", smooth: false, dots: true }] },
	{ title: "Playground flexes: p(x) error", filter: row => row.kind === "eval", smooth: false, log: true, format: v => fixed(v, 3), hint: "median p(x) error behind the front, averaged over the Playground flexes inside the training distribution and beyond it, observed exactly as the Playground shows them (same field, time, samples and noise); clean cases where the network is sharp, so a rise is a real loss of accuracy; the stated series give the network the true h and t, which a network that uses facts well MUST NOT score worse on; click a flex to show it alone", series: [
		{ key: "flex.inside.field", label: `inside training (${FLEX.flexes.filter(f => !f.beyond).length})`, smooth: false, dots: true },
		{ key: "flex.beyond.field", label: `beyond training (${FLEX.flexes.filter(f => f.beyond).length})`, smooth: false, dots: true },
		{ key: "flex_told.inside.field", label: "inside, true h and t stated", smooth: false, dots: true },
		{ key: "flex_told.beyond.field", label: "beyond, true h and t stated", smooth: false, dots: true },
		...FLEX.flexes.map((f, i) => ({ key: `flex.case${i}.field`, label: `${i + 1}. ${f.name}`, smooth: false, dots: true, on: false }))] },
	{ title: "Gain from earlier readings", filter: row => row.kind === "eval", smooth: false, hint: "median error on Series against the same snapshots with the latest reading alone (Latest reading), in percent; below 0 the earlier readings help", format: v => `${v > 0 ? "+" : ""}${fmt.num(v, 2)} %`, series: [
		{ key: "gain.field", label: "p(x)", smooth: false, dots: true, get: r => { const a = r["sets.series.field"], b = r["sets.latest.field"]; return a == null || !(b > 0) ? null : 100 * (a / b - 1); } },
		{ key: "gain.t", label: "t", smooth: false, dots: true, get: r => { const a = r["sets.series.t"], b = r["sets.latest.t"]; return a == null || !(b > 0) ? null : 100 * (a / b - 1); } }] },
	{ title: "Other laws", filter: row => row.kind === "eval", smooth: false, yMin: 0, yMax: 1.02, format: v => share(v, 1), hint: "share flagged as another law (probability above 50 %): blatant held-out snapshots, which break a p-Laplacian invariant by at least 10 noise levels (goal: all), the subtle held-out laws, some of whose snapshots fit another p(x), the trained laws, and false alarms on Standard (goal: none); the mark shows where training batches start to include other laws", series: [
		{ key: "law.blatant", label: "blatant held out", smooth: false, dots: true, get: r => mean(["bump", "reversed"].map(k => val(r, k, "law.blatant"))) },
		{ key: "law.subtle", label: "subtle held out", smooth: false, dots: true, get: r => mean(["transport", "growth"].map(k => val(r, k, "law.found"))) },
		{ key: "law.trained", label: "trained laws", smooth: false, dots: true, get: r => val(r, "laws", "law.found") },
		{ key: "law.alarm", label: "Standard alarms", smooth: false, dots: true, get: r => val(r, "standard", "law.alarm") }] },
	{ title: "Range guard", filter: row => row.kind === "eval", smooth: false, yMin: 0, yMax: 1.02, format: v => share(v, 1), hint: "share flagged as outside the trained ranges: the h outside set (goal: all but snapshots near the edge), the p outside set (many of its snapshots fit an exponent inside 2.3–12 just as well) and false alarms on Standard (goal: about 1 %)", series: [
		{ key: "range.h", label: "h outside found", smooth: false, dots: true, get: r => val(r, "h_out", "range.found") },
		{ key: "range.p", label: "p outside found", smooth: false, dots: true, get: r => val(r, "p_out", "range.found") },
		{ key: "range.alarm", label: "Standard alarms", smooth: false, dots: true, get: r => val(r, "standard", "range.alarm") }] },
	{ title: "Loss per output", log: true, filter: train, hint: "click an output to show it; jump and arrival heads are yes/no heads", series: OUTPUTS.map(k => ({ key: "parts." + k, label: OUTPUT_NAMES[k] ?? k.replaceAll("_", " "), on: ["field", "h", "t", "sigma", "kind"].includes(k) })) },
	{ title: "Gradient norm", log: true, filter: train, hint: "before clipping at 1; spikes mean instability", series: [{ key: "grad", label: "norm" }] },
	{ title: "Training fields versus test fields", filter: row => row.kind === "eval", hint: "loss on snapshots of fields in the training bank and of fresh fields; a widening gap means the network memorizes the bank", series: [{ key: "test", label: "fresh fields (Standard)", get: r => r["sets.standard.loss"], smooth: false, dots: true }, { key: "seen.loss", label: "training-bank fields", smooth: false, dots: true }] },
	{ title: "Time per step", fold: true, filter: train, hint: "milliseconds per step on the GPU timeline: sampling the batch, forward and backward passes, clipping, optimizer and averaging; the total minus their sum is time the GPU waited for Python, the fresh-field queue or the logs", format: v => fmt.num(v, 3) + " ms", series: [{ key: "ms.step", label: "total" }, { key: "ms.data", label: "data" }, { key: "ms.model", label: "model" }, { key: "ms.update", label: "update" }] },
];

function targetCharts(t) {
	const setSeries = path => sets().map((k, i) => ({ key: k, label: title(k), color: tone(i), get: r => val(r, k, path) }));
	if (t.kind === "score") return [{ title: "Jump detection: F1 score", note: "Higher is better; the dashed line is the table fit on Standard.", yMin: 0, yMax: 1.02, format: v => fixed(v, 2), fit: t.key, series: setSeries("jumps") }];
	if (t.kind === "share") return [{ title: "Arrived: share classified correctly", note: "Whether the front has already reached x = 1; the dashed line is the table fit on Standard.", yMin: 0.5, yMax: 1.005, format: v => share(v, 1), fit: t.key, series: setSeries("arrived") }];
	if (t.kind === "class") return [
		{ title: "Noise type: share correct", note: "Snapshots whose noise family is a trained class; sets with only held-out families have no value.", yMin: 0, yMax: 1.02, format: v => share(v, 1), series: setSeries("kind.accuracy") },
		{ title: "Noise type: share classified unknown", note: "High on sets whose families are held out, low elsewhere; the unknown class never saw these families.", yMin: 0, yMax: 1.02, format: v => share(v, 1), series: setSeries("kind.unknown") },
		{ title: "Share below the confidence threshold", note: "The alternative to the unknown class: the largest trained-class probability falls below the value that flags 5 % of the calibration mix (dashed).", yMin: 0, yMax: 1.02, format: v => share(v, 1), refs: [{ y: 0.05, label: "5 %", color: "muted" }], series: setSeries("kind.flagged") },
	];
	const unit = t.kind === "abs" ? "" : " in decades (1 = a factor 10)";
	const out = [
		{ title: `${t.name}: median error`, note: `Lower is better${unit}; the dashed line is the table fit on Standard.`, log: true, format: v => showError(t.kind, v), fit: t.key, series: setSeries(t.key) },
		{ title: `${t.name}: 90 % range coverage`, note: "Share of true values inside the 90 % range; the dashed line marks 90 %.", yMin: 0, yMax: 1.02, format: v => share(v, 1), refs: [{ y: 0.9, label: "90 %", color: "muted" }], series: setSeries("cover." + t.key) },
		{ title: `${t.name}: width of the 90 % range`, note: `Median width${unit}; narrow ranges with correct coverage are the goal.`, log: true, format: v => fmt.num(v, 3), series: setSeries("width." + t.key) },
	];
	if (t.key === "field") out.push(
		{ title: "Error in p(x) ahead of the front", note: "The data carry no information about p there, so this stays near the spread of the training range.", log: true, format: v => showError("abs", v), series: setSeries("field_ahead") },
		{ title: "Whole p(x) curve inside the curve-wide band", note: "Share of curves that lie inside the band at all 64 points; the band level is set on the calibration mix so that 90 % of its curves fit.", yMin: 0, yMax: 1.02, format: v => share(v, 1), refs: [{ y: 0.9, label: "90 %", color: "muted" }], series: setSeries("curve.calibrated") },
		{ title: "Joint score", note: "Mean negative log density of the true field parameters, h and t under the joint head; lower is better. Sets whose fields lie outside the prior's family have no value.", format: v => fmt.num(v, 3), series: setSeries("joint") });
	return out;
}

const testsTab = {
	id: "tests",
	label: "Test sets",
	short: "Tests",
	mount(panel) {
		this.version = -1;
		this.target = "field";
		this.errors = new Table();
		this.cover = new Table();
		this.strong = new Table();
		this.posterior = new Table();
		this.strongNote = h("p", { class: "note" });
		this.headroom = new Table();
		this.headroomNote = h("p", { class: "note" });
		this.exact = new Table();
		this.exactNote = h("p", { class: "note" });
		this.posteriorNote = h("p", { class: "note" });
		this.calibration = new Table();
		this.strata = Object.fromEntries(STRATA.map(([key]) => [key, new Table("kit compact")]));
		this.strataNote = h("p", { class: "note" });
		this.pit = h("div", { class: "scroll" });
		this.checks = new Table();
		this.checksNote = h("p", { class: "note" });
		this.kinds = new Table();
		this.classes = new Table();
		this.classesNote = h("p", { class: "note" });
		this.placement = new Table("kit compact");
		this.placementTiers = new Table("kit compact");
		this.placementNote = h("p", { class: "note" });
		this.scatter = h("div");
		const bar = h("div", { class: "set-bar" }), grid = h("div", { class: "grid" });
		this.board = new Board(grid, bar, key => targetCharts([...TARGETS, ARRIVED, NOISE_TYPE].find(t => t.key === key)), [this.target]);
		const targets = [...TARGETS, ARRIVED, NOISE_TYPE].map(t => [t.key, t.name]);
		this.verdicts = Object.fromEntries(["field", "cover", "bench", "kind", "best", "speed"].map(k => [k, h("li", null, h("i"), h("span"))]));
		this.score = new Table("kit score");
		this.open = new Set(load(OPEN) ?? ["trained"]);
		this.score.el.addEventListener("click", e => {
			const tr = e.target.closest("tbody tr"), g = tr && this.groups?.[[...tr.parentNode.children].indexOf(tr)];
			if (!g) return;
			if (!this.open.delete(g)) this.open.add(g);
			store(OPEN, [...this.open]);
			frame(() => this.scoreTable(last(), sets()));
		});
		this.bench = new Table("kit score");
		this.benchNote = h("p", { class: "note" });
		this.seriesVerdicts = Object.fromEntries(["gain", "long", "logspaced", "brief", "span"].map(k => [k, h("li", null, h("i"), h("span"))]));
		this.seriesNote = h("p", { class: "note" });
		this.history = new Table("kit compact");
		this.span = new Table("kit compact");
		const fold = (summary, ...kids) => h("details", { class: "fold" }, h("summary", { text: summary }), h("div", { class: "stack" }, ...kids));
		const H = {
			series: "Series hold 2–16 readings of up to 128 samples in all. Gain: median error on Series against the same snapshots reduced to their latest reading (the Latest reading set); negative means the earlier readings help. Held-out series sets against Series: 32–64 readings, log-spaced readings, windows of 0.0005–0.005 and of 5–20 hit times. Tables: Series by reading count and by window length; grey: the same snapshots with the latest reading alone.",
			glance: "Latest evaluation. Colours compare with the table fit, the nearest stored training snapshot, on the same set (green: at least 10 % lower error) and, for the 90 % range, with its target (green: 85–95 % of true values inside).",
			bench: "The fit receives neither the true noise level nor the training prior: piecewise-constant p with free breaks, h and t by robust least squares with the solver in the loop, the noise level estimated from the samples, the number of breaks by BIC, the 90 % range from the Gauss-Newton covariance. Prior median p = 7.15 ignores the samples. Ratio: network over fit, p(x) error, 90 % bootstrap interval. Start Solver baselines in the Jobs tab.",
			errors: "Median error of the network; grey: the table fit on the first snapshots of the same set, on the latest reading of series. Jump detection is an F1 score, higher is better.",
			cover: "An honest network holds close to 90 %. Far below means overconfident; near 100 % with wide ranges means too cautious.",
			kinds: "Correct: share with a trained family whose most probable class is that family. Unknown: share whose most probable class is Unknown, trained only on a separate pool. Threshold: share whose largest trained-class probability is below the value that flags 5 % of the calibration mix. High on held-out families, low elsewhere.",
			calibration: "Coverage of the 50, 90 and 95 % ranges. Whole curve: share of p(x) curves inside the curve-wide band everywhere (grey: pointwise band). PIT distance: largest gap between the predicted CDF at the truth and uniform, 0 is ideal (grey: t and h). Joint score: mean negative log density under the joint head.",
			strata: "Coverage and error by condition: Standard for noise, samples, time and slope; Series for readings and window; Standard (one family) and Mixed noise (two or three) for noise families; Shared errors for each shared error, where a snapshot with several counts in each row. Grey: width of the 90 % range. Ahead of the front and at |u′| near 1 wide ranges are correct.",
			pit: "Share of true values in each tenth of the predicted distribution; honest is 10 % everywhere (dashed). U shape: overconfident; hump: too cautious; slope: bias.",
			exact: "Constant-p snapshots: one constant exponent, no jumps, Gaussian noise. Grids over p, log t and log h refined until the quantiles settle give the exact posterior; a valid one holds about 90 % in its 90 % range. The network is told the same facts. Log-score gap: exact minus network log density at the truth, binned like the network's heads, in nats per snapshot; 0 is the best a network can reach. Top: against the posterior smoothed like the training targets; grey: against the sharp posterior. Errors: network; grey: exact. Start Exact posterior ladder in the Jobs tab.",
			headroom: "Every stored training snapshot weighted by how well it explains the samples, noise level unknown. Only where many fit (ESS ≥ 100) is the weighted median the lowest expected error of any method. Top: network; grey: bank posterior. Start Bank posterior in the Jobs tab.",
			strong: "The fit with free breaks with the true noise level. Top: network; grey: fit. Ratio: network over fit, p(x) error, 90 % bootstrap interval.",
			posterior: "Standard fields with Gaussian noise. Sequential Monte Carlo under the full training prior with the true noise level, tempered from prior draws per jump count; no network. A valid sampler holds about 90 % in its 90 % range; then its error bounds every method with the same knowledge. Proposal ESS: effective share of the network's joint samples weighted by prior times likelihood.",
			checks: "Joint samples solved by the solver; residuals in units of the network's σ(x). Flagged: median residual above the 95 % value on the calibration set; about 5 % on training data.",
			placement: "Hidden truths: Sensor tiers fields observed by 8 fixed sensors over 4 readings, before or after arrival, with low (0.3 %) or high (3 %) Gaussian noise, tier labels known or unknown. The search sees only the network's draws. Its purchases, random purchases, cheap sensors on an even grid and one expensive sensor where the p(x) range is widest are then placed under the true field at equal budget. Table: mean change at the horizon over the cases; joint log score up and errors down is better; coverage with the purchases. Scatter: predicted against realized joint log-score gain of the search, one dot per case and budget; the dashed line marks equality. Lower table: share of the spent budget on expensive sensors by condition. Start Sensor placement check in the Jobs tab.",
		};
		panel.append(
			card("At a glance", H.glance, h("ul", { class: "verdicts" }, Object.values(this.verdicts)), scroll(this.score)),
			card("Benchmark without oracle knowledge", H.bench, this.benchNote, scroll(this.bench)),
			card("Series", H.series, h("ul", { class: "verdicts" }, Object.values(this.seriesVerdicts)), this.seriesNote,
				h("div", { class: "strata" }, h("div", null, h("h4", { text: "By reading count" }), scroll(this.history)), h("div", null, h("h4", { text: "By window / hit time" }), scroll(this.span)))),
			h("div", { class: "stack", style: { gap: "10px" } }, h("div", { class: "row" }, seg(targets, this.target, key => frame(() => this.board.show([key])))), bar),
			grid,
			fold("Errors and 90 % ranges", card("Median error", H.errors, scroll(this.errors)), card("90 % range holds the truth", H.cover, scroll(this.cover))),
			fold("Noise type", card("Noise type and unknown data", H.kinds, scroll(this.kinds)), card("Noise type by class", null, this.classesNote, scroll(this.classes))),
			fold("Calibration", card("Calibration by test set", H.calibration, scroll(this.calibration)), card("By condition", H.strata, this.strataNote, h("div", { class: "strata" }, STRATA.map(([key, label]) => h("div", null, h("h4", { text: label }), scroll(this.strata[key]))))), card("Predicted CDF at the truth", H.pit, this.pit)),
			fold("Baselines and checks", card("Exact posterior, constant p", H.exact, this.exactNote, scroll(this.exact)), card("Bank posterior", H.headroom, this.headroomNote, scroll(this.headroom)), card("Solver methods, true noise", H.strong, this.strongNote, scroll(this.strong)), card("Posterior reference", H.posterior, this.posteriorNote, scroll(this.posterior)), card("Network checks", H.checks, this.checksNote, scroll(this.checks)),
				card("Sensor placement", H.placement, this.placementNote, h("div", { class: "strata" }, h("div", null, h("h4", { text: "Realized change at the horizon" }), scroll(this.placement)),
					h("div", null, h("h4", { text: "Predicted against realized gain" }), this.scatter)), h("h4", { text: "Budget on expensive sensors" }), scroll(this.placementTiers))));
	},
	update() {
		if (this.version === model.version) return;
		this.version = model.version;
		this.tables();
	},
	tables() {
		const ev = last(), keys = sets();
		const columns = [TARGETS[0], { key: "field_ahead", name: "p(x) ahead of the front", kind: "abs" }, ...TARGETS.slice(1), ARRIVED];
		const head = (key, tip) => ({ text: title(key), tip });
		this.errors.render(["Test set", ...columns.map(t => t.name)], keys.map(k => [head(k, subtitle(k)),
			...columns.map(t => ({ text: showError(t.kind, val(ev, k, t.key)), alt: showError(t.kind, base(k)[t.key]) }))]));
		const covered = TARGETS.filter(t => COVERED.includes(t.key));
		this.cover.render(["Test set", ...covered.map(t => t.name)], keys.map(k => [head(k, subtitle(k)),
			...covered.map(t => { const w = val(ev, k, "width." + t.key); return { text: share(val(ev, k, "cover." + t.key)), alt: "width " + (t.kind === "abs" ? fixed(w, 3) : factor(w)) }; })]));
		const st = model.files["strong.json"];
		if (!st) {
			text(this.strongNote, "Not computed.");
			this.strong.render([], []);
		} else {
			const step = Object.values(st.sets ?? {})[0]?.network?.step;
			text(this.strongNote, `${st.status === "finished" ? "" : (st.note ?? "") + " · "}step ${step?.toLocaleString() ?? "–"} · ${st.threads} threads`);
			const cols = TARGETS.filter(t => t.key !== "remaining" && t.key !== "sigma" && t.key !== "noise");
			this.strong.render(["Test set", "Snapshots", "Ratio of p(x) errors", ...cols.map(t => t.name), "Time per snapshot"], Object.entries(st.sets ?? {}).map(([k, r]) => [title(k), String(r.count),
				{ text: interval(r.ratio?.field), cls: tint(span(r.ratio?.field)) },
				...cols.map(t => ({ text: showError(t.kind, r.network?.[t.key]), alt: "fit " + showError(t.kind, r.method?.[t.key]) })),
				{ text: duration(r.network?.seconds), alt: "fit " + duration(r.method?.seconds) }]));
		}
		this.headroomTable();
		this.exactTable();
		const m = st?.mcmc, post = m?.method;
		const held = post?.cover?.field;
		const valid = held == null ? "" : ` · 90 % holds ${share(held)}${held < 0.8 || held > 0.98 ? " (not validated)" : ""}`;
		const headroom = (m?.ratio?.field ? ` · network / posterior ${interval(m.ratio.field)}` : "") + (m?.told_ratio?.field ? ` · with the reference facts ${interval(m.told_ratio.field)}` : "");
		text(this.posteriorNote, m ? `${post?.proposal != null ? `proposal ESS ${share(post.proposal)} · ` : ""}${fmt.num(post?.solves, 0)} solves · converged ${share(post?.converged)}${valid}${headroom}` : "Not computed.");
		const cols = [["field", "abs"], ["field_pre", "abs"], ["jumps", "score"], ["h", "pct"], ["t", "fac"], ["front", "abs"]];
		const line = (name, r, cover, time) => [name, ...cols.map(([k, kind]) => showError(kind, r?.[k])), share(cover), duration(time)];
		this.posterior.render(m ? [`Method (${m.count} snapshots)`, "p(x) behind the front", "p(x) before arrival", "Jump detection", "Boundary value h", "Current time t", "Front position", "90 % range of p(x) holds the truth", "Time per snapshot"] : [],
			m ? [line("Posterior reference", post, held, post?.seconds), line("Fit with free breaks, true noise", m.fit, null, null), line("Network", m.network, m.network?.cover?.field, m.network?.seconds),
				...(m.told ? [line("Network with the reference facts", m.told, m.told.cover?.field, m.told.seconds)] : []), line("Prior median p, ignores the samples", m.prior, null, null)] : []);
		this.calibrationTables(ev, keys);
		this.seriesTables(ev);
		this.kindTables(ev, keys);
		this.scoreTable(ev, keys);
		this.benchTable();
		this.placementTables();
	},
};

const PLACEMENT = { search: "Search", random: "Random placement", grid: "Cheap sensors on an even grid", widest: "Expensive at the widest p(x) range" };

testsTab.placementTables = function () {
	const pl = model.files["placement.json"], sum = pl?.summary;
	if (!pl) { text(this.placementNote, "Not computed."); this.placement.render([], []); this.placementTiers.render([], []); this.scatter.replaceChildren(); return; }
	const progress = pl.status === "finished" ? pl.note : `${pl.note ?? ""}`;
	text(this.placementNote, `${progress} · ${pl.cases?.length ?? 0} cases · ${pl.settings?.draws ?? "–"} draws · ${pl.settings?.cells ?? "–"} cells · prices ${pl.settings?.cheap ?? "–"} and ${pl.settings?.expensive ?? "–"}`);
	const budgets = (pl.budgets ?? []).map(String), round = (v, d) => +v.toFixed(d) || 0;
	const signed = (v, d = 3) => v == null ? "–" : `${round(v, d) > 0 ? "+" : round(v, d) < 0 ? "−" : "±"}${Math.abs(round(v, d)).toFixed(d)}`;
	const tone = (v, better, d = 3) => v == null || !round(v, d) ? null : (v > 0) === (better > 0) ? "is-good" : "is-bad";
	this.placement.render(sum ? ["Method", "Budget", "Joint log score", "p(x) error", "t error, decades", "p(x) 90 % holds", "t 90 % holds"] : [],
		sum ? Object.keys(PLACEMENT).flatMap(name => budgets.map(b => { const r = sum.methods?.[name]?.[b] ?? {}; return [PLACEMENT[name], b,
			{ text: signed(r.score, 2), cls: tone(r.score, 1, 2) }, { text: signed(r.field), cls: tone(r.field, -1) }, { text: signed(r.t), cls: tone(r.t, -1) }, share(r.cover), share(r.t_cover)]; })) : []);
	this.placementTiers.render(sum ? ["Condition", ...budgets.map(b => `Budget ${b}`)] : [], sum ? Object.entries(sum.tiers ?? {}).map(([k, row]) => [k,
		...budgets.map(b => { const r = row[b] ?? {}; return { text: share(r.expensive), alt: `${r.bought ?? 0} of ${r.cases ?? 0} cases bought` }; })]) : []);
	this.scatter.replaceChildren(scatterPlot(sum?.scatter ?? []));
};

function scatterPlot(points) {
	const svg = document.createElementNS(SVG, "svg");
	svg.setAttribute("viewBox", "0 0 120 120");
	svg.setAttribute("class", "scatter");
	svg.setAttribute("role", "img");
	svg.setAttribute("aria-label", `${points.length} cases`);
	const all = points.flat().filter(Number.isFinite), lo = Math.min(0, ...all), hi = Math.max(0.1, ...all), span = hi - lo || 1;
	const sx = v => 14 + 100 * (v - lo) / span, sy = v => 106 - 100 * (v - lo) / span;
	const add = (tag, attrs, content) => { const el = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v); if (content) el.textContent = content; svg.append(el); return el; };
	add("line", { x1: sx(lo), y1: sy(lo), x2: sx(hi), y2: sy(hi), class: "diag" });
	add("line", { x1: sx(lo), y1: sy(0), x2: sx(hi), y2: sy(0), class: "axis" });
	add("line", { x1: sx(0), y1: sy(lo), x2: sx(0), y2: sy(hi), class: "axis" });
	add("text", { x: 64, y: 118, "text-anchor": "middle" }, "predicted gain, nats");
	add("text", { x: 4, y: 56, transform: "rotate(-90 4 56)", "text-anchor": "middle" }, "realized gain, nats");
	add("text", { x: sx(hi), y: sy(0) + 7, "text-anchor": "end" }, hi.toFixed(1));
	add("text", { x: sx(0) + 2, y: sy(hi) + 4 }, hi.toFixed(1));
	for (const [a, b] of points) add("circle", { cx: sx(a), cy: sy(b), r: 1.8 }).append(Object.assign(document.createElementNS(SVG, "title"), { textContent: `predicted ${a.toFixed(2)} · realized ${b.toFixed(2)} nats` }));
	return svg;
}

const SCORE = [["field", "p(x) error", "abs"], ["jumps", "Jumps (F1)", "score"], ["h", "h error", "pct"], ["t", "t error", "fac"], ["front", "Front error", "abs"]];
const median = values => { const v = values.filter(Number.isFinite).sort((a, b) => a - b); return v.length ? v[Math.floor((v.length - 1) / 2)] : null; };

function verdict(li, state, line) {
	attr(li, "data-state", state);
	text(li.lastChild, line);
}

const BENCH_METHODS = [["network", "Network"], ["method", "Fit with free breaks, estimated noise"], ["prior", "Prior median p, ignores the samples"]];
const BENCH_SCORE = [...SCORE.slice(0, 1), ["field_pre", "p(x) before arrival", "abs"], ...SCORE.slice(1)];
const interval = q => q ? `${q[1].toFixed(2)} (${q[0].toFixed(2)}–${q[2].toFixed(2)})` : "–";
const span = q => q ? (q[2] < 1 ? "good" : q[0] > 1 ? "bad" : "warn") : null;

const SERIES_HELD = [["long", "Long series (32–64 readings)"], ["logspaced", "Log-spaced readings"], ["brief", "Very short windows"], ["span", "Very long windows"]];

testsTab.seriesTables = function (ev) {
	const v = (k, path) => val(ev, k, path);
	const against = (k, ref, path, kind = "abs") => { const a = v(k, path), b = v(ref, path); return a == null || b == null ? null : better(kind, a, b); };
	const gain = against("series", "latest", "field");
	verdict(this.seriesVerdicts.gain, gain == null ? null : gain <= 0.9 ? "good" : gain <= 1.0 ? "warn" : "bad",
		gain == null ? "Earlier readings: waiting" : `Earlier readings: p(x) error ${change(gain)} · t error ${change(against("series", "latest", "t", "fac"))} against the latest reading alone`);
	for (const [key, label] of SERIES_HELD) {
		const r = against(key, "series", "field");
		verdict(this.seriesVerdicts[key], r == null ? null : level(r, 1.1, 1.3, true),
			r == null ? `${label}: waiting` : `${label}: p(x) error ${change(r)} · t error ${change(against(key, "series", "t", "fac"))} against Series · 90 % range holds ${share(v(key, "cover.field"))}`);
	}
	const cal = model.files["calibration.json"], strata = cal?.strata ?? {};
	text(this.seriesNote, strata.history ? `step ${cal.step.toLocaleString()}` : "Waiting for an evaluation with Series and Latest reading.");
	const ratio = (a, b) => a == null || b == null || !(b > 0) ? null : a / b;
	const head = ["Condition", "Snapshots", "p(x) error", "Gain", "t error", "Gain", "p(x) range holds"];
	const rows = list => (list ?? []).map(r => {
		const a = r.series ?? {}, b = r.latest ?? {}, pf = ratio(a.error, b.error), pt = ratio(a.t_error, b.t_error);
		const tone = x => tint(x == null ? null : x <= 0.9 ? "good" : x <= 1.0 ? "warn" : "bad");
		return [r.label, (a.count ?? 0).toLocaleString(), { text: fixed(a.error, 3), alt: "latest " + fixed(b.error, 3) }, { text: change(pf), cls: tone(pf) },
			{ text: factor(a.t_error), alt: "latest " + factor(b.t_error) }, { text: change(pt), cls: tone(pt) }, share(a.field)];
	});
	this.history.render(strata.history ? head : [], rows(strata.history));
	this.span.render(strata.span ? head : [], rows(strata.span));
};

testsTab.benchTable = function () {
	const bench = model.files["strong.json"]?.bench ?? {}, keys = Object.keys(bench), body = [], ratios = [];
	for (const k of keys) {
		const r = bench[k];
		body.push({ section: `${title(k)} · ${r.count} snapshots` });
		for (const [method, label] of BENCH_METHODS) {
			const m = r[method] ?? {};
			body.push([label, ...BENCH_SCORE.map(([key, , kind]) => {
				const v = m[key];
				return { text: showError(kind, v), cls: method === "network" ? tint(versus(kind, v, r.method?.[key])?.state) : null };
			}), { text: share(m.cover?.field), cls: tint(honest(m.cover?.field)) }, duration(m.seconds)]);
		}
		body.push(["Ratio of p(x) errors, network over fit", { text: interval(r.ratio?.field), cls: tint(span(r.ratio?.field)) },
			{ text: interval(r.ratio?.field_pre), cls: tint(span(r.ratio?.field_pre)) }, ...BENCH_SCORE.slice(2).map(() => ""), "", ""]);
		if (r.ratio?.field) ratios.push([k, r.ratio.field]);
	}
	this.bench.render(keys.length ? ["Method", ...BENCH_SCORE.map(([, label]) => label), "p(x) range holds", "Time per snapshot"] : [], body);
	text(this.benchNote, keys.length ? `step ${bench[keys[0]].network?.step?.toLocaleString() ?? "–"}` : "Not computed.");
	if (ratios.length) {
		const states = ratios.map(([, q]) => span(q));
		verdict(this.verdicts.bench, states.includes("bad") ? "bad" : states.includes("warn") ? "warn" : "good", `Network / fit without oracle, p(x): ${ratios.map(([k, q]) => `${title(k)} ${interval(q)}`).join(", ")}`);
	} else verdict(this.verdicts.bench, null, "Network / fit without oracle: not computed");
};

const OPEN = "plap.groups";
const weakest = (members, badness) => members.map(k => [k, badness(k)]).filter(([, b]) => b != null && Number.isFinite(b)).reduce((a, b) => b[1] > a[1] ? b : a, [null, -Infinity])[0];

testsTab.scoreTable = function (ev, keys) {
	const names = { ...GROUPS, held: "Held out" }, body = [], groups = [];
	const error = (k, key, kind, alt) => { const v = val(ev, k, key), c = versus(kind, v, base(k)[key]); return { text: showError(kind, v), cls: tint(c?.state), alt: alt(c?.text ?? "") }; };
	const cover = (k, alt = "") => ({ text: share(val(ev, k, "cover.field")), cls: tint(honest(val(ev, k, "cover.field"))), alt });
	const typed = k => tests()[k]?.unknown ? "kind.unknown" : "kind.accuracy";
	const noise = (k, alt) => tests()[k]?.unknown ? { text: share(val(ev, k, "kind.unknown")) + " unknown", alt: alt ?? share(val(ev, k, "kind.flagged")) + " below threshold" }
		: { text: share(val(ev, k, "kind.accuracy")) + " correct", alt: alt ?? "" };
	const lawBad = k => { const found = val(ev, k, "law.blatant") ?? val(ev, k, "law.found"); return found != null ? 1 - found : val(ev, k, "law.alarm"); };
	const law = (k, alt) => {
		const found = val(ev, k, "law.found"), blatant = val(ev, k, "law.blatant"), alarm = val(ev, k, "law.alarm");
		if (found != null) return blatant != null ? { text: share(blatant) + " found", cls: tint(level(blatant, 0.95, 0.8)), alt: alt ?? `blatant ${share(val(ev, k, "law.evident"))} of the set · all ${share(found)}` }
			: { text: share(found) + " found", alt: alt ?? "" };
		return { text: alarm == null ? "–" : share(alarm, 1) + " flagged", cls: tint(level(alarm, 0.02, 0.05, true)), alt: alt ?? "" };
	};
	const rangeBad = k => { const found = val(ev, k, "range.found"); return found != null ? 1 - found : val(ev, k, "range.alarm"); };
	const range = (k, alt) => {
		const found = val(ev, k, "range.found"), alarm = val(ev, k, "range.alarm");
		if (found != null) return { text: share(found) + " found", cls: k === "h_out" ? tint(level(found, 0.85, 0.6)) : null, alt: alt ?? "" };
		return { text: alarm == null ? "–" : share(alarm, 1) + " flagged", cls: tint(level(alarm, 0.02, 0.05, true)), alt: alt ?? "" };
	};
	const summary = (name, members) => {
		const pick = badness => weakest(members, badness), named = (k, cell) => k == null ? "–" : cell(k, title(k));
		return [{ text: `▸ ${name}`, alt: `${members.length} sets · weakest per column`, cls: "toggle" },
			...SCORE.map(([key, , kind]) => named(pick(k => { const v = val(ev, k, key), b = base(k)[key]; if (v == null || b == null) return null; const r = better(kind, v, b); return kind === "score" ? -r : r; }),
				(k, t) => error(k, key, kind, () => t))),
			named(pick(k => { const v = val(ev, k, "cover.field"); return v == null ? null : Math.abs(v - 0.9); }), cover),
			named(pick(k => { const v = val(ev, k, typed(k)); return v == null ? null : -v; }), noise),
			named(pick(lawBad), law),
			named(pick(rangeBad), range)];
	};
	for (const g of Object.keys(names)) {
		const members = keys.filter(k => groupOf(k) === g);
		if (!members.length) continue;
		const open = this.open.has(g);
		body.push(open ? { section: `▾ ${names[g]}` } : summary(names[g], members));
		groups.push(g);
		if (open) for (const k of members) {
			body.push([title(k), ...SCORE.map(([key, , kind]) => error(k, key, kind, c => c)), cover(k), noise(k), law(k), range(k)]);
			groups.push(null);
		}
	}
	this.groups = groups;
	this.score.render(ev ? ["Test set", ...SCORE.map(([, label]) => label), "p(x) range holds", "Noise type", "Other law", "Range guard"] : [], ev ? body : []);
	const us = ev?.speed_us, fit = base("standard").ms;
	verdict(this.verdicts.speed, us == null ? null : "info", us == null ? "Speed: waiting" : `Speed: network ${duration(us / 1e6)} per snapshot · table fit ${fit == null ? "–" : duration(fit / 1e3)}`);
	const ratios = keys.map(k => [k, better("abs", val(ev, k, "field"), base(k).field)]).filter(([, r]) => r != null && Number.isFinite(r));
	if (ratios.length) {
		const [worst, r] = ratios.reduce((a, b) => b[1] > a[1] ? b : a), wins = ratios.filter(([, x]) => x <= 0.9).length;
		const pct = x => `${x > 1 ? "+" : "−"}${Math.abs(Math.round(100 * (x - 1)))} %`;
		verdict(this.verdicts.field, r <= 0.9 ? "good" : r <= 1.1 ? "warn" : "bad", `p(x) vs fit: better on ${wins}/${ratios.length} · median ${pct(median(ratios.map(([, x]) => x)))} · weakest ${title(worst)} ${pct(r)}`);
	} else verdict(this.verdicts.field, null, "p(x): waiting");
	const covers = keys.map(k => [k, val(ev, k, "cover.field")]).filter(([, v]) => v != null);
	if (covers.length) {
		const fine = covers.filter(([, v]) => honest(v) === "good").length, [low, lv] = covers.reduce((a, b) => b[1] < a[1] ? b : a), [high, hv] = covers.reduce((a, b) => b[1] > a[1] ? b : a);
		const state = covers.every(([, v]) => honest(v) === "good") ? "good" : covers.every(([, v]) => honest(v) !== "bad") ? "warn" : "bad";
		verdict(this.verdicts.cover, state, `p(x) 90 % range: honest on ${fine}/${covers.length} · lowest ${title(low)} ${share(lv)} · highest ${title(high)} ${share(hv)}`);
	} else verdict(this.verdicts.cover, null, "90 % range: waiting");
	const novelSets = novel(), acc = val(ev, "standard", "kind.accuracy");
	verdict(this.verdicts.kind, acc == null ? null : "info", acc == null ? "Noise type: no head" : `Noise type: ${share(acc)} correct · held-out families ${share(mean(novelSets.map(k => val(ev, k, "kind.unknown"))))} unknown, ${share(mean(novelSets.map(k => val(ev, k, "kind.flagged"))))} flagged`);
	const hr = model.files["headroom.json"], top = hr?.bins?.find(b => b.hi == null);
	if (hr?.status === "finished" && top?.network?.field != null) {
		const q = top.network.field / top.posterior.field;
		verdict(this.verdicts.best, q <= 1.05 ? "good" : q <= 1.2 ? "warn" : "bad", `Best possible (ESS ≥ 100): p(x) ${showError("abs", top.network.field)} vs posterior ${showError("abs", top.posterior.field)}`);
	} else verdict(this.verdicts.best, null, hr ? `Bank posterior: ${hr.note ?? "running"}` : "Bank posterior: not computed");
};

testsTab.kindTables = function (ev, keys) {
	const any = keys.some(k => val(ev, k, "kind.unknown") != null);
	this.kinds.render(any ? ["Test set", "Split", "Noise type correct", "Classified unknown", "Below the confidence threshold"] : [], any ? keys.map(k => [
		{ text: title(k), alt: tests()[k]?.unknown ? "held-out noise families" : "" }, tests()[k]?.split ?? "–",
		share(val(ev, k, "kind.accuracy"), 1), share(val(ev, k, "kind.unknown"), 1), share(val(ev, k, "kind.flagged"), 1)]) : []);
	const cal = model.files["calibration.json"], rows = cal?.classes ?? [];
	text(this.classesNote, rows.length ? `Standard · step ${cal.step.toLocaleString()} · threshold ${fixed(cal.threshold, 3)}` : "Not computed.");
	this.classes.render(rows.length ? ["Class", "Snapshots", "Correct", "Classified unknown", "Below the threshold", "Most frequent other answer"] : [], rows.map(r => [r.label, r.count.toLocaleString(), share(r.correct, 1), share(r.unknown, 1), share(r.flagged, 1), `${r.other} ${share(r.other_share)}`]));
};

const STRATA = [["noise", "Noise / h"], ["samples", "Samples"], ["time", "Time / hit time"], ["slope", "Slope |u′| (points)"], ["readings", "Readings (Series)"], ["window", "Window / hit time (Series)"], ["families", "Noise families (Standard, Mixed noise)"], ["shared", "Shared error (Shared errors)"]];
const LEVEL_NAMES = [["field", "p(x)"], ["t", "t"], ["h", "h"], ["noise", "noise"], ["sigma", "σ(x)"]];
const SVG = "http://www.w3.org/2000/svg";


function bars(shares) {
	const svg = document.createElementNS(SVG, "svg");
	const top = Math.max(0.2, ...shares), y = v => 29 - 28 * v / top;
	svg.setAttribute("viewBox", "0 0 100 30");
	svg.setAttribute("class", "bars");
	svg.setAttribute("role", "img");
	svg.setAttribute("aria-label", shares.map(v => share(v)).join(", "));
	shares.forEach((v, i) => {
		const r = document.createElementNS(SVG, "rect");
		for (const [k, value] of [["x", i * 10 + 1], ["y", y(v)], ["width", 8], ["height", 29 - y(v)]]) r.setAttribute(k, value);
		svg.append(r);
	});
	const ref = document.createElementNS(SVG, "line");
	for (const [k, value] of [["x1", 0], ["x2", 100], ["y1", y(0.1)], ["y2", y(0.1)]]) ref.setAttribute(k, value);
	svg.append(ref);
	return svg;
}

testsTab.calibrationTables = function (ev, keys) {
	const levels = (k, name) => { const v = [val(ev, k, `levels.50.${name}`), val(ev, k, `cover.${name}`), val(ev, k, `levels.95.${name}`)]; return v.every(x => x == null) ? "–" : v.map(x => x == null ? "–" : (100 * x).toFixed(0)).join(" · ") + " %"; };
	this.calibration.render(["Test set", ...LEVEL_NAMES.map(([, n]) => `${n} at 50 · 90 · 95 %`), "Whole curve inside", "PIT distance of p(x)", "Joint score"], keys.map(k => [
		{ text: title(k), tip: subtitle(k) }, ...LEVEL_NAMES.map(([name]) => levels(k, name)),
		{ text: share(val(ev, k, "curve.calibrated")), alt: "pointwise band " + share(val(ev, k, "curve.pointwise")) },
		{ text: fixed(val(ev, k, "ks.field"), 3), alt: `t ${fixed(val(ev, k, "ks.t"), 3)} · h ${fixed(val(ev, k, "ks.h"), 3)}` },
		fixed(val(ev, k, "joint"), 2)]));
	const cal = model.files["calibration.json"];
	text(this.strataNote, cal ? `step ${cal.step.toLocaleString()} · curve band ${share(cal.level, 1)}` : "Waiting.");
	for (const [key] of STRATA) {
		const rows = cal?.strata?.[key] ?? [];
		const typed = rows.some(r => r.kind != null);
		this.strata[key].render(rows.length ? ["Condition", key === "slope" ? "Points" : "Snapshots", "p(x) inside", "p(x) error", "t inside", "h inside", ...(typed ? ["noise type correct"] : [])] : [], rows.map(r => [r.label, (key === "slope" ? r.points : r.count).toLocaleString(),
			{ text: share(r.field), alt: r.width == null ? "" : "width " + fixed(r.width, 2) }, fixed(r.error, 3), share(r.t), share(r.h), ...(typed ? [share(r.kind)] : [])]));
	}
	const pit = cal?.pit ?? {}, sets = Object.keys(pit), heads = sets.length ? Object.keys(pit[sets[0]]) : [];
	const key = JSON.stringify(pit);
	if (key !== this.pitKey) {
		this.pitKey = key;
		this.pit.replaceChildren(sets.length ? h("table", { class: "kit compact pit" }, h("thead", null, h("tr", null, h("th", { text: "Output" }), sets.map(s => h("th", { text: title(s) })))),
			h("tbody", null, heads.map(name => h("tr", null, h("td", { text: name === "field" ? "p(x)" : name }), sets.map(s => h("td", null, bars(pit[s][name]))))))) : h("p", { class: "note", text: "Not computed yet." }));
	}
	const ch = model.files["strong.json"]?.checks;
	text(this.checksNote, ch ? `${ch.samples} samples · threshold ${fmt.num(10 ** ch.threshold, 3)}` : "Not computed.");
	this.checks.render(ch ? ["Set", "Split", "Snapshots", "Flagged", "Median ESS"] : [], ch ? Object.entries(ch.sets).map(([k, r]) => [k === "calibration" ? "Calibration (base distribution)" : title(k), k === "calibration" ? "trained" : tests()[k]?.split ?? "–", String(r.count), share(r.flagged), share(r.ess, 1)]) : []);
};

const HEADROOM = [["field", "p(x) behind the front", "abs"], ["t", "Current time t", "dec"], ["h", "Boundary value h", "dec"], ["front", "Front position", "abs"], ["remaining", "Time to reach x = 1", "dec"]];
const decades = v => v == null ? "–" : fixed(v, 3) + " dec";

testsTab.exactTable = function () {
	const ex = model.files["exact.json"];
	if (!ex) { text(this.exactNote, "Not computed."); this.exact.render([], []); return; }
	text(this.exactNote, `${ex.status === "finished" ? "" : (ex.note ?? "") + " · "}step ${ex.step?.toLocaleString() ?? "–"}`);
	const gap = (w, k) => ({ text: fixed(w.gap?.[k + "_soft"], 2), alt: "sharp " + fixed(w.gap?.[k], 2) });
	const err = (w, k, kind) => ({ text: showError(kind, w.network?.[k]), alt: "exact " + showError(kind, w.exact?.[k]) });
	const held = (w, k) => ({ text: share(w.network?.cover?.[k]), alt: "exact " + share(w.exact?.cover?.[k]) });
	this.exact.render(["World", "Snapshots", "Gap p", "Gap h", "Gap t", "p(x) behind the front", "p(x) ahead of the front", "Current time t", "90 % range holds p", "Holds t", "Converged"],
		Object.values(ex.worlds ?? {}).map(w => [w.title, String(w.count), gap(w, "p"), gap(w, "h"), gap(w, "t"), err(w, "field", "abs"), err(w, "field_ahead", "abs"), err(w, "t", "fac"), held(w, "field"), held(w, "t"), share(w.exact?.converged)]));
};

testsTab.headroomTable = function () {
	const hr = model.files["headroom.json"];
	if (!hr) { text(this.headroomNote, "Not computed."); this.headroom.render([], []); return; }
	const loss = hr.loss ? ` · loss bank ${fixed(hr.loss.train, 3)}, fresh ${fixed(hr.loss.test, 3)}` : "";
	text(this.headroomNote, hr.status === "finished" ? `${hr.note} ${hr.cases?.toLocaleString()} snapshots${loss}` : `${hr.note ?? ""}${hr.total ? ` ${share(hr.done / hr.total)}` : ""}`);
	const name = b => b.hi == null ? `ESS ≥ ${b.lo} · data leave much open · bound` : `ESS ${b.lo}–${b.hi} · no bound`;
	const show = (kind, v) => kind === "abs" ? showError("abs", v) : decades(v);
	this.headroom.render(["Snapshots", "Count", ...HEADROOM.map(([, label]) => label)], [...(hr.bins ?? [])].reverse().map(b => [name(b), String(b.count),
		...HEADROOM.map(([key, , kind]) => ({ text: show(kind, b.network?.[key]), alt: "bank " + show(kind, b.posterior?.[key]) }))]));
};


const guideTab = {
	id: "guide",
	label: "Guide",
	mount(panel) {
		this.version = -1;
		this.sets = h("dl");
		const dl = items => h("dl", null, items.flatMap(([dt, dd]) => [h("dt", { text: dt }), h("dd", { text: dd })]));
		const fold = (title, open, ...kids) => h("details", { class: "fold", open }, h("summary", { text: title }), h("div", { class: "card" }, ...kids));
		panel.append(h("div", { class: "stack guide" },
			fold("Outputs", true,
				h("p", { text: "Each snapshot is the solution u(t, x) of the p(x)-Laplacian problem with u(t, 0) = h and u(t, 1) = 0, sampled at a few random points and corrupted by noise. The exponent p varies along x: it has up to three jumps, and each piece is constant, a straight ramp or a slow wave. The network sees only the sample positions and values. It estimates the whole curve p(x), where p jumps, five further quantities and the noise level along x, each with a 90 % range, and the type of noise." }),
				dl([
					["p(x) behind the front", "The exponent at 64 points along x, compared with the truth only where the front has already passed. Ahead of the front u = 0, so the data say nothing about p there, and the network should return a wide range. Training uses 2.3 ≤ p ≤ 12."],
					["Jump detection", "The F1 score of the jump marks behind the front: 1 means every jump found and no false marks; a mark within one neighbouring cell (1/64 of the interval) counts as found."],
					["Boundary value h", "The value at x = 0. Training uses 0.03 ≤ h ≤ 30. Errors are shown as a percentage."],
					["Current time t", "The time since the start. It spans many orders of magnitude, so errors are shown as a factor: ×1.3 means 30 % too large or too small."],
					["Front position", "The point where the solution becomes zero. After the front reaches x = 1, the value is 1."],
					["Time to reach x = 1", "The remaining time until the front reaches x = 1. It counts only for snapshots taken before that moment."],
					["Arrived", "Whether the front has already reached x = 1, given as a probability."],
					["Noise level", "The root mean square of σ(x) / h over the 64 points. Training levels are 0.01–10 % of h, with 10 % noise-free snapshots."],
					["Noise level σ(x)", "The standard deviation of the noise relative to h at 64 points along x; outliers are excluded, Student-t noise is scaled to unit variance and position errors count by their effect on u."],
					["Noise type", "A probability for each trained noise family, for None (noise-free) and for Unknown."],
				])),
			fold("Training data", false,
				h("h3", { text: "Noise and sample layouts in training" }),
				h("p", { text: "Each snapshot draws a first noise family: Gaussian, Gaussian with σ changing along x, Gaussian with variance proportional to u, multiplicative, uniform, quantization, Student-t with 3–10 degrees of freedom, 1–6 % outliers, or correlated noise. A further pool of about 10 % (skewed, two-point, burst, periodic and offset-step noise) carries the label Unknown; it never appears in any test set. Positions are random, an even grid, two to four clusters, a window that contains x = 0 or x = 1, or random with a gap; training uses 4–128 samples." }),
				h("h3", { text: "Mixed noise and shared errors" }),
				h("p", { text: "A share mixed of the training snapshots (default 0.5) adds one or two further families at 0.1–1 times the level of the first. σ(x) is the root sum of squares of all families, and the noise type to name is the first family. The Mixed noise set tests this; Noise stack (four or five families) and Mixed with unseen noise (a trained family with Cauchy noise, position errors, drift or saturation) are held out." }),
				h("p", { text: "A share common of the training snapshots (default 0.5) has errors shared by all sensors, each present with probability 1/2: an offset of ±0.2–5 % of h, a gain error of ±0.004–0.1 decades (up to a factor 1.26), a detection limit of 0.2–5 % of h below which values are reported at the limit, half of it or zero, and in series a baseline drift that grows to ±0.2–5 % of h at the latest reading and time gaps up to 20 % too long or too short. The Shared errors set tests these ranges; Large shared offset and gain (5–20 % of h, 0.1–0.3 decades), High detection limit (5–20 % of h) and Clock rate error (20–50 %) are held out. For constant p, a common gain is equivalent to a change of h and t." }),
				h("p", { text: "With outputs set to errors, the network also returns the probability that each noise family is present, None and Unknown included, so mixed noise shows every component while Noise type names the first; and for each shared error the probability that it is present and its size with a 90 % range: offset and drift as a signed share of h, gain in decades, clock rate as a relative error, the detection limit as log10 of its share of h. Because a common gain is largely confounded with h, the network often misses it and widens the ranges of h and t instead. The Faults tab reports both outputs." }),
				h("h3", { text: "Series" }),
				h("p", { text: "A series holds 2–16 readings of the same field at equal intervals over 0.01–3 hit times, by fixed sensors or by new positions at each reading; readings may be missing. Each sample carries the time gap to the latest reading in physical units, never the time since the start. Every output refers to the latest reading. One-reading snapshots stay in training at the share single. The Latest reading set repeats the Series snapshots without the earlier readings, so the difference measures what the history adds. A branch starts a new run from another run's checkpoint; a chart mark shows where training batches start to include series." }),
				h("h3", { text: "Sensor faults" }),
				h("p", { text: "With outputs set to faults, training snapshots (share faulty) contain faulty fixed sensors: stuck or dead, offset, gain, drift over time, position error, excess noise, spikes or clock lag, and a pool of saturating, oscillating and intermittent sensors labeled Unknown. For every sensor the network returns the probability of each fault type and the size of the fault; the other outputs must stay accurate despite the faulty sensors. A fault that changes no reading by more than two storage steps (2/65535 of h) has no visible effect and is excluded from the found, type and size scores. The Faults tab shows how many faulty sensors are found, false alarms on data without faults, the confusion between types, and the cost against removing the faulty sensors by hand." }),
				h("p", { text: "Training faults also include calibration steps (±0.5–20 % of h from one reading on), stuck sensors that freeze or die partway through a series, and a second fault on 15 % of the faulty sensors; 1 sensor or up to 30 % of the sensors are faulty. Many faulty sensors (40–60 %) and Large faults (offsets, drifts and steps of 20–50 % of h, gains of a factor 2–4, position errors of 0.05–0.15, clock lags of 4–6 steps) are held out." }),
				h("h3", { text: "Other laws" }),
				h("p", { text: "With outputs set to physics, a share physics of the training snapshots (default 0.1) follows another law: a boundary value that rises or falls over time, absorption, the porous-medium law, or an invariant violation, one class for steps, ripples, mirrored profiles, random curves and pulses over time that break an invariant by at least half of h. These snapshots train only the law, noise and sensor outputs. The Other law column gives the share flagged (probability of another law above 50 %): on p-Laplacian sets every flag is a false alarm. Every p(x) gives values that never rise along x and never fall over time. Local bump and Reversed in time break this by at least 10 noise levels in most snapshots, and only those count, so a miss there is a failure. Transport and Logistic growth are subtle: some of their snapshots fit another p(x) within the noise, and a p-Laplacian answer is then correct. Linear diffusion (p = 2) and rescaled u or t count as the p-Laplacian." })),
			fold("Test sets and calibration", false,
				h("h3", { text: "Trained and held-out test sets" }),
				h("p", { text: "Standard draws from the base distribution: one noise family, one reading, no shared errors and no faults. The trained sets Mixed noise, Shared errors, Series and Sensor faults cover the rest of the training distribution. Each held-out set changes one property to values that training never contains: a noise family outside the trained families and the unknown pool, a noise level, outlier share or number of families outside the trained range, shared errors or faults beyond the trained sizes, a layout, a sample count, the readings, or the exponent field and h. Because the unknown pool is disjoint from every held-out family, the share classified unknown on held-out families measures generalization of the unknown class. The confidence threshold is the alternative without that pool: it flags snapshots whose largest trained-class probability is below the value that flags 5 % of the calibration mix." }),
				h("h3", { text: "The test sets" }),
				this.sets,
				h("h3", { text: "The 90 % range" }),
				h("p", { text: "For each quantity the network gives a range that should contain the true value in 90 % of cases. The coverage charts count how often that happens on the test sets. Coverage near 90 % with a narrow range is the goal." }),
				h("h3", { text: "Calibration" }),
				h("p", { text: "The ranges at 50, 90 and 95 % should hold the truth in that share of cases, also within each noise level, sample count and time. The predicted CDF at the true value should be spread evenly over its ten tenths. Pointwise ranges of p(x) hold each point 90 % of the time but rarely a whole curve; the curve-wide band widens each point's range until 90 % of the curves of the calibration mix lie inside it everywhere. The calibration mix is a fixed set from the training distribution without the unknown pool: mixed noise, shared errors, series and, with fault outputs, faulty sensors." })),
			fold("Reference methods", false,
				h("h3", { text: "The table fit" }),
				h("p", { text: "The comparison method compares each snapshot with every stored training solution (about four million profiles) and picks the one with the smallest squared error. It needs no training, it assumes Gaussian noise, and it can only return exponent curves that occur in its table." }),
				h("h3", { text: "The solver methods" }),
				h("p", { text: "The fit with free breaks runs the solver inside a robust least-squares optimizer. It describes p(x) by constant pieces with free breaks plus h and t, adds breaks one at a time, chooses their number by the Bayesian information criterion and takes its 90 % range from the Gauss-Newton covariance. It receives the true noise level, or in the benchmark an estimate, and needs thousands of solver runs per snapshot. The posterior reference samples every explanation of the data under the training prior and the true noise level by sequential Monte Carlo, tempered from prior draws per jump count. Once it converges, which its 90 % range shows by holding about 90 % of true values, its estimate has the lowest expected error of any method on data from that prior." }),
				h("h3", { text: "The bank posterior" }),
				h("p", { text: "The Bank posterior job weights all stored training snapshots by their likelihood under the samples. Where many snapshots fit, their weighted median is the lowest expected error of any method; there the network should match it. Where few fit, the bank is too coarse, its estimate is no bound and the network can beat it; the data are informative and the remaining room for improvement shows only through longer or larger training runs, compared in the Compare tab." }),
				h("h3", { text: "The joint head" }),
				h("p", { text: "Besides one histogram per output, the network describes the joint distribution of the field's construction (number of jumps, jump cells, the kind and values of each piece), h and t, one part after the other. Curves drawn from it are consistent explanations of the data. Its density gives the proposal ESS of the posterior reference, which measures how well its samples would serve that sampler as proposals; its samples, solved by the solver, show whether the data look like training data." })),
			fold("Training schedule", false,
				h("h3", { text: "Target and growth" }),
				h("p", { text: "steps is the target. The learning rate stays constant, and an exponential average of the weights with a half-life of ema_share of the target replaces the decay: each checkpoint serves the averaged or the raw weights, whichever has the lower loss on the calibration mix, to evaluations, the playground and the baselines, so the run can stop, continue to a larger target or grow at any time without spending steps on a decay. For a final model, warmdown above 0 adds a linear decay to zero over that fraction of the target; the state at the first decayed step is kept, and a larger target later continues from it. A stopped run grows when its width becomes a whole multiple of the current width or its depth increases: the larger network, raw and averaged, starts with exactly the same outputs, and the learning rate warms up again." }),
				h("h3", { text: "Fresh fields" }),
				h("p", { text: "With stream above 0, a background solver replaces the oldest fields of the training bank with new ones while the network trains, so long runs do not memorize the bank. It can be changed while the run trains." })),
			fold("Signs of trouble", false,
				dl([
					["Training loss stops falling early", "The network is too small, or the learning rate is too high or too low."],
					["Test loss rises while training loss falls", "Overfitting to the training bank."],
					["Coverage far below 90 %", "The network is overconfident: its ranges are too narrow."],
					["A test set much worse than Standard", "The network does not generalize to that change."],
					["Gradient norm spikes", "The training is unstable; a lower learning rate usually helps."],
				]))
		));
	},
	update() {
		const key = JSON.stringify(tests());
		if (key === this.key) return;
		this.key = key;
		this.sets.replaceChildren(...sets().flatMap(k => [h("dt", { text: title(k) + (tests()[k]?.split ? ` · ${tests()[k].split}` : "") }), h("dd", { text: tests()[k]?.note ?? "" })]));
	},
};

const FAULT_SHORT = { healthy: "ok", stuck: "stuck", offset: "offset", gain: "gain", drift: "drift", position: "position", noisy: "noise", spikes: "spikes", lag: "lag", step: "step", unknown: "unknown" };
const SIZE_TEXT = {
	offset: v => `±${fixed(100 * v, 2)} % h`, drift: v => `±${fixed(100 * v, 2)} % h`, gain: v => factor(v), position: v => `±${fixed(v, 4)}`,
	noisy: v => `${fixed(v, 2)} dec`, spikes: v => `±${share(v)}`, lag: v => `${fixed(v, 2)} dec`, step: v => `±${fixed(100 * v, 2)} % h`,
};
const SVGNS = "http://www.w3.org/2000/svg";

function reliabilityPlot(rows) {
	const svg = document.createElementNS(SVGNS, "svg");
	svg.setAttribute("viewBox", "0 0 110 110");
	svg.setAttribute("class", "reliability");
	const sx = v => 8 + 100 * v, sy = v => 102 - 100 * v;
	const line = (x1, y1, x2, y2, cls) => { const l = document.createElementNS(SVGNS, "line"); for (const [k, v] of [["x1", x1], ["y1", y1], ["x2", x2], ["y2", y2]]) l.setAttribute(k, v); l.setAttribute("class", cls); svg.append(l); };
	line(sx(0), sy(0), sx(1), sy(1), "diag");
	line(sx(0), sy(0), sx(1), sy(0), "axis");
	for (const r of rows) {
		const c = document.createElementNS(SVGNS, "circle");
		c.setAttribute("cx", sx(r.predicted)); c.setAttribute("cy", sy(r.observed)); c.setAttribute("r", 1.5 + Math.min(4, Math.log10(1 + r.count)));
		const t = document.createElementNS(SVGNS, "title");
		t.textContent = `predicted ${share(r.predicted)} · observed ${share(r.observed)} · ${r.count.toLocaleString()} sensors`;
		c.append(t);
		svg.append(c);
	}
	return svg;
}

const faultCharts = () => {
	const setSeries = path => sets().map((k, i) => ({ key: k, label: title(k), color: tone(i), get: r => val(r, k, path) }));
	return [
		{ title: "Faulty sensors found", note: "Share of visible faulty sensors whose probability of a fault exceeds 50 %; a fault is visible when it changes a reading by more than two storage steps (2/65535 of h).", yMin: 0, yMax: 1.02, format: v => share(v, 1), series: setSeries("fault.found") },
		{ title: "False alarms", note: "Share of healthy sensors whose probability of a fault exceeds 50 %; sets without faults show only this.", yMin: 0, format: v => share(v, 1), series: setSeries("fault.alarm") },
		{ title: "Right fault type", note: "Share of visible faulty sensors with a trained fault type whose most probable class is that type.", yMin: 0, yMax: 1.02, format: v => share(v, 1), series: setSeries("fault.type") },
		{ title: "Unseen types called unknown", note: "Share of visible faulty sensors with an untrained fault type whose most probable class is Unknown.", yMin: 0, yMax: 1.02, format: v => share(v, 1), series: setSeries("fault.unknown") },
	];
};

const SHARED_ERROR_TEXT = { offset: v => `±${sci(100 * v)} % of h`, drift: v => `±${sci(100 * v)} % of h`, gain: v => factor(v), clock: v => `±${sci(100 * v)} %`, censor: v => factor(v) };

const errorCharts = () => {
	const setSeries = path => sets().map((k, i) => ({ key: k, label: title(k), color: tone(i), get: r => val(r, k, path) }));
	return [
		{ title: "Noise families: F1 score", note: "Micro-F1 over the noise classes, None and Unknown included, at a probability of 50 %; 1 means every present family found and no absent one flagged.", yMin: 0, yMax: 1.02, format: v => fixed(v, 2), series: setSeries("present.f1") },
		{ title: "Shared errors found", note: "Share of present shared errors whose probability exceeds 50 %. A gain resembles a change of h and t and is often missed.", yMin: 0, yMax: 1.02, format: v => share(v, 1), series: setSeries("shared.found") },
		{ title: "Shared errors: false alarms", note: "Share of absent shared errors whose probability exceeds 50 %; sets without shared errors show only this.", yMin: 0, format: v => share(v, 1), series: setSeries("shared.alarm") },
		{ title: "Shared error size: 90 % range holds", note: "Share of present shared errors whose true size lies inside the 90 % range; the dashed line marks 90 %.", yMin: 0, yMax: 1.02, format: v => share(v, 1), refs: [{ y: 0.9, label: "90 %", color: "muted" }], series: setSeries("shared.cover") },
	];
};

const faultsTab = {
	id: "faults",
	label: "Faults",
	mount(panel) {
		this.version = -1;
		this.verdicts = Object.fromEntries(["found", "alarm", "type", "unseen", "cost", "size"].map(k => [k, h("li", null, h("i"), h("span"))]));
		this.note = h("p", { class: "note" });
		this.confusion = h("div", { class: "scroll" });
		this.types = new Table("kit compact");
		this.readings = new Table("kit compact");
		this.reliability = h("div", { class: "reliability-box" });
		const bar = h("div", { class: "set-bar" }), grid = h("div", { class: "grid" });
		this.board = new Board(grid, bar, () => faultCharts(), ["faults"], { fit: false });
		this.checks = Object.fromEntries(["families", "presence", "found", "alarm", "size"].map(k => [k, h("li", null, h("i"), h("span"))]));
		this.errorsNote = h("p", { class: "note" });
		this.families = new Table("kit compact");
		this.shared = new Table("kit compact");
		const errorBar = h("div", { class: "set-bar" }), errorGrid = h("div", { class: "grid" });
		this.errorBoard = new Board(errorGrid, errorBar, () => errorCharts(), ["errors"], { fit: false });
		this.errorsBox = h("div", { class: "stack hidden" },
			h("div", { class: "grid faults-grid" },
				card("By family", "Snapshots: count with the family present. Found: share of them whose probability of the family exceeds 50 %. False presence: share of the snapshots without the family whose probability exceeds 50 %.", scroll(this.families)),
				card("By shared error", "Snapshots: count with the error present. Found and false alarms as for the families. Size error: median error of the estimated size (offset and drift in % of h, gain and detection limit as a factor, clock rate in %); 90 % holds: share of the present errors whose true size lies in the 90 % range. A gain is largely confounded with h: it is often missed and widens the ranges of h and t instead.", scroll(this.shared))),
			errorBar, errorGrid);
		this.empty = h("div", { class: "empty hidden", text: "This checkpoint has no fault or noise-family outputs: set outputs to faults or errors." });
		this.body = h("div", { class: "stack" });
		panel.append(this.empty, this.body);
		this.body.append(h("div", { class: "grid" },
			card("Sensor faults", "Faulty sensors: 1 sensor or up to 30 % of the fixed sensors of a snapshot, in series and single readings; 15 % of them have a second fault. The charts add the held-out sets Many faulty sensors (40–60 %) and Large faults (sizes beyond training). A fault without visible effect changes no reading by more than two storage steps (2/65535 of h); found, type and size count only visible faults. Found and type on the Sensor faults set; false alarms on Series and Standard, which have no faults; unseen types on Unseen faults; cost: p(x) error on Sensor faults against the same snapshots with the faulty sensors removed.",
				h("ul", { class: "verdicts" }, Object.values(this.verdicts)), this.note),
			card("Noise families and shared errors", "Outputs of the errors head. Noise families: an independent probability that each family is present, None and Unknown included; mixed noise has two or three, and Noise type still names the first. F1 and all right on Mixed noise; false presence from the latest checkpoint. Shared errors, common to all sensors: offset, gain, baseline drift, clock rate and detection limit, each with a probability and a size with its 90 % range. Found and size on Shared errors; false alarms also on Series and Standard, which have none.",
				h("ul", { class: "verdicts" }, Object.values(this.checks)), this.errorsNote)),
			h("div", { class: "grid faults-grid" },
				card("Confusion", "Rows: true fault type (Sensor faults and Unseen faults; healthy and visible faulty sensors); columns: most probable class; shade and number: share of the row. The outlined cell is the right answer; untrained types belong in Unknown. Expected mix-ups: clock lag vs position error while the front moves steadily, gain vs offset in one reading, stuck vs u = 0 ahead of the front.", this.confusion),
				card("By type", "Without visible effect: share of the type's faulty sensors whose fault changes no reading by more than two storage steps (2/65535 of h). Found: flagged share of the visible ones. Right: most probable class equals the type (Unknown for untrained types). Size: median error of the estimated fault size and the share inside its 90 % range; units per type: % of h, factor, domain length, decades.", scroll(this.types)),
				card("Reliability", "Each dot is a range of predicted fault probability on Sensor faults: predicted mean against the observed share of faulty sensors; on the diagonal the probability is honest. Dot size grows with the number of sensors.", this.reliability),
				card("By readings", "Found and false alarms on Sensor faults by the number of readings; a single reading leaves many faults undetectable.", scroll(this.readings))),
			bar, grid, this.errorsBox);
	},
	update() {
		if (this.version === model.version) return;
		this.version = model.version;
		const ev = last(), none = !!ev && val(ev, "faults", "fault.alarm") == null && !model.files["errors.json"]
			&& !sets().some(k => val(ev, k, "present.f1") != null || val(ev, k, "shared.alarm") != null);
		toggle(this.empty, "hidden", !none);
		toggle(this.body, "hidden", none);
		this.errorViews();
		this.faultViews();
	},
	errorViews() {
		const ev = last(), rep = model.files["errors.json"], v = (k, path) => val(ev, k, path);
		const has = !!rep || sets().some(k => v(k, "present.f1") != null || v(k, "shared.alarm") != null);
		toggle(this.errorsBox, "hidden", !has);
		text(this.errorsNote, !has ? "" : rep ? `step ${rep.step.toLocaleString()}` : "Tables by family and by shared error follow at the next checkpoint.");
		const families = rep?.families ?? [], parts = (rep?.shared ?? []).filter(r => r.count > 0);
		const pick = (rows, key, low) => rows.filter(r => Number.isFinite(r[key])).reduce((a, b) => a == null || (low ? b[key] < a[key] : b[key] > a[key]) ? b : a, null);
		if (!has) {
			for (const li of Object.values(this.checks)) verdict(li, null, "");
			verdict(this.checks.families, null, "No noise-family or shared-error outputs in this checkpoint: set outputs to errors.");
		} else {
			const f1 = v("mixed", "present.f1");
			verdict(this.checks.families, level(f1, 0.85, 0.7), `Noise families: F1 ${fixed(f1, 2)} on Mixed noise, ${fixed(v("standard", "present.f1"), 2)} on Standard · all right on ${share(v("mixed", "present.exact"))} of Mixed noise`);
			const loud = pick(families, "alarm", false);
			verdict(this.checks.presence, loud ? level(loud.alarm, 0.05, 0.1, true) : null, loud ? `False presence: ${share(mean(families.map(r => r.alarm)), 1)} of absent families flagged on average · highest ${loud.label} ${share(loud.alarm, 1)}` : "False presence by family: not computed");
			const found = v("shared", "shared.found"), weak = pick(parts, "found", true);
			verdict(this.checks.found, level(found, 0.7, 0.5), `Shared errors found: ${share(found)} on Shared errors${weak ? ` · weakest ${weak.label} ${share(weak.found)}` : ""}`);
			const alarms = ["shared", "series", "standard"].map(k => v(k, "shared.alarm")), seen = alarms.filter(Number.isFinite);
			verdict(this.checks.alarm, seen.length ? level(Math.max(...seen), 0.05, 0.1, true) : null, `False alarms: ${share(alarms[0], 1)} on Shared errors · ${share(alarms[1], 1)} on Series · ${share(alarms[2], 1)} on Standard`);
			const cover = v("shared", "shared.cover"), low = pick(parts, "size_cover", true);
			verdict(this.checks.size, honest(cover), `Shared error size: 90 % range holds ${share(cover)} on Shared errors${low ? ` · lowest ${low.label} ${share(low.size_cover)}` : ""}`);
		}
		const key = JSON.stringify(rep ?? null);
		if (key === this.errorsKey) return;
		this.errorsKey = key;
		this.families.render(families.length ? ["Family", "Snapshots", "Found", "False presence"] : [], families.map(r => [r.label ?? r.family, (r.count ?? 0).toLocaleString(),
			{ text: share(r.found), cls: tint(level(r.found, 0.8, 0.6)) }, { text: share(r.alarm, 1), cls: tint(level(r.alarm, 0.05, 0.1, true)) }]));
		const rows = rep?.shared ?? [];
		this.shared.render(rows.length ? ["Shared error", "Snapshots", "Found", "False alarms", "Size error", "90 % holds"] : [], rows.map(r => [r.label ?? r.name, (r.count ?? 0).toLocaleString(),
			{ text: share(r.found), cls: tint(level(r.found, 0.7, 0.5)) }, { text: share(r.alarm, 1), cls: tint(level(r.alarm, 0.05, 0.1, true)) },
			r.size_error == null ? "" : SHARED_ERROR_TEXT[r.name]?.(r.size_error) ?? fixed(r.size_error, 3), r.size_cover == null ? "" : { text: share(r.size_cover), cls: tint(honest(r.size_cover)) }]));
	},
	faultViews() {
		const ev = last(), rep = model.files["faults.json"];
		const v = (k, path) => val(ev, k, "fault." + path);
		const found = v("faults", "found");
		if (v("faults", "alarm") == null) {
			for (const li of Object.values(this.verdicts)) verdict(li, null, "");
			verdict(this.verdicts.found, null, "No fault outputs in this checkpoint: set outputs to faults.");
		} else {
			const hidden = v("faults", "hidden");
			verdict(this.verdicts.found, level(found, 0.8, 0.6), `Found ${share(found)} of ${hidden == null ? "" : "visible "}faulty sensors${hidden == null ? "" : ` · ${share(hidden)} without visible effect`} · precision ${share(v("faults", "precision"))}`);
			const alarms = [v("series", "alarm"), v("standard", "alarm")], seen = alarms.filter(Number.isFinite);
			verdict(this.verdicts.alarm, seen.length ? level(Math.max(...seen), 0.02, 0.05, true) : null, `False alarms ${share(alarms[0], 1)} on Series · ${share(alarms[1], 1)} on Standard`);
			verdict(this.verdicts.type, level(v("faults", "type"), 0.7, 0.5), `Right type ${share(v("faults", "type"))}`);
			verdict(this.verdicts.unseen, "info", `Unseen types: ${share(v("unseen", "found"))} flagged · ${share(v("unseen", "unknown"))} called unknown`);
			const cost = better("abs", val(ev, "faults", "field"), val(ev, "removed", "field"));
			verdict(this.verdicts.cost, level(cost, 1.1, 1.3, true), `p(x) error ${change(cost)} against faulty sensors removed`);
			verdict(this.verdicts.size, honest(v("faults", "size_cover")), `Fault size: 90 % range holds ${share(v("faults", "size_cover"))}`);
		}
		text(this.note, rep ? `step ${rep.step.toLocaleString()}` : "");
		const key = JSON.stringify(rep ?? null);
		if (key === this.key) return;
		this.key = key;
		if (!rep?.confusion) {
			this.confusion.replaceChildren(h("p", { class: "note", text: "Not computed." }));
			this.types.render([], []);
			this.readings.render([], []);
			this.reliability.replaceChildren();
			return;
		}
		const right = f => rep.classes.includes(f) ? rep.classes.indexOf(f) : rep.classes.indexOf("unknown");
		this.confusion.replaceChildren(h("table", { class: "kit compact confusion" },
			h("thead", null, h("tr", null, h("th"), rep.classes.map(c => h("th", { text: FAULT_SHORT[c] ?? c, title: rep.titles[c] ?? c })))),
			h("tbody", null, rep.families.map((f, i) => h("tr", null, h("td", { text: rep.titles[f] ?? f }),
				rep.confusion[i].map((x, j) => h("td", { class: j === right(f) ? "hit" : null, style: { "--a": `${Math.round(100 * x)}%` }, title: `${rep.titles[f]} → ${rep.titles[rep.classes[j]]}: ${share(x, 1)}`, text: x >= 0.01 ? Math.round(100 * x) : "" })))))));
		const hidden = rep.types.some(t => t.hidden != null);
		this.types.render(["Type", "Sensors", ...(hidden ? ["Without visible effect"] : []), "Found", "Right", "Size error", "90 % holds"], rep.types.map(t => [t.label, t.count.toLocaleString(),
			...(hidden ? [t.hidden == null ? "" : share(t.hidden)] : []), { text: share(t.found), cls: t.family === "healthy" ? null : tint(level(t.found, 0.8, 0.6)) }, share(t.type),
			t.size_error == null ? "" : SIZE_TEXT[t.family]?.(t.size_error) ?? fixed(t.size_error, 3), t.size_cover == null ? "" : { text: share(t.size_cover), cls: tint(honest(t.size_cover)) }]));
		this.readings.render(["Readings", "Sensors", "Found", "False alarms"], (rep.readings ?? []).map(r => [r.label, r.sensors.toLocaleString(), share(r.found), share(r.alarm, 1)]));
		this.reliability.replaceChildren(reliabilityPlot(rep.reliability ?? []));
	},
};

const FACT_SERIES = { noise: "noise", family: "family", level: "noise level", healthy: "faults", calibrated: "shared errors", equal: "qualities",
	labels: "labels", law: "law", flat: "pieces", jumps: "jumps", h: "h", t: "t", all: "all true facts", reference: "reference world" };
const FALSE_AS = { noise: "the opposite", family: "another family or several sources", level: "3 × the true level", jumps: "another count", h: "2 × the true h", t: "3 × the true t" };
const OPPOSITE = "the opposite: yes where no holds and no where yes holds";
const nats = v => v == null ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(2)}`;
const pair = (v, show) => v && v[0] != null ? `${show(v[0])} → ${show(v[1])}` : "–";
const gainState = v => v == null ? null : v >= 0.05 ? "good" : v <= -0.05 ? "bad" : "warn";

const factsTab = {
	id: "facts",
	label: "Facts",
	mount(panel) {
		this.version = -1;
		this.verdicts = Object.fromEntries(["all", "reference", "best", "false"].map(k => [k, h("li", null, h("i"), h("span"))]));
		this.note = h("p", { class: "note" });
		this.table = new Table("kit compact");
		this.empty = h("div", { class: "empty hidden", text: "No facts report yet: it follows at the next checkpoint." });
		const chart = card("Gain over training", "Mean gain of the joint log score of p(x), h and t, in nats, when one fact is stated on the calibration snapshots where it is true; all true facts at once; the reference world's facts on its snapshots.");
		this.chart = new Chart(chart, { series: Object.entries(FACT_SERIES).map(([k, label], i) => ({ key: k, label, color: tone(i), get: r => r[`facts.${k}`] })), height: 260, marks: model.marks });
		this.chart.push(model.evals);
		boards.push(this);
		this.body = h("div", { class: "stack" }, h("div", { class: "grid" },
			card("Stated facts", "Facts are inputs that training always keeps true: noise present or absent, the noise family (one trained family, or several sources or an unusual kind), the noise level, faulty sensors or none, shared errors or none, one or two sensor qualities, tier labels right or not, the p-Laplacian or another law, constant pieces or slopes, the number of jumps (exact or some), h and t. Training states the truth of a fact without changing the snapshot, except for the reference world, which it draws on purpose. The report states each fact's truth on the calibration snapshots and, separately, a false statement. Reference world: Gaussian noise only, no faults, no shared errors, one sensor quality, the p-Laplacian law and the noise level, the world of the posterior reference.",
				h("ul", { class: "verdicts" }, Object.values(this.verdicts)), this.note), chart),
			card("By fact", "Gain: mean change of the joint log score in nats against no facts, positive when the fact helps. p(x) error: median of the mean error behind the front per snapshot; t error in decades; 90 % holds: share of p(x) points behind the front inside the 90 % range; each without → with the fact. False: the same with a false statement; hover the count for what was stated.", scroll(this.table)));
		panel.append(this.empty, this.body);
	},
	each(fn) { if (this.chart) fn({ chart: this.chart, spec: {} }); },
	rebuild() {},
	refill() { if (this.chart) { this.chart.clear(); this.chart.push(model.evals); } },
	feed(rows) { if (this.chart) this.chart.push(rows); },
	update() {
		if (this.version === model.version) return;
		this.version = model.version;
		const rep = model.files["facts.json"];
		toggle(this.empty, "hidden", !!rep);
		toggle(this.body, "hidden", !rep);
		if (!rep) return;
		text(this.note, `step ${rep.step.toLocaleString()} · ${rep.rows.toLocaleString()} calibration snapshots`);
		const dec = v => fixed(v, 3), line = g => `${nats(g.nats)} nats · p(x) error ${pair(g.field, dec)} · t error ${pair(g.t, dec)} · 90 % holds ${pair(g.cover, v => share(v))}`;
		verdict(this.verdicts.all, gainState(rep.all.nats), `All true facts: ${line(rep.all)}`);
		const ref = rep.reference;
		verdict(this.verdicts.reference, ref.count ? gainState(ref.nats) : null, ref.count ? `Reference world, ${ref.count === 1 ? "1 snapshot" : `${ref.count} snapshots`}: ${line(ref)}` : "Reference world: no calibration snapshot of that world");
		const scored = rep.groups.filter(g => g.nats != null), wrong = rep.groups.filter(g => g.wrong?.nats != null);
		const best = scored.reduce((a, b) => a == null || b.nats > a.nats ? b : a, null), worst = wrong.reduce((a, b) => a == null || b.wrong.nats < a.wrong.nats ? b : a, null);
		verdict(this.verdicts.best, best ? "info" : null, best ? `Most informative alone: ${best.title} ${nats(best.nats)} nats` : "No joint head: gains need the joint outputs");
		verdict(this.verdicts.false, worst ? "info" : null, worst ? `Costliest when false: ${worst.title} ${nats(worst.wrong.nats)} nats` : "");
		const key = JSON.stringify(rep);
		if (key === this.key) return;
		this.key = key;
		this.table.render(["Fact", "Snapshots", "Gain, nats", "p(x) error", "t error", "90 % holds", "False: snapshots", "False: gain", "False: p(x) error", "False: 90 % holds"],
			rep.groups.map(g => [g.title, g.count.toLocaleString(), { text: nats(g.nats), cls: tint(gainState(g.nats)) }, pair(g.field, dec), pair(g.t, dec), pair(g.cover, v => share(v)),
				g.wrong ? { text: g.wrong.count.toLocaleString(), alt: `stated as ${FALSE_AS[g.key] ?? OPPOSITE}` } : "–", g.wrong ? { text: nats(g.wrong.nats), cls: tint(gainState(g.wrong.nats)) } : "–",
				g.wrong ? pair(g.wrong.field, dec) : "–", g.wrong ? pair(g.wrong.cover, v => share(v)) : "–"]));
	},
};

const playTab = {
	id: "playground",
	label: "Playground",
	update(panel, runs) {
		if (this.view) this.view.update();
		else if (!meta.play?.faults) { if (!panel.childElementCount) panel.append(h("div", { class: "empty", text: "The monitor process predates this page: restart the monitor." })); }
		else this.view = playground(panel, meta.play, runs);
	},
};

const referenceTab = {
	id: "reference",
	label: "Reference",
	update(panel, runs) {
		(this.view ??= reference(panel, runs)).update();
	},
};

const TABS = [testsTab, examplesTab, playTab, referenceTab, faultsTab, factsTab, guideTab];

const { meta, shell } = await boot({ tabs: [{ id: "runs", label: "Runs" }] });
const meanLoss = r => { const v = Object.keys(r).filter(k => /^sets\.[^.]+\.loss$/.test(k)).map(k => r[k]); return v.length >= 10 ? v.reduce((a, b) => a + b, 0) / v.length : null; };
const compare = [
	{ key: "sets.standard.loss", label: "Standard loss" },
	{ key: "sets.standard.field", label: "p(x) error", log: true, format: v => showError("abs", v) },
	{ key: "sets.standard.t", label: "t error", log: true, format: v => factor(v) },
	{ key: "mean", label: "mean loss of all sets", get: meanLoss },
	{ key: "seen.loss", label: "training-bank loss" },
];
const compareX = [{ key: "samples", label: "samples", get: (r, first, cfg) => r.step * (cfg.batch ?? 512) }];
const trained = key => r => r.kind === "train" ? r[key] : null;
const alerts = [
	rise("Gradient norm", trained("grad"), { warn: 3, bad: 10 }),
	worse("Training loss", trained("loss"), 0.3, 1.0, { n: 20, skip: 0.2 }),
	worse("Standard loss, raw weights", "raw.loss", 0.3, 1.0),
	above("Attention logit peak", "attention.max", 100, 1000),
	{ label: "Averaged weights", check(rows) {
		const r = rows.findLast(row => row["ema.loss"] != null && row["raw.loss"] != null);
		const gap = r ? r["ema.loss"] - r["raw.loss"] : null;
		return gap >= 0.5 ? { state: gap >= 2 ? "bad" : "warn", text: `Averaged weights ${gap.toFixed(2)} worse than the raw ones on Standard` } : null;
	} },
];
const pad = (rows, at) => {
	const steps = rows.filter(r => r.kind === "eval" && r.step <= at).slice(-12).map(r => r.step);
	const gaps = steps.slice(1).map((v, i) => v - steps[i]).filter(g => g > 0).sort((a, b) => a - b);
	return gaps.length ? 1.5 * gaps[gaps.length >> 1] : 0;
};
new Runs(shell.panel("runs"), { meta, tiles, charts, tabs: TABS, onSelect, subscribe, onRows, compare, compareX, alerts, pad });
