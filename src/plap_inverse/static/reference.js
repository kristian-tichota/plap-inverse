import { api, fmt, h, hint, seg, t, text, toggle } from "/kit/kit.js";
import { Plot, densities, field, fixed, gapStrip, load, noiseText, ranges, sci, solution, store } from "/static/plap.js";

const SORT = "plap.reference.sort", OVERLAY = "plap.reference.overlay", ZOOM = "plap.reference.zoom";
const pow = v => sci(10 ** v);
const nats = v => v == null ? "–" : (v > 0 ? "+" : "") + fixed(v, 2);
const mean = values => { const v = values.filter(Number.isFinite); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };

function zoomed(bands, cells, front) {
	const behind = (_, i) => (i + 0.5) / 64 < Math.max(front, 1 / 64);
	const values = [...bands.flatMap(b => b.filter(behind).flatMap(q => [q[0], q[2]])), ...cells.filter((_, i) => (i + 0.5) / cells.length < Math.max(front, 1 / cells.length))].filter(Number.isFinite);
	if (!values.length) return {};
	const min = Math.min(...values), max = Math.max(...values), pad = Math.max(0.15 * (max - min), 0.25);
	return { lo: Math.max(2, min - pad), hi: Math.min(14, max + pad) };
}

export function reference(panel, runs) {
	const state = { run: null, rung: null, index: 0, data: null, asked: 0, runNames: "", sorted: load(SORT) === true, overlay: load(OVERLAY) === true, zoom: load(ZOOM) !== false };
	const option = (value, label) => h("option", { value, text: label });
	const swatch = (label, checked) => h("input", { type: "checkbox", class: "switch", checked, "aria-label": label });
	const card = (title, tip, ...kids) => h("section", { class: "card" }, h("header", null, hint(h("h3", { text: title }), tip)), ...kids);
	const key = (...items) => h("p", { class: "reference-key" }, ...items.map(([cls, label]) => h("span", null, h("i", { class: cls }), label)));

	const ui = {
		status: h("span", { class: "muted" }), rungs: h("div", { class: "rung-pick" }), checkpoint: h("select", { "aria-label": "Checkpoint" }, option("", "Latest checkpoint")),
		note: h("p", { class: "note" }), summary: h("p", { class: "note" }), sorted: swatch("Sorted by gap", state.sorted), overlay: swatch("Overlay the other median", state.overlay), zoom: swatch("Zoom to the bands", state.zoom),
		previous: h("button", { class: "btn small", type: "button", text: "Previous" }), next: h("button", { class: "btn small", type: "button", text: "Next" }),
		position: h("span", { class: "muted" }), snapshot: h("p", { class: "note" }), refNote: h("p", { class: "note" }), netNote: h("p", { class: "note" }),
		gapNote: h("p", { class: "note" }), empty: h("div", { class: "card empty hidden" }),
	};
	const head = h("section", { class: "card" },
		h("header", null, hint(h("h3", { text: "Reference posterior and network" }), "The reference posterior is a numerical approximation of the Bayesian posterior under the true generating model and prior: refined grids over p, log t and log h for constant p; importance sampling over both exponents and the break for one jump, with every draw's time integrated by solves. Re-runs with new seeds move its log scores by about 0.01–0.2 nats. Only converged snapshots appear. The network is told the same facts."), ui.status),
		h("div", { class: "reference-bar" }, ui.rungs, ui.checkpoint), ui.note);
	const stripBox = h("div", { class: "reference-strip" });
	const strip = new Plot(stripBox, 40, gapStrip);
	const stripCard = h("section", { class: "card" },
		h("header", null, hint(h("h3", { text: "Snapshots" }), "One cell per snapshot: the reference minus the network log density at the true p(x), averaged behind the front, in nats per point. Red: the network scores lower; green: higher, within the reference's own error. Click a cell to show the snapshot."),
			h("label", { class: "muted" }, ui.sorted, "Sorted by gap")),
		stripBox, ui.summary, h("div", { class: "reference-nav" }, ui.previous, ui.next, ui.position), ui.snapshot);
	const refField = card("Reference posterior", "90 % range (band) and median of p(x); black: the true p(x) with its jumps; bars: probability of a jump per cell. Grey area: the front has not reached it; p(x) there is not identified.", ui.refNote);
	const netField = card("Network", "90 % range (band), median and, dashed, the curve-wide band of p(x); black: the true p(x); bars: probability of a jump per cell.", ui.netNote);
	const plots = { ref: new Plot(refField, 280, field), net: new Plot(netField, 280, field) };
	const versus = h("div", { class: "versus" }, refField, netField);
	const overlayRow = h("div", { class: "reference-overlay" }, h("label", { class: "muted" }, ui.zoom, "Zoom to the bands"), h("label", { class: "muted" }, ui.overlay, "Overlay the other median"));
	const samples = card("Samples", "The observed samples, the true profile and, dashed, the true front.");
	plots.samples = new Plot(samples, 210, solution);
	const intervals = card("90 % ranges", "Boundary value h, current time t and front position: reference above, network below; tick: median; black: the truth. A stated value has no range.",
		key(["ref", "Reference posterior"], ["net", "Network"], ["truth", "Truth"]));
	plots.ranges = new Plot(intervals, 210, ranges);
	const scores = card("Log density at the true p(x)", "Per query point, the log density each method assigns to the true exponent, binned like the network's head. Red area: the reference posterior scores higher, which is the network's room for improvement. The gap above averages the points behind the front.",
		key(["ref", "Reference posterior"], ["net", "Network"]), ui.gapNote);
	plots.scores = new Plot(scores, 200, densities);
	const body = h("div", { class: "reference-body hidden" }, stripCard, overlayRow, versus, h("div", { class: "versus" }, samples, intervals), scores);
	panel.append(h("div", { class: "reference" }, head, ui.empty, body));

	const order = () => {
		const gaps = state.data?.gaps ?? [], all = gaps.map((_, k) => k);
		return state.sorted ? all.sort((a, b) => (gaps[b].p ?? -Infinity) - (gaps[a].p ?? -Infinity)) : all;
	};
	const choose = index => { state.index = index; ask(); };
	const step = d => {
		const o = order(), j = o.indexOf(state.index);
		if (o.length) choose(o[(j + d + o.length) % o.length]);
	};
	ui.previous.addEventListener("click", () => step(-1));
	ui.next.addEventListener("click", () => step(1));
	ui.sorted.addEventListener("change", () => { state.sorted = ui.sorted.checked; store(SORT, state.sorted); paint(); });
	ui.overlay.addEventListener("change", () => { state.overlay = ui.overlay.checked; store(OVERLAY, state.overlay); paint(); });
	ui.zoom.addEventListener("change", () => { state.zoom = ui.zoom.checked; store(ZOOM, state.zoom); paint(); });
	ui.checkpoint.addEventListener("change", ask);
	strip.canvas.addEventListener("click", e => {
		const g = strip.geometry, o = order();
		if (!g || !o.length) return;
		const j = Math.floor((e.offsetX - g.L) / g.w);
		if (j >= 0 && j < o.length) choose(o[j]);
	});

	async function backups(run) {
		const list = await api(`/api/runs/${encodeURIComponent(run)}/backups`).catch(() => []);
		if (runs.name !== run) return;
		const shown = (Array.isArray(list) ? list : []).sort((a, b) => (b.update ?? -1) - (a.update ?? -1));
		ui.checkpoint.replaceChildren(option("", "Latest checkpoint"), ...shown.map(b => option(b.name, b.update == null ? b.name : t`Backup at step ${fmt.num(b.update)}`)));
		ui.checkpoint.hidden = !shown.length;
	}

	async function ask() {
		if (!runs.name) return;
		const asked = ++state.asked;
		text(ui.status, "computing…");
		try {
			const data = await api("/api/play/reference", { method: "POST", body: { run: runs.name, checkpoint: ui.checkpoint.value || null, rung: state.rung, index: state.index } });
			if (asked !== state.asked) return;
			state.data = data;
			state.rung = data.rung ?? null;
			state.index = data.index ?? 0;
			text(ui.status, data.step == null ? "" : t`step ${fmt.num(data.step)}`);
		} catch (error) {
			if (asked !== state.asked) return;
			text(ui.status, t`failed: ${error.message}`);
		}
		paint();
	}

	function rungButtons(list) {
		const names = list.map(r => r.key).join("\n");
		if (ui.rungs.dataset.names === names) { ui.rungs.firstChild?.set(state.rung); return; }
		ui.rungs.dataset.names = names;
		ui.rungs.replaceChildren(seg(list.map(r => [r.key, r.title]), state.rung, key => { state.rung = key; state.index = 0; ask(); }));
	}

	function paint() {
		const d = state.data;
		const ready = !!d?.frame;
		toggle(body, "hidden", !ready);
		toggle(ui.empty, "hidden", ready || !d);
		text(ui.empty, d && !d.rungs?.length ? "No reference posterior is available yet." : "");
		if (!d) return;
		rungButtons(d.rungs ?? []);
		if (!ready) return;
		const rung = d.rungs.find(r => r.key === d.rung), f = d.frame, post = d.posterior, net = d.network, tr = f.truth;
		text(ui.note, `${t(rung?.note ?? "")} ${f.facts?.length ? t`Stated: ${f.facts.map(name => t(name)).join(", ")}.` : ""}`);
		const gaps = d.gaps.map(g => g.p), o = order();
		strip.set({ gaps, order: o, selected: d.index, scale: Math.max(0.5, ...gaps.filter(Number.isFinite).map(Math.abs)) });
		const avg = name => mean(d.gaps.map(g => g[name]));
		text(ui.summary, [t`mean gap: p(x) ${nats(avg("p"))}`, avg("h") != null && `h ${nats(avg("h"))}`, avg("t") != null && `t ${nats(avg("t"))}`].filter(Boolean).join(" · ") + " " + t("nats"));
		text(ui.position, t`${o.indexOf(d.index) + 1} of ${o.length}`);
		const g = d.gaps[d.index];
		text(ui.snapshot, [t`Snapshot ${f.index + 1}`, t`${f.x.length} samples`, t`noise ${noiseText(tr.noise)} of h`, tr.front < 1 ? t`front at x = ${fixed(tr.front, 2)}` : t("front has reached x = 1")].join(" · "));
		const common = { cells: f.cells, jumps: f.jumps, front: tr.front, ...(state.zoom ? zoomed([post.field, net.field], f.cells, tr.front) : {}) };
		plots.ref.set({ ...common, band: post.field, jumpProb: post.jumps, tone: "s4", base: state.overlay ? net.field : null });
		plots.net.set({ ...common, band: net.field, curve: net.curve, jumpProb: net.jumps, tone: "s1", base: state.overlay ? post.field : null });
		text(ui.refNote, t`h ${pow(post.h[1])}, t ${pow(post.t[1])}, front ${fixed(post.front[1], 3)} (medians)`);
		text(ui.netNote, t`h ${pow(net.h[1])}, t ${pow(net.t[1])}, front ${fixed(net.front[1], 3)} (medians)`);
		plots.samples.set({ profile: f.profile, x: f.x, u: f.u, front: tr.front });
		const point = q => q && q[0] === q[2];
		plots.ranges.set({ rows: [
			{ label: "h", truth: tr.h, ref: post.h, net: net.h, format: pow, pad: 0.05, stated: point(post.h) },
			{ label: "t", truth: tr.t, ref: post.t, net: net.t, format: pow, pad: 0.05, stated: point(post.t) },
			{ label: "front", truth: tr.front, ref: post.front, net: net.front, format: v => fixed(v, 2), pad: 0.02, lo: 0, hi: 1 },
		] });
		plots.scores.set({ ref: post.log.map(v => v ?? NaN), net: net.log.map(v => v ?? NaN), front: tr.front });
		text(ui.gapNote, [t`gap behind the front: p(x) ${nats(g.p)}`, g.h != null && `h ${nats(g.h)}`, g.t != null && `t ${nats(g.t)}`].filter(Boolean).join(" · ") + " " + t("nats"));
		toggle(ui.gapNote, "out", g.p != null && g.p > 0.25);
	}

	function update() {
		if (runs.name === state.run) return;
		state.run = runs.name;
		ui.checkpoint.replaceChildren(option("", "Latest checkpoint"));
		if (runs.name) backups(runs.name);
		ask();
	}

	update();
	return { update };
}
