import { api, attr, bar, card as kitCard, coalesce, confirm, fmt, frame, h, hint, icon, live, seg, t, text, toast, toggle } from "/kit/kit.js";
import { Plot, QUERY_X, SHARED_HEAD, SHARED_KEYS, Table, doubted, field, fixed, gains, inside, keyOf, kinds, noiseText, outsideTruth, rangeVerdict, sci, trainedText, sensorKey, sensorMarks, sharedRows, solution, spread, topKinds } from "/static/plap.js";

const CELLS = 200, LO = 2.05, HI = 14;
export const FLEX = await (await fetch("/static/flexes.json")).json();
const FLEXES = FLEX.flexes, PLACEMENT_FLEXES = FLEX.placement;
const SHARED = {
	offset: { label: "Offset", min: -10, max: 10, step: 0.1, value: 2, show: v => t`${(v > 0 ? "+" : "") + fixed(v, 1)} % of h`, send: v => v / 100, trained: ([a, b]) => `${100 * a}–${100 * b} %` },
	gain: { label: "Gain", min: -0.15, max: 0.15, step: 0.002, value: 0.04, show: v => `×${fixed(10 ** v, 3)}`, send: v => v, trained: ([a, b]) => `×${fixed(10 ** a, 3)}–×${fixed(10 ** b, 2)}` },
	drift: { label: "Drift", min: -10, max: 10, step: 0.1, value: 1, show: v => t`${(v > 0 ? "+" : "") + fixed(v, 1)} % of h`, send: v => v / 100, trained: ([a, b]) => `${100 * a}–${100 * b} %` },
	clock: { label: "Clock", min: -30, max: 30, step: 1, value: 10, show: v => `${v > 0 ? "+" : ""}${v} %`, send: v => v / 100, trained: ([a, b]) => `${100 * a}–${100 * b} %` },
	censor: { label: "Limit", min: 0, max: 10, step: 0.1, value: 1, show: v => t`${fixed(v, 1)} % of h`, send: v => v / 100, trained: ([a, b]) => `${100 * a}–${100 * b} %` },
};

const clone = f => JSON.parse(JSON.stringify(f));
const clampP = p => Math.min(HI, Math.max(LO, p));
const segmentRange = (f, k) => [k ? f.breaks[k - 1] : 0, k < f.breaks.length ? f.breaks[k] : 1];

function valueAt(f, x) {
	const pts = f.segments[f.breaks.filter(b => b <= x).length];
	if (x <= pts[0].x) return pts[0].p;
	if (x >= pts.at(-1).x) return pts.at(-1).p;
	for (let i = 1; i < pts.length; i++) if (x <= pts[i].x) { const a = pts[i - 1], b = pts[i]; return a.p + (b.p - a.p) * (x - a.x) / Math.max(1e-9, b.x - a.x); }
	return pts.at(-1).p;
}
const cellsOf = f => Array.from({ length: CELLS }, (_, i) => clampP(valueAt(f, (i + 0.5) / CELLS)));

export function playground(panel, meta, runs) {
	const NONE = -4.25, SEED = () => Math.floor(Math.random() * 2 ** 31);
	const state = { field: null, sim: null, index: 200, seed: SEED(), hand: [], pred: null, observed: null, solving: 0, predicting: 0,
		timer: null, playing: null, pill: ["pending", "starting"], run: null, second: null, at: null, saved: [], runNames: "" };

	const grouped = (items, extra = []) => [...new Map(items.map(i => [i.group, null])).keys()].map(group => h("optgroup", { label: group },
		items.filter(i => i.group === group).map(i => h("option", { value: i.key, text: i.title })))).concat(extra);
	const range = (label, min, max, step, value) => h("input", { type: "range", min, max, step, value, "aria-label": label });
	const select = (label, ...options) => h("select", { "aria-label": label }, ...options);
	const option = (value, label) => h("option", { value, text: label });
	const swatch = (label, checked = false) => h("input", { type: "checkbox", class: "switch", checked, "aria-label": label });
	const out = () => h("output", { class: "val" });
	const tool = (content, title, onclick) => h("button", { class: "btn small icon", type: "button", title, "aria-label": title, onclick }, content);
	const pick = (label, options, value) => {
		const el = seg(options, value, v => { el.value = v; el.dispatchEvent(new Event("change")); });
		const show = el.set;
		el.value = value;
		el.set = v => { if (options.some(([o]) => o === v)) { el.value = v; show(v); } };
		attr(el, "aria-label", label);
		return el;
	};

	const ui = {
		case: select("Case", h("option", { value: "", text: "Edited case", hidden: true })),
		saveName: h("input", { type: "text", placeholder: "Name", "aria-label": "Case name", spellcheck: false }),
		checkpoint: select("Network A checkpoint", option("", "Latest checkpoint")),
		otherRun: select("Network B run", option("", "None")),
		otherCheckpoint: h("select", { "aria-label": "Network B checkpoint", class: "hidden" }, option("", "Latest checkpoint")),
		h: range("Boundary value h", -2.5, 2.5, 0.01, 0), time: range("Time", 0, 399, 1, 200), play: tool(icon("play", 13), "Play", null),
		count: range("Samples", 2, 256, 1, 40),
		layout: select("Sample placement", grouped(meta.layouts, [option("hand", "By hand: click the samples plot")])),
		series: swatch("Series of readings"), seriesText: h("span"),
		readings: range("Readings", 2, meta.trained.series, 1, 4), window: range("Window", -2, 0.5, 0.01, -0.5),
		spacing: pick("Reading spacing", [["linear", "Equal"], ["log", "Logarithmic"]], "linear"),
		fixed: pick("Sensors", [["fixed", "Fixed"], ["moving", "Moving"]], "fixed"),
		dropout: range("Dropped readings", 0, 0.9, 0.05, 0), jitter: range("Timing jitter", 0, 1, 0.05, 0),
		noise: range("Noise level", NONE, -0.5, 0.05, -2), noiseKind: select("Noise type", grouped(meta.noises)),
		layers: pick("Noise families", [["1", "1"], ["2", "2"], ["3", "3"]], "1"),
		extra: select("Further families", option("", "Random trained"), grouped(meta.noises.filter(n => !/mix/i.test(n.group)))),
		faultType: select("Sensor fault", option("", "None"), grouped(meta.faults)),
		faultShare: range("Faulty share", 0.05, 1, 0.05, 0.25), faultBig: pick("Fault sizes", [["", "Trained"], ["big", "Large, held out"]], ""),
		faultNote: h("p", { class: "note warn" }),
		draws: swatch("Joint draws"), curve: swatch("Curve-wide band"), marks: swatch("Sensor marks", sensorMarks.on),
		tiers: swatch("Two sensor tiers"),
		tierShare: range("Expensive share", 0, 1, 0.05, 0.25), tierNoise: range("Expensive noise factor", -2.5, -0.3, 0.05, -1.3),
		tierLabels: pick("Tier labels", [["unknown", "None"], ["correct", "Correct"], ["wrong", "Some wrong"]], "unknown"),
		tierWrong: range("Wrong labels", 0.05, 1, 0.05, 0.5),
		tierCheap: range("Faulty cheap sensors", 0, 0.8, 0.05, 0.2), tierDear: range("Faulty expensive sensors", 0, 0.1, 0.005, 0.01),
		factNoise: select("Stated noise", option("", "Not stated"), option("none", "None"), option("present", "Present")),
		factFamily: select("Stated noise family", option("", "Any family"), ...meta.facts.families.map(f => option(f.key, f.title))),
		factJumps: pick("Stated number of jumps", [["", "–"], ["0", "0"], ["1", "1"], ["2", "2"], ["3", "3"], ["some", "Some"]], ""),
		factNote: h("p", { class: "note warn" }), bare: swatch("Network B without facts"),
	};
	const val = Object.fromEntries(["h", "time", "count", "noise", "readings", "window", "dropout", "jitter", "faultShare", "tierShare", "tierNoise",
		"tierWrong", "tierCheap", "tierDear"].map(k => [k, out()]));
	const FACT_CHIPS = { level: ["Noise level"], h: ["h"], t: ["t"], healthy: ["No faults", "Some faulty"], calibrated: ["No shared errors", "Shared errors"],
		equal: ["One quality", "Two qualities"], labels: ["Labels right", "Some labels wrong"], law: ["p-Laplacian", "Another law"], flat: ["Constant pieces", "Slopes or waves"] };
	const facts = Object.fromEntries(Object.entries(FACT_CHIPS).map(([k, labels]) => [k, { state: "", labels,
		chip: h("button", { class: "kit-chip off", type: "button", text: labels[0], title: meta.facts.titles[k], "aria-pressed": "false" }) }]));
	const shared = Object.fromEntries(meta.shared.map(s => {
		const cfg = SHARED[s.key];
		return [s.key, { ...cfg, meta: s, on: false, chip: h("button", { class: "kit-chip off", type: "button", text: cfg.label, "aria-pressed": "false" }),
			input: range(s.title, cfg.min, cfg.max, cfg.step, cfg.value), text: out() }];
	}));

	const named = (name, tip) => hint(h("label", { text: name }), tip);
	const slider = (name, input, value) => h("div", { class: "ctl slider" }, typeof name === "string" ? named(name) : name, input, value);
	const line = (name, ...kids) => h("div", { class: "ctl" }, typeof name === "string" ? named(name) : name, h("div", { class: "fill" }, ...kids));
	const block = (...kids) => h("div", { class: "block" }, ...kids);
	const switchRow = (input, label) => h("label", { class: "muted" }, input, label);
	const bareRow = line("", switchRow(ui.bare, "Network B without facts"));
	bareRow.classList.add("hidden");
	const remove = tool(icon("trash", 13), "Delete this saved case", () => drop());
	const saveForm = h("form", { class: "save hidden", onsubmit: e => { e.preventDefault(); save(); } }, ui.saveName,
		h("button", { class: "btn small", type: "submit", text: "Save" }), tool(icon("x", 12), "Cancel", () => toggle(saveForm, "hidden", true)));
	ui.saveName.addEventListener("keydown", e => { if (e.key === "Escape") toggle(saveForm, "hidden", true); });
	const series = block(slider("Readings", ui.readings, val.readings), slider("Window", ui.window, val.window), line("Spacing", ui.spacing),
		line("Sensors", ui.fixed), slider(named("Dropped", "The share of earlier readings that are dropped."), ui.dropout, val.dropout),
		slider(named("Jitter", "The timing jitter as a share of the interval between readings."), ui.jitter, val.jitter));
	for (const s of Object.values(shared)) s.row = slider(named(s.label, s.meta.title), s.input, s.text);
	const errors = block(...Object.values(shared).map(s => s.row));
	const faults = block(slider("Faulty", ui.faultShare, val.faultShare), line("Sizes", ui.faultBig), ui.faultNote);
	const wrong = slider(named("Wrong", "The share of wrong tier labels."), ui.tierWrong, val.tierWrong);
	const tiers = block(slider("Expensive", ui.tierShare, val.tierShare), slider(named("Noise factor", "The noise of expensive sensors relative to cheap ones."), ui.tierNoise, val.tierNoise),
		line("Labels", ui.tierLabels), wrong, slider("Faulty cheap", ui.tierCheap, val.tierCheap), slider("Faulty expensive", ui.tierDear, val.tierDear));
	const aside = h("aside", { class: "card controls" },
		h("div", { class: "case" }, tool("‹", "Previous case", () => step(-1)), ui.case, tool("›", "Next case", () => step(1)),
			tool(icon("save", 13), "Save this case", openSave), remove),
		saveForm, h("hr"),
		line(named("Network A", "Network B estimates the same samples for comparison."), ui.checkpoint),
		line("Network B", ui.otherRun, ui.otherCheckpoint), bareRow, h("hr"),
		slider(named("h", "The boundary value at x = 0."), ui.h, val.h),
		h("div", { class: "ctl slider stack" }, named("Time", "The time of the latest reading; Play runs it forward."), val.time,
			h("div", { class: "rail" }, ui.play, ui.time)), h("hr"),
		slider("Samples", ui.count, val.count), line("Layout", ui.layout, tool(icon("refresh", 13), "New random draw", () => { state.seed = SEED(); resample(); })), h("hr"),
		slider("Noise level", ui.noise, val.noise), line("Type", ui.noiseKind),
		line(named("Families", "Further families add 0.1–1 times the noise level."), ui.layers, ui.extra),
		h("hr"),
		line(named("Series", "Earlier readings of the same field."),
			switchRow(ui.series, ui.seriesText)), series,
		line(named("Shared", "Errors common to all sensors."),
			h("div", { class: "kit-chips" }, Object.values(shared).map(s => s.chip))), errors,
		line(named("Faults", "Faulty fixed sensors of one type."), ui.faultType), faults,
		line(named("Tiers", "Cheap and expensive sensors with their own noise, faults and labels."),
			switchRow(ui.tiers, "Two sensor tiers")), tiers, h("hr"),
		line(named("Facts", "Statements the network takes as true. Noise level, h and t state their true values; the others may be false. A second click on a claim states its opposite."),
			h("div", { class: "kit-chips" }, Object.values(facts).map(f => f.chip))),
		line("Noise", ui.factNoise, ui.factFamily), line("Jumps", ui.factJumps), ui.factNote);
	const pin = () => {
		const css = getComputedStyle(document.documentElement), gap = parseFloat(css.getPropertyValue("--gap"));
		aside.style.top = `${Math.min(parseFloat(css.getPropertyValue("--bar")) + gap, innerHeight - aside.offsetHeight - gap)}px`;
	};
	new ResizeObserver(() => frame(pin)).observe(aside);
	addEventListener("resize", () => frame(pin));

	const card = (heading, note, ...kids) => { const el = kitCard(heading); hint(el.querySelector("h3"), note); el.append(...kids); return el; };
	const LEGEND = "Black: the true p(x). Blue: the estimate with its 90 % band. Orange: jump probability. Drag a handle to change p(x); double-click removes it.";
	const netCard = (title) => {
		const pill = h("span", { class: "pill" }), note = h("p", { class: "note ellipsis" });
		const tools = h("div", { class: "btns" }, pill);
		const el = card(title, LEGEND, note);
		el.querySelector("header").append(tools);
		return { el, pill, note, tools };
	};
	const A = netCard("Network A"), B = netCard("Network B");
	A.tools.prepend(h("button", { class: "btn small", type: "button", title: "Add a jump in the widest segment", onclick: () => addJump(null) }, icon("plus", 12), "Jump"),
		switchRow(ui.curve, "Curve band"), switchRow(ui.draws, "Joint draws"));
	const editor = new Plot(A.el, 320, drawEditor);
	editor.el.classList.add("editor");
	const second = new Plot(B.el, 320, field);
	B.el.append(h("p", { class: "note fair", text: "Networks and checkpoints can come from different training distributions. A network trained on a wider one (more noise kinds, faults, sensor tiers, other laws) spreads its probability over more explanations, so a difference between A and B reflects the training distribution as well as accuracy." }));
	const top = h("div", { class: "pair" }, A.el, B.el);
	const estimates = new Table("kit compact estimates");
	const estimatesCard = card("Estimates", "✓: the 90 % range holds the true value.", h("div", { class: "scroll" }, estimates.el));
	const samplesCard = card("Samples", "Grey: the true solution. Dots: the measured samples. Blue band: the estimated front.");
	samplesCard.querySelector("header").append(h("div", { class: "btns" }, switchRow(ui.marks, "Sensor marks")));
	const plot = new Plot(samplesCard, 280, solution);
	const key = samplesCard.appendChild(sensorKey());
	const sigmaCard = card("Noise level σ(x)", "Black: the true noise level. Blue: the estimate with its 90 % range.");
	const sigmaPlot = new Plot(sigmaCard, 200, spread);
	const kindCard = card("Noise type", "Probability of each noise family; orange: the true one.");
	const kindPlot = new Plot(kindCard, 200, kinds);
	const sensorsTable = new Table("kit compact");
	const sensorsCard = card("Sensors", "True faults against the estimated fault probability.", h("div", { class: "scroll" }, sensorsTable.el));
	const sharedTable = new Table("kit compact estimates");
	const presentCard = card("Noise families present", "Probability that each noise family is present; orange: the true ones.");
	const presentPlot = new Plot(presentCard, 200, kinds);
	const sharedCard = card("Shared errors", "Probability and size of each error common to all sensors.", h("div", { class: "scroll" }, sharedTable.el));
	const lower = h("div", { class: "pair" }, sensorsCard, sharedCard);
	const placement = designCard();
	panel.append(h("div", { class: "play" }, aside, h("div", { class: "stack" }, top, h("div", { class: "pair" }, estimatesCard, samplesCard),
		placement.el, h("div", { class: "pair" }, sigmaCard, kindCard), lower, presentCard)));

	function designCard() {
		const D = meta.design ?? {};
		const num = (label, v, min, max, step) => h("input", { type: "number", value: v, min, max, step, "aria-label": label });
		const inputs = {
			budget: ["Budget", num("Budget", D.budget, 0, 1e6, 0.5)], cheap: ["Cheap price", num("Cheap price", D.cheap, 0.01, 1e6, 0.5)],
			expensive: ["Expensive price", num("Expensive price", D.expensive, 0.01, 1e6, 0.5)],
			multiplier: ["Expensive noise factor", num("Expensive noise factor", D.multiplier, 0.001, 1, 0.01)],
			cheap_faults: ["Faulty cheap share", num("Faulty cheap share", D.cheap_faults, 0, 1, 0.05)],
			expensive_faults: ["Faulty expensive share", num("Faulty expensive share", D.expensive_faults, 0, 1, 0.005)],
			target: ["Target", select("Target", option("all", "Joint: p(x), h and t"), option("p(x)", "p(x)"), option("t", "Time t"))],
			horizon: ["Further readings", num("Further readings", D.horizon, 1, 8, 1)], draws: ["Draws", num("Draws", D.draws, 2, 64, 1)],
			cells: ["Candidate cells", num("Candidate cells", D.cells, 4, 64, 1)],
		};
		const suggest = h("button", { class: "btn small", text: "Suggest sensors" }), place = h("button", { class: "btn small", text: "Place", disabled: true });
		const pill = h("span", { class: "pill hidden" }), note = h("p", { class: "note" }), track = h("span", { class: "design-track hidden" });
		const sub = h("span", { class: "sub" });
		const settings = h("details", { class: "section" }, h("summary", null, h("span", { text: "Settings " }), sub),
			h("div", { class: "design-grid" }, Object.values(inputs).map(([label, el]) => h("label", null, label, el))));
		const result = h("div", { class: "stack hidden" });
		const curves = new Plot(result, 190, gains);
		result.append(h("p", { class: "design-key" }, h("b", { class: "cheap", text: "Cheap" }), " and ", h("b", { class: "expensive", text: "expensive" }),
			" sensor at each cell: gain at the horizon (solid) and now (dashed)."));
		const bought = new Table("kit compact");
		const summary = h("p", { class: "note" });
		result.append(h("div", { class: "scroll" }, bought.el), summary);
		const placed = h("div", { class: "stack hidden" });
		const after = new Plot(placed, 220, field);
		const outcome = new Table("kit compact");
		placed.append(h("p", { class: "design-key", text: "Blue: with the placed sensors. Dashed grey: without them." }), h("div", { class: "scroll" }, outcome.el));
		const el = card("Sensor placement", "Place simulates the purchases on the true field.",
			note, track, settings, result, placed);
		el.classList.add("placement");
		el.querySelector("header").append(h("div", { class: "design-tools" }, pill, suggest, place));
		const values = () => Object.fromEntries(Object.entries(inputs).map(([k, [, el]]) => [k, el.tagName === "SELECT" ? el.value : +el.value]));
		suggest.addEventListener("click", () => run());
		place.addEventListener("click", () => put());
		for (const [, el] of Object.values(inputs)) el.addEventListener("change", () => paint());

		async function run() {
			if (!state.sim || !runs.name || state.design?.running) return;
			const id = Math.random().toString(36).slice(2), body = { ...source(), observe: spec(), design: values(), id };
			const watch = live().sub({ sub: "design" }, msg => { if (msg.kind === "json" && msg.value?.id === id && state.design?.id === id) { state.design.progress = msg.value; paint(); } });
			state.design = { id, key: JSON.stringify(body.observe), body, running: true, progress: null };
			paint();
			try { state.design.result = await api("/api/play/suggest", { method: "POST", body }); }
			catch (error) { state.design.error = error.message; }
			finally { watch.close(); state.design.running = false; paint(); }
		}

		function reset(f) {
			for (const [k, v] of Object.entries({ ...D, ...f.design })) if (inputs[k]) inputs[k][1].value = v;
			if (!state.design?.running) state.design = null;
		}

		async function put() {
			const d = state.design;
			if (!d?.result || d.placing) return;
			d.placing = true;
			paint();
			try { d.placed = await api("/api/play/place", { method: "POST", body: { ...d.body, purchases: d.result.purchases, interval: d.result.interval } }); }
			catch (error) { d.error = error.message; }
			finally { d.placing = false; paint(); }
		}

		function render() {
			const d = state.design, r = d?.result, stale = !!d && d.key !== (state.sim ? JSON.stringify(spec()) : d.key);
			const v = values();
			text(sub, t`budget ${fixed(v.budget, 1)} · prices ${fixed(v.cheap, 1)} and ${fixed(v.expensive, 1)} · ${v.target === "all" ? "joint" : v.target} · ${v.horizon} further readings`);
			suggest.disabled = !state.sim || !runs.name || !!d?.running || hand();
			place.disabled = !r || stale || !!d?.placing || !r.purchases.length;
			toggle(pill, "hidden", !d);
			const [kind, label] = !d ? ["pending", ""] : d.running ? ["running", "scoring"] : d.error ? ["error", "error"] : stale ? ["pending", "stale"] : d.placing ? ["running", "placing"] : ["finished", d.placed ? "placed" : "ready"];
			attr(pill, "data-state", kind);
			text(pill, label);
			const pr = d?.progress;
			toggle(track, "hidden", !d?.running);
			if (d?.running) bar(track, pr?.total ? pr.done / pr.total : 0);
			text(note, !d ? (hand() ? "Placement needs a drawn layout." : "Suggests which sensors to buy within the budget.")
				: d.running ? `${t(pr?.note ?? "Drawing truths.")} ${pr?.total ? t`${pr.done} of ${pr.total} evaluations` : ""}`
				: d.error ? d.error : stale ? "The case changed after the suggestion: suggest again." : summaryText(r));
			toggle(result, "hidden", !r || stale);
			toggle(placed, "hidden", !d?.placed || stale);
			if (!r || stale) return;
			curves.show({ x: r.x, curves: r.curves, bought: r.purchases });
			const name = p => p.kind === "pack" ? t`${p.x.length} cheap sensors` : p.kind === "replace" ? t`expensive, replaces sensor ${p.sensor + 1}` : p.tier === "expensive" ? t("expensive sensor") : t("cheap sensor");
			bought.render(r.purchases.length ? ["", "Purchase", "Position", "Price", "Gain at the horizon", "Gain now"] : [], r.purchases.map((p, i) => [String(i + 1), { text: name(p), alt: t`round ${p.round + 1}` },
				p.x.map(x => fixed(x, 3)).join(", "), fixed(p.price, 1), { text: `${fixed(p.gain, 2)} ± ${fixed(p.se, 2)}`, alt: "nats, marginal in its round" }, p.immediate == null ? "–" : fixed(p.immediate, 2)]));
			text(summary, t`${r.draws} draws · ${r.evaluations} evaluations · ${r.seconds.toFixed(0)} s · standard error ${fixed(r.noise, 3)} nats`);
			if (d.placed) renderPlaced(d.placed);
		}

		function summaryText(r) {
			if (!r.purchases.length) return "No purchase raises the score by more than two standard errors.";
			const sp = r.split, n = r.sensors;
			const count = k => n[k] === 1 ? t("1 sensor") : t`${n[k]} sensors`;
			return `${t`Spent ${fixed(r.spent, 1)} of ${fixed(r.budget, 1)}`}: ${t`cheap ${fixed(sp.cheap, 1)}`} (${count("cheap")}), ${t`expensive ${fixed(sp.expensive, 1)}`} (${count("expensive")}) · ${t`predicted gain ${fixed(r.gain, 2)} ± ${fixed(r.se, 2)} nats at the horizon`}${r.immediate == null ? "" : ", " + t`${fixed(r.immediate, 2)} now`}`;
		}

		function renderPlaced(o) {
			after.show({ cells: cellsOf(state.field), jumps: state.field.breaks, band: o.with.estimate.field, base: o.without.estimate.field, front: o.front, lo: 2, hi: HI });
			const share = v => v == null ? "–" : `${(100 * v).toFixed(0)} %`, dec = v => v == null ? "–" : fixed(v, 3);
			const row = (label, key, show, better) => {
				const a = o.without[key], b = o.with[key], d = o.change[key];
				if (a == null) return null;
				const good = d == null || show(Math.abs(d)) === show(0) ? null : (better > 0) === (d > 0);
				return [label, show(a), show(b), { text: d == null ? "–" : `${good == null ? "±" : d > 0 ? "+" : "−"}${show(Math.abs(d))}`, cls: good == null ? null : good ? "in" : "out" }];
			};
			outcome.render(["At the horizon", "Without", "With", "Change"], [
				row("p(x) error behind the front", "field", dec, -1), row("p(x) 90 % range holds", "cover", share, 1),
				row("t error, decades", "t", dec, -1), row("t 90 % range holds", "t_cover", share, 1),
				row("Log score of p(x), nats per point", "score_p(x)", dec, 1), row("Log score of t, nats", "score_t", dec, 1),
				row("Joint log score, nats", "score", dec, 1),
			].filter(Boolean));
		}

		return { el, render, reset };
	}

	const level = () => +ui.noise.value <= NONE + 1e-9 ? 0 : 10 ** +ui.noise.value;
	const hand = () => ui.layout.value === "hand";
	const choice = (list, key) => list.find(i => i.key === key);
	const steady = () => !ui.series.checked || ui.fixed.value === "fixed";
	const readings = () => hand() || !ui.series.checked ? 1 : +ui.readings.value;
	const source = () => ({ run: runs.name, checkpoint: ui.checkpoint.value || null });
	const label = src => `${runs.title?.(src.run) ?? src.run}${src.checkpoint ? " · " + t`backup ${src.checkpoint}` : ""}${src.bare ? " · " + t("without facts") : ""}`;
	const stated = () => ({ ...Object.fromEntries(Object.entries(facts).filter(([, f]) => f.state).map(([k, f]) => [k, f.state === "yes"])),
		...(ui.factNoise.value ? { noise: ui.factNoise.value } : {}), ...(ui.factFamily.value ? { family: ui.factFamily.value } : {}),
		...(ui.factJumps.value !== "" ? { jumps: ui.factJumps.value === "some" ? "some" : +ui.factJumps.value } : {}) });

	function spec() {
		const sim = state.sim, fault = ui.faultType.value, tiered = ui.tiers.checked && !hand();
		return { cells: cellsOf(state.field), h: sim.h, t: sim.t[state.index], hit: sim.hit, layout: ui.layout.value, n: +ui.count.value, x: hand() ? state.hand : null,
			readings: readings(), window: 10 ** +ui.window.value, spacing: ui.spacing.value, fixed: steady(), dropout: +ui.dropout.value, jitter: +ui.jitter.value,
			noise: ui.noiseKind.value, level: level(), layers: +ui.layers.value, extra: ui.extra.value || null,
			shared: Object.fromEntries(Object.entries(shared).filter(([, s]) => s.on).map(([k, s]) => [k, s.send(+s.input.value)])),
			fault: fault ? { type: fault, share: +ui.faultShare.value, big: ui.faultBig.value === "big" } : null, seed: state.seed,
			tiers: tiered ? { share: +ui.tierShare.value, multiplier: 10 ** +ui.tierNoise.value, labels: ui.tierLabels.value, wrong: +ui.tierWrong.value, cheap: +ui.tierCheap.value, expensive: +ui.tierDear.value } : null,
			facts: stated(), shape: { jumps: state.field.breaks.length, flat: state.field.segments.every(pts => pts.every(pt => pt.p === pts[0].p)) } };
	}

	function truth() {
		const sim = state.sim, t = sim.t[state.index], front = sim.front[state.index];
		const arrived = sim.hit != null && t >= sim.hit;
		return { t, front, arrived, remaining: sim.hit != null && !arrived ? sim.hit - t : null, h: sim.h };
	}

	function status(kind, label, note = null) {
		state.pill = [kind, label];
		if (note != null) state.note = note;
		paint();
	}

	let solveTimer = null, predictTimer = null;
	const scheduleSolve = () => { clearTimeout(solveTimer); solveTimer = setTimeout(solve, 120); };
	const schedulePredict = () => { clearTimeout(predictTimer); predictTimer = setTimeout(predictNow, 40); };

	async function solve() {
		const id = ++state.solving;
		const previous = state.sim ? { front: state.sim.front[state.index], stage: state.sim.hit ? state.sim.t[state.index] / state.sim.hit : null } : null;
		status("pending", "solving");
		try {
			const sim = await api("/api/play/solve", { method: "POST", body: { cells: cellsOf(state.field), h: 10 ** +ui.h.value } });
			if (id !== state.solving) return;
			state.sim = sim;
			state.index = state.at != null ? Math.min(state.at, sim.t.length - 1) : keepIndex(sim, previous);
			state.at = null;
			await predictNow();
		} catch (error) { if (id === state.solving) status("error", "error", t`Solver error: ${error.message}`); }
	}

	function keepIndex(sim, previous) {
		const fronts = sim.front;
		const hitIndex = sim.hit ? sim.t.findIndex(t => t >= sim.hit) : fronts.length;
		const closest = (from, to, score) => { let best = from; for (let i = from; i < to; i++) if (score(i) < score(best)) best = i; return best; };
		if (!previous) return closest(0, hitIndex, i => Math.abs(fronts[i] - 0.7));
		if (previous.stage != null && previous.stage >= 1 && sim.hit) return closest(hitIndex, sim.t.length, i => Math.abs(Math.log(sim.t[i] / sim.hit / previous.stage)));
		return closest(0, hitIndex, i => Math.abs(fronts[i] - previous.front));
	}

	async function predictNow() {
		if (!state.sim) return;
		if (!runs.name) { status("pending", "no run"); return; }
		const id = ++state.predicting;
		if (hand() && !state.hand.length) { state.pred = state.observed = null; status("pending", "add samples"); return; }
		try {
			const pred = await api("/api/play/predict", { method: "POST", body: { ...source(), second: state.second, observe: spec() } });
			if (id !== state.predicting) return;
			state.pred = pred;
			state.observed = pred.observed;
			status("finished", "ready", `${label(source())} · ${t`step ${pred.step.toLocaleString()}`}`);
		} catch (error) { if (id === state.predicting) status("error", "error", error.message); }
	}

	function drawEditor(c, W, H, d, p) {
		const g = field(c, W, H, d, p);
		c.strokeStyle = p.ink2; c.lineWidth = 1; c.setLineDash([4, 3]);
		for (const b of state.field.breaks) { c.beginPath(); c.moveTo(g.sx(b), g.top); c.lineTo(g.sx(b), g.base); c.stroke(); }
		c.setLineDash([]);
		c.fillStyle = p.surface; c.strokeStyle = p.ink; c.lineWidth = 2;
		for (const pts of state.field.segments) for (const pt of pts) { c.beginPath(); c.arc(g.sx(pt.x), g.sy(pt.p), 6, 0, 7); c.fill(); c.stroke(); }
		return g;
	}

	function toData(e) {
		const { sx, top, base } = editor.geometry;
		return { x: Math.min(1, Math.max(0, (e.offsetX - sx(0)) / (sx(1) - sx(0)))), p: clampP(2 + (base - e.offsetY) / (base - top) * (HI - 2)) };
	}

	function hit(e) {
		const g = editor.geometry;
		if (!g) return null;
		for (const [k, pts] of state.field.segments.entries()) for (const [j, pt] of pts.entries()) if (Math.hypot(g.sx(pt.x) - e.offsetX, g.sy(pt.p) - e.offsetY) < 10) return { kind: "point", k, j };
		if (e.offsetY < g.top || e.offsetY > g.base) return null;
		const k = state.field.breaks.findIndex(b => Math.abs(g.sx(b) - e.offsetX) < 7);
		return k >= 0 ? { kind: "jump", k } : null;
	}

	let drag = null;
	editor.canvas.addEventListener("pointerdown", e => {
		if (e.button !== 0 || !editor.geometry) return;
		drag = { target: hit(e), moved: false };
		editor.canvas.setPointerCapture(e.pointerId);
		e.preventDefault();
	});
	editor.canvas.addEventListener("pointermove", e => {
		if (!editor.geometry) return;
		if (!drag) { const t = hit(e); frame(() => attr(editor.canvas, "data-cursor", t ? (t.kind === "point" ? "grab" : "move") : "add")); return; }
		if (!drag.target) return;
		drag.moved = true;
		const d = toData(e), f = state.field, t = drag.target;
		if (t.kind === "point") {
			const [a, b] = segmentRange(f, t.k);
			const pt = f.segments[t.k][t.j];
			pt.x = Math.min(b - 0.002, Math.max(a + 0.002, d.x));
			pt.p = d.p;
			f.segments[t.k].sort((u, v) => u.x - v.x);
			t.j = f.segments[t.k].indexOf(pt);
		} else {
			const lo = (t.k ? f.breaks[t.k - 1] : 0) + 0.02, hi = (t.k + 1 < f.breaks.length ? f.breaks[t.k + 1] : 1) - 0.02;
			f.breaks[t.k] = Math.min(hi, Math.max(lo, d.x));
			for (const k of [t.k, t.k + 1]) { const [a, b] = segmentRange(f, k); for (const pt of f.segments[k]) pt.x = Math.min(b - 0.002, Math.max(a + 0.002, pt.x)); }
		}
		edited();
	});
	editor.canvas.addEventListener("pointerup", e => {
		const done = drag;
		drag = null;
		if (!done || done.target || !editor.geometry) return;
		const d = toData(e);
		if (e.shiftKey) addJump(d.x); else addPoint(d);
	});
	editor.canvas.addEventListener("pointercancel", () => { drag = null; });
	editor.canvas.addEventListener("dblclick", e => {
		const t = hit(e);
		if (t?.kind === "point") removePoint(t.k, t.j);
		else if (t?.kind === "jump") removeJump(t.k);
	});

	plot.canvas.addEventListener("click", e => {
		const g = plot.geometry;
		if (!hand() || !g) return;
		const x = Math.min(1, Math.max(0, (e.offsetX - g.sx(0)) / (g.sx(1) - g.sx(0))));
		const near = state.hand.findIndex(v => Math.abs(g.sx(v) - e.offsetX) < 6);
		if (near >= 0) state.hand.splice(near, 1); else state.hand.push(x);
		state.hand.sort((a, b) => a - b);
		resample();
	});

	function edited() { paint(); scheduleSolve(); }
	function resample() { paint(); schedulePredict(); }

	function addPoint(d) {
		const f = state.field, k = f.breaks.filter(b => b <= d.x).length;
		f.segments[k].push({ x: d.x, p: d.p });
		f.segments[k].sort((a, b) => a.x - b.x);
		edited();
	}

	function removePoint(k, j) {
		if (state.field.segments[k].length > 1) { state.field.segments[k].splice(j, 1); edited(); }
	}

	function addJump(x) {
		const f = state.field;
		if (x == null) {
			const edges = [0, ...f.breaks, 1];
			let best = 0;
			for (let k = 1; k < edges.length - 1; k++) if (edges[k + 1] - edges[k] > edges[best + 1] - edges[best]) best = k;
			x = (edges[best] + edges[best + 1]) / 2;
		}
		if ([0, ...f.breaks, 1].some(b => Math.abs(b - x) < 0.03)) return;
		const k = f.breaks.filter(b => b <= x).length;
		const v = valueAt(f, x), shift = v > 9 ? -2.5 : 2.5;
		const left = f.segments[k].filter(pt => pt.x < x), right = f.segments[k].filter(pt => pt.x >= x).map(pt => ({ x: pt.x, p: clampP(pt.p + shift) }));
		const [a, b] = segmentRange(f, k);
		if (!left.length) left.push({ x: (a + x) / 2, p: v });
		if (!right.length) right.push({ x: (x + b) / 2, p: clampP(v + shift) });
		f.breaks.splice(k, 0, x);
		f.segments.splice(k, 1, left, right);
		edited();
	}

	function removeJump(k) {
		const f = state.field;
		f.segments.splice(k, 2, [...f.segments[k], ...f.segments[k + 1]]);
		f.breaks.splice(k, 1);
		edited();
	}

	const view = pr => ({ band: pr?.field, curve: ui.curve.checked ? pr?.curve : null, samples: ui.draws.checked ? pr?.samples : null, jumpProb: pr?.jumps });

	const paint = coalesce(() => {
		const tr = state.sim ? truth() : null, pr = state.pred, o = state.observed, other = pr?.second;
		const cells = cellsOf(state.field), base = { cells, jumps: state.field.breaks, front: tr?.front, lo: 2, hi: HI };
		editor.show({ ...base, ...view(pr) });
		toggle(B.el, "hidden", !state.second);
		toggle(top, "single", !state.second);
		if (state.second) second.show(other?.error ? { empty: other.error } : { ...base, ...view(other) });
		attr(A.pill, "data-state", state.pill[0]);
		text(A.pill, state.pill[1]);
		text(A.note, state.note);
		const bState = !state.second ? null : other?.error ? ["error", "error"] : other ? ["finished", "ready"] : ["pending", "waiting"];
		if (bState) { attr(B.pill, "data-state", bState[0]); text(B.pill, bState[1]); text(B.note, other?.step != null ? `${label(state.second)} · ${t`step ${other.step.toLocaleString()}`}` : label(state.second)); }
		renderSamples(tr, pr, o);
		sigmaPlot.show(!o ? { empty: "Waiting for samples…" } : pr && !pr.sigma ? { empty: "This checkpoint has no σ(x) head." } : { truth: o.sigma, band: pr?.sigma });
		kindPlot.show(pr && !pr.kind ? { empty: "This checkpoint has no noise-type head." } : { probs: pr?.kind, names: meta.classes, truth: o?.kind });
		renderSensors(pr, o);
		renderShared(pr, o);
		renderEstimates(tr, pr, o);
		renderControls(tr);
		placement.render();
	});

	function renderSamples(tr, pr, o) {
		if (!state.sim || !o) { plot.show({ empty: state.sim ? "Waiting for samples…" : "Solving…" }); return; }
		const take = r => o.x.map((x, i) => [x, o.u[i], o.sensor[i], i]).filter((_, i) => o.reading[i] === r);
		const latest = take(0), shapes = ui.marks.checked;
		const mark = s => { const n = o.sensors?.[s], label = n?.tier_label ?? 0; return { label, faulty: n?.label > 0, flagged: pr?.fault?.[s]?.[0] > 0.5, doubted: doubted(label, pr?.tier?.[s]) }; };
		const history = o.profiles.slice(1).map((profile, k) => ({ profile, x: take(k + 1).map(s => s[0]), u: take(k + 1).map(s => s[1]), marks: take(k + 1).map(s => ({ ...mark(s[2]), flagged: false, doubted: false })) })).reverse();
		const marks = latest.map(([, , s]) => mark(s));
		const d = state.design, fresh = d?.result && d.key === JSON.stringify(spec());
		const placed = fresh && d.placed ? d.placed.bought : null;
		const suggested = fresh && !placed ? d.result.purchases.flatMap(p => p.x.map(x => ({ x, tier: p.tier === "expensive" ? 1 : 0 }))) : null;
		plot.show({ profile: o.profiles[0], x: latest.map(s => s[0]), u: latest.map(s => s[1]), front: tr?.front, band: pr?.front, history, marks, shapes, placed, suggested });
		key.update(keyOf(marks, history, { placed: !!placed?.length, suggested: !!suggested?.length }, shapes));
		attr(plot.canvas, "data-cursor", hand() ? "add" : null);
	}

	function renderSensors(pr, o) {
		const rows = o?.sensors ?? [], tiered = rows.some(s => s.tier >= 0), shown = rows.some(s => s.label > 0) || !!pr?.fault || tiered;
		toggle(sensorsCard, "hidden", !shown || !rows.length);
		if (!shown || !rows.length) return;
		const name = k => meta.fault_classes[k] ?? "–", tiers = ["cheap", "expensive"], labels = ["no label", "labeled cheap", "labeled expensive"];
		const listed = rows.map((s, i) => [s, i, pr?.fault?.[i], pr?.tier?.[i]]).filter(([s, , f, t]) => s.label > 0 || f?.[0] > 0.5 || s.tier === 1 || doubted(s.tier_label, t) || (t && s.tier >= 0 && (t[0] > 0.5) !== (s.tier === 1)));
		const quiet = rows.length - listed.length;
		const tierCells = (s, t) => !tiered ? [] : [{ text: tiers[s.tier] ?? "–", alt: labels[s.tier_label] ?? "" },
			{ text: t ? `${(100 * t[0]).toFixed(0)} %` : "–", alt: t && doubted(s.tier_label, t) ? "label doubted" : "", cls: t && s.tier >= 0 ? (t[0] > 0.5) === (s.tier === 1) ? "in" : "out" : null }];
		sensorsTable.render(["Sensor", "True fault", "Network A", "Most likely", ...(tiered ? ["True tier", "P(expensive)"] : [])], [...listed.map(([s, i, f, t]) => {
			const flagged = f ? f[0] > 0.5 : null, faulty = s.label > 0;
			return [String(i + 1), { text: faulty ? meta.faults.find(m => m.key === s.family)?.title ?? s.family : "healthy", alt: faulty && !s.visible ? "no visible effect" : "" },
				{ text: f ? `${(100 * f[0]).toFixed(0)} %` : "–", cls: flagged == null ? null : flagged === (faulty && s.visible) ? "in" : "out" }, f ? name(f[1]) : "–", ...tierCells(s, t)];
		}), ...(quiet ? [[t`${quiet} more`, "healthy", pr?.fault ? "not flagged" : "–", "", ...(tiered ? ["cheap", ""] : [])]] : [])]);
	}

	function renderShared(pr, o) {
		const shown = !!(pr?.present || pr?.shared);
		toggle(sharedCard, "hidden", !shown);
		toggle(presentCard, "hidden", !pr?.present);
		toggle(lower, "single", !shown || sensorsCard.classList.contains("hidden"));
		if (!shown) return;
		if (pr.present) presentPlot.show({ probs: pr.present, names: meta.classes, truth: o?.present ?? null });
		const drawn = o ? SHARED_KEYS.map(name => { const v = o.shared?.[name]; return { on: v != null, size: v == null ? null : name === "censor" ? Math.log10(v) : v }; }) : null;
		sharedTable.render(pr.shared ? SHARED_HEAD : [], pr.shared ? sharedRows(pr.shared, drawn) : []);
	}

	function renderEstimates(tr, pr, o) {
		const nets = [["Network A", pr], ...(state.second ? [["Network B", pr?.second?.error ? null : pr?.second]] : [])];
		const results = nets.map(([, r]) => r);
		const cells = cellsOf(state.field), truthAt = QUERY_X.map(x => cells[Math.floor(x * CELLS)]);
		const reached = QUERY_X.map(x => tr != null && x < tr.front);
		const median = v => { const s = v.filter(Number.isFinite).sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : null; };
		const pow = v => sci(10 ** v), dec = v => fixed(v, 3), log = v => v == null ? null : Math.log10(v);
		const scalar = (name, truthValue, key, show) => [name, truthValue == null ? "–" : show(truthValue), ...results.map(r => {
			const q = r?.[key];
			if (!q || q[1] == null) return "–";
			const ranged = q[0] != null && q[2] != null && q[0] !== q[2];
			const mark = ranged && truthValue != null ? inside(q, truthValue) : "";
			return { text: show(q[1]) + (mark ? ` ${mark.slice(0, 1)}` : ""), alt: ranged ? `${show(q[0])} – ${show(q[2])}` : "", cls: mark ? (mark.startsWith("✓") ? "in" : "out") : null };
		})];
		const fieldRow = (name, fn) => [name, "", ...results.map(r => r?.field ? fn(r.field) : "–")];
		const trained = results.find(r => r?.range)?.range.trained, out = tr && trained ? outsideTruth(Math.log10(tr.h), cells, tr.front, trained) : null;
		const rangeRow = [trained ? { text: "Trained range", tip: trainedText(trained) } : "Trained range", out == null ? "–" : out ? "outside" : "inside", ...results.map(r => {
			const v = rangeVerdict(r?.range);
			return !v ? "–" : { text: v.text, alt: v.alt, tip: v.tip, cls: out == null ? (v.flagged ? "out" : null) : v.flagged === out ? "in" : "out" };
		})];
		estimates.render(["", "True", ...nets.map(([n]) => n)], [
			rangeRow,
			fieldRow("p(x) median error", f => fixed(median(f.map((q, i) => reached[i] ? Math.abs(q[1] - truthAt[i]) : NaN)), 2)),
			fieldRow("p(x) 90 % range holds", f => {
				const keep = f.map((q, i) => reached[i] && q[0] !== q[2] ? (q[0] <= truthAt[i] && truthAt[i] <= q[2]) : null).filter(v => v != null);
				return keep.length ? `${(100 * keep.filter(Boolean).length / keep.length).toFixed(0)} %` : "–";
			}),
			scalar("Boundary value h", log(tr?.h), "h", pow),
			scalar("Time t", log(tr?.t), "t", pow),
			scalar("Front position", tr?.front, "front", dec),
			scalar("Time to reach x = 1", log(tr?.remaining), "remaining", pow),
			scalar("Noise / h", o?.noise, "noise", noiseText),
			["Noise type", o ? meta.classes[o.kind] : "–", ...results.map(r => {
				if (!r?.kind) return "–";
				const best = r.kind.indexOf(Math.max(...r.kind)), mark = best === o?.kind;
				return { text: topKinds(r.kind, meta.classes, 1)[0] + (o ? (mark ? " ✓" : " ✗") : ""), alt: topKinds(r.kind, meta.classes, 2)[1], cls: o ? (mark ? "in" : "out") : null };
			})],
			["Front has reached x = 1", tr ? (tr.arrived ? "yes" : "no") : "–", ...results.map(r => r?.arrived == null ? "–" : t`${(100 * r.arrived).toFixed(0)} % yes`)],
		]);
	}

	function say(el, value, warn = null, title = null) {
		text(el, value);
		toggle(el, "warn", !!warn);
		attr(el, "title", warn ? `${t(value)}: ${t(warn)}` : title);
	}

	function flag(el, warn) {
		toggle(el, "warn", !!warn);
		attr(el, "title", warn || null);
	}

	const pct = (v, d = 0) => `${(100 * v).toFixed(d)} %`;
	const pool = group => /held out/i.test(group ?? "") ? "Held out: never seen in training." : group === "Trained as unknown" ? "In the pool that training labels unknown." : null;

	function renderControls(tr) {
		const trained = meta.trained, hv = 10 ** +ui.h.value, n = hand() ? state.hand.length : +ui.count.value, [nLo, nHi] = trained.n, r = readings();
		say(val.h, sci(hv), (hv < 0.03 || hv > 30) && t`outside the trained ${0.03}–${30}`);
		say(val.count, hand() ? t`${n} by hand` : String(n), (n < nLo || n > nHi) && t`outside the trained ${nLo}–${nHi}`);
		ui.count.disabled = hand();
		flag(ui.layout, pool(choice(meta.layouts, ui.layout.value)?.group));
		const sensors = Math.max(1, Math.floor(n / r)), w = 10 ** +ui.window.value, on = ui.series.checked && !hand();
		ui.series.disabled = hand();
		text(ui.seriesText, hand() ? "Needs a drawn layout" : on ? t`${r} readings` : "One reading");
		toggle(series, "hidden", !on);
		say(val.readings, `${r} × ${sensors}`, null, t`${r} readings of ${sensors} sensors`);
		say(val.window, t`${sci(w)} × hit`, (w < trained.window[0] || w > trained.window[1]) && t`outside the trained ${trained.window[0]}–${trained.window[1]}`);
		say(val.dropout, pct(+ui.dropout.value));
		say(val.jitter, `±${pct(+ui.jitter.value)}`);
		const [sLo, sHi] = trained.sigma, v = level(), jitter = ui.noiseKind.value === "jitter";
		say(val.noise, v === 0 ? "none" : jitter ? t`${sci(100 * v)} % in x` : t`${sci(100 * v)} % of h`,
			v > sHi && !jitter ? t`above the trained ${100 * sHi} %` : v > 0 && v < sLo ? t`below the trained ${100 * sLo} %` : null);
		flag(ui.noiseKind, pool(choice(meta.noises, ui.noiseKind.value)?.group));
		toggle(ui.extra, "hidden", ui.layers.value === "1");
		let shown = false;
		for (const [name, s] of Object.entries(shared)) {
			const off = (name === "drift" || name === "clock") && r === 1, size = Math.abs(s.send(+s.input.value)), [lo, hi] = s.meta.trained;
			s.chip.disabled = off;
			toggle(s.chip, "off", !s.on || off);
			attr(s.chip, "aria-pressed", String(s.on));
			attr(s.chip, "title", `${t(s.meta.title)}: ${off ? t("needs two readings or more") : t`trained ${s.trained(s.meta.trained)}`}`);
			toggle(s.row, "hidden", !s.on || off);
			shown ||= s.on && !off;
			say(s.text, s.show(+s.input.value), (size < lo || size > hi) && t`trained ${s.trained(s.meta.trained)}`);
		}
		toggle(errors, "hidden", !shown);
		for (const f of Object.values(facts)) {
			toggle(f.chip, "off", !f.state);
			attr(f.chip, "aria-pressed", String(!!f.state));
			text(f.chip, f.labels[f.state === "no" ? 1 : 0]);
		}
		const untrue = (state.observed?.facts ?? []).filter(f => !f.true).map(f => t(meta.facts.titles[f.key] ?? f.key));
		text(ui.factNote, untrue.length ? t`False here: ${untrue.join(", ")}.` : "");
		toggle(ui.factNote, "hidden", !untrue.length);
		const fault = choice(meta.faults, ui.faultType.value), share = +ui.faultShare.value, tiered = ui.tiers.checked && !hand();
		toggle(faults, "hidden", !fault);
		flag(ui.faultType, pool(fault?.group));
		ui.faultShare.disabled = tiered;
		say(val.faultShare, tiered ? "per tier" : t`${Math.max(1, Math.round(share * sensors))} of ${sensors}`,
			!tiered && share > trained.crowd[1] && t`above the trained ${100 * trained.crowd[1]} %`);
		const problem = !fault ? "" : hand() || !steady() ? "Faults need fixed sensors." : r < fault.least ? t`Needs ${fault.least} readings or more.` : "";
		text(ui.faultNote, problem);
		toggle(ui.faultNote, "hidden", !problem);
		const [mLo, mHi] = trained.precision, [cLo, cHi] = trained.cheap_faults, [, eHi] = trained.expensive_faults;
		const factor = 10 ** +ui.tierNoise.value, cheap = +ui.tierCheap.value, dear = +ui.tierDear.value;
		ui.tiers.disabled = hand();
		toggle(tiers, "hidden", !tiered);
		toggle(ui.fixed, "off", tiered);
		attr(ui.fixed, "title", tiered ? "Sensor tiers use fixed sensors." : null);
		toggle(wrong, "hidden", ui.tierLabels.value !== "wrong");
		say(val.tierShare, t`${Math.round(+ui.tierShare.value * sensors)} of ${sensors}`);
		say(val.tierNoise, `×${sci(factor)}`, (factor < mLo || factor > mHi) && t`outside the trained ${mLo}–${mHi}`);
		say(val.tierWrong, pct(+ui.tierWrong.value));
		say(val.tierCheap, pct(cheap), (cheap < cLo || cheap > cHi) && t`trained ${100 * cLo}–${100 * cHi} %`);
		say(val.tierDear, pct(dear, 1), dear > eHi && t`trained at most ${100 * eHi} %`);
		toggle(remove, "hidden", !ui.case.value.startsWith("s"));
		if (state.playing !== !!state.timer) {
			state.playing = !!state.timer;
			ui.play.replaceChildren(icon(state.playing ? "pause" : "play", 13));
			attr(ui.play, "title", state.playing ? "Pause" : "Play");
			attr(ui.play, "aria-label", state.playing ? "Pause" : "Play");
		}
		if (!state.sim) { say(val.time, "Solving…"); return; }
		const sim = state.sim;
		attr(ui.time, "max", sim.t.length - 1);
		if (+ui.time.value !== state.index) ui.time.value = state.index;
		const stage = sim.hit == null ? t("no hit") : tr.arrived ? t`${sci(tr.t / sim.hit)} × hit` : t`${(100 * tr.t / sim.hit).toPrecision(3)} % of hit`;
		say(val.time, `t = ${sci(tr.t)} · ${t`front ${tr.front.toFixed(3)}`} · ${stage}`, null, `t = ${sci(tr.t)} · ${t`front at x = ${tr.front.toFixed(3)}`} · ${sim.hit == null ? t("the front never reaches x = 1 in the solved window") : tr.arrived ? t`${sci(tr.t / sim.hit)} × the hitting time` : t`${(100 * tr.t / sim.hit).toPrecision(3)} % of the hitting time`}`);
	}

	ui.h.addEventListener("input", edited);
	ui.time.addEventListener("input", () => { state.index = +ui.time.value; resample(); });
	for (const el of [ui.count, ui.noise, ui.readings, ui.window, ui.dropout, ui.jitter, ui.faultShare, ui.tierShare, ui.tierNoise, ui.tierWrong, ui.tierCheap, ui.tierDear, ...Object.values(shared).map(s => s.input)]) el.addEventListener("input", resample);
	for (const el of [ui.layout, ui.noiseKind, ui.layers, ui.extra, ui.series, ui.spacing, ui.fixed, ui.faultType, ui.faultBig, ui.tiers, ui.tierLabels]) el.addEventListener("change", resample);
	for (const s of Object.values(shared)) s.chip.addEventListener("click", () => { s.on = !s.on; resample(); });
	for (const f of Object.values(facts)) f.chip.addEventListener("click", () => { f.state = { "": "yes", yes: f.labels.length > 1 ? "no" : "", no: "" }[f.state]; resample(); });
	for (const el of [ui.factNoise, ui.factFamily, ui.factJumps]) el.addEventListener("change", resample);
	ui.bare.addEventListener("change", () => chooseSecond());
	ui.draws.addEventListener("change", paint);
	ui.marks.addEventListener("change", () => { sensorMarks.on = ui.marks.checked; paint(); });
	ui.curve.addEventListener("change", paint);
	ui.play.addEventListener("click", () => {
		if (state.timer) { clearInterval(state.timer); state.timer = null; paint(); return; }
		state.timer = setInterval(() => {
			if (!state.sim) return;
			state.index = (state.index + 2) % state.sim.t.length;
			resample();
		}, 150);
		paint();
	});

	async function backups(run, el, still) {
		const list = await api(`/api/runs/${encodeURIComponent(run)}/backups`).catch(() => []);
		if (!still()) return;
		const shown = (Array.isArray(list) ? list : []).sort((a, b) => (b.update ?? -1) - (a.update ?? -1));
		el.replaceChildren(option("", "Latest checkpoint"), ...shown.map(b => option(b.name, b.update == null ? b.name : t`Backup at step ${fmt.num(b.update)}`)));
		el.hidden = !shown.length;
	}

	function chooseSecond() {
		const run = ui.otherRun.value;
		state.second = run ? { run, checkpoint: ui.otherCheckpoint.value || null, bare: ui.bare.checked } : null;
		toggle(ui.otherCheckpoint, "hidden", !run);
		toggle(bareRow, "hidden", !run);
		resample();
	}

	ui.otherRun.addEventListener("change", () => {
		const run = ui.otherRun.value;
		ui.otherCheckpoint.replaceChildren(option("", "Latest checkpoint"));
		if (run) backups(run, ui.otherCheckpoint, () => ui.otherRun.value === run);
		chooseSecond();
	});
	ui.otherCheckpoint.addEventListener("change", chooseSecond);
	ui.checkpoint.addEventListener("change", () => { status("pending", "loading"); predictNow(); });

	const bound = el => ({ get: () => el.type === "checkbox" ? el.checked : el.value,
		set: v => { if (el.type === "checkbox") el.checked = !!v; else if (!el.options || [...el.options].some(o => o.value === String(v))) el.value = v; } });
	const chosen = (el, to = v => String(v), from = v => v) => ({ get: () => from(el.value), set: v => el.set(to(v)) });
	const SETTINGS = { h: bound(ui.h), count: bound(ui.count), layout: bound(ui.layout),
		readings: { get: () => ui.series.checked ? ui.readings.value : "1", set: v => { ui.series.checked = +v > 1; if (+v > 1) ui.readings.value = v; } },
		window: bound(ui.window), spacing: chosen(ui.spacing), fixed: chosen(ui.fixed, v => v ? "fixed" : "moving", v => v === "fixed"),
		dropout: bound(ui.dropout), jitter: bound(ui.jitter), noise: bound(ui.noise), noiseKind: bound(ui.noiseKind), layers: chosen(ui.layers), extra: bound(ui.extra),
		faultType: bound(ui.faultType), faultShare: bound(ui.faultShare), faultBig: chosen(ui.faultBig, v => v ? "big" : "", v => v === "big"),
		tiers: bound(ui.tiers), tierShare: bound(ui.tierShare), tierNoise: bound(ui.tierNoise), tierLabels: chosen(ui.tierLabels), tierWrong: bound(ui.tierWrong),
		tierCheap: bound(ui.tierCheap), tierDear: bound(ui.tierDear), factNoise: bound(ui.factNoise), factFamily: bound(ui.factFamily), factJumps: chosen(ui.factJumps),
		...Object.fromEntries(Object.entries(facts).map(([k, f]) => [`facts.${k}`, { get: () => f.state, set: v => { f.state = ["yes", "no"].includes(v) ? v : ""; } }])),
		...Object.fromEntries(Object.entries(shared).flatMap(([k, s]) => [[`shared.${k}`, bound(s.input)], [`shared.${k}.on`, { get: () => s.on, set: v => { s.on = !!v; } }]])) };

	function scenario() {
		return { field: clone(state.field), index: state.index, hand: [...state.hand], seed: state.seed, settings: Object.fromEntries(Object.entries(SETTINGS).map(([k, s]) => [k, s.get()])) };
	}

	function apply(v) {
		state.field = clone(v.field);
		state.hand = [...(v.hand ?? [])];
		state.seed = v.seed ?? state.seed;
		state.at = v.index ?? null;
		for (const [k, s] of Object.entries(SETTINGS)) if (v.settings?.[k] != null) s.set(v.settings[k]);
		state.sim = null;
	}

	function restore(v) { apply(v); edited(); }

	const BASE = scenario().settings;
	const savedGroup = h("optgroup", { label: "Saved" });
	ui.case.append(...[false, true].map(beyond => h("optgroup", { label: beyond ? "Beyond the training distribution" : "Inside or near the training distribution" },
		FLEXES.map((f, i) => [f, i]).filter(([f]) => !!f.beyond === beyond).map(([f, i]) => option(`f${i}`, `${i + 1}. ${t(f.name)}`)))),
		h("optgroup", { label: "Sensor placement" }, PLACEMENT_FLEXES.map((f, i) => option(`p${i}`, f.name))));

	function caseOf(id) {
		const kind = id[0], rest = id.slice(1);
		if (kind === "f" || kind === "p") {
			const f = kind === "f" ? FLEXES[+rest] : PLACEMENT_FLEXES[+rest];
			return { design: kind === "p" ? f : null, value: { ...f, hand: [], settings: { ...BASE, ...FLEX.base, ...f.settings } } };
		}
		const item = kind === "s" ? state.saved.find(s => s.name === rest) : null;
		return item ? { value: item.value } : null;
	}

	function showCase(id) {
		const c = caseOf(id);
		if (!c) return;
		ui.case.value = id;
		if (c.design) placement.reset(c.design);
		restore(c.value);
	}

	function step(d) {
		const ids = [...ui.case.options].map(o => o.value).filter(Boolean), i = ids.indexOf(ui.case.value);
		showCase(ids[i < 0 ? (d > 0 ? 0 : ids.length - 1) : (i + d + ids.length) % ids.length]);
	}

	ui.case.addEventListener("change", () => showCase(ui.case.value));

	function showSaved() {
		const keep = ui.case.value;
		savedGroup.replaceChildren(...state.saved.map(s => option(`s${s.name}`, s.name)));
		if (state.saved.length) ui.case.append(savedGroup); else savedGroup.remove();
		ui.case.value = [...ui.case.options].some(o => o.value === keep) ? keep : "";
		paint();
	}

	async function store(name, value) {
		try {
			state.saved = (await api("/api/play/saved", { method: "POST", body: { name, value } })).saved;
			showSaved();
			if (value) toast(t`Saved ${name}.`, "ok");
			return true;
		} catch (error) { toast(error.message, "error", 5000); return false; }
	}

	function openSave() {
		toggle(saveForm, "hidden", false);
		ui.saveName.value = ui.case.value.startsWith("s") ? ui.case.value.slice(1) : "";
		ui.saveName.focus();
		ui.saveName.select();
	}

	async function save() {
		const name = ui.saveName.value.trim();
		if (!name) { ui.saveName.focus(); return; }
		if (!await store(name, scenario())) return;
		toggle(saveForm, "hidden", true);
		ui.case.value = `s${name}`;
		paint();
	}

	async function drop() {
		const name = ui.case.value.slice(1);
		if (await confirm(t`Delete ${name}?`, "The saved case is removed for every browser.", { ok: "Delete", danger: true })) store(name, null);
	}

	api("/api/play/saved").then(r => { state.saved = r.saved; showSaved(); }).catch(() => {});

	function update() {
		const names = runs.list.map(r => r.name);
		if (names.join("\n") !== state.runNames) {
			state.runNames = names.join("\n");
			const keep = ui.otherRun.value;
			ui.otherRun.replaceChildren(option("", "None"), ...names.map(n => option(n, runs.title?.(n) ?? n)));
			ui.otherRun.value = names.includes(keep) ? keep : "";
		}
		if (runs.name === state.run) return;
		state.run = runs.name;
		ui.checkpoint.value = "";
		const run = state.run;
		backups(run, ui.checkpoint, () => runs.name === run);
		status("pending", "loading", state.run);
		if (state.sim) predictNow(); else solve();
	}

	const first = caseOf("f0");
	ui.case.value = "f0";
	apply(first.value);
	update();
	return { update };
}
