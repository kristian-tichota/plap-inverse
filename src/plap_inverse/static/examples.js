import { ACTIVE, attr, bar, frame, h, hint, keyed, seg, shown, t, text, toggle } from "/kit/kit.js";
import { Plot, SHARED_HEAD, SHARED_KEYS, Table, doubted, field, fixed, inside, keyOf, load, noiseText, outsideTruth, rangeVerdict, sci, sensorKey, sensorMarks, share, sharedRows, solution, spread, store } from "/static/plap.js";

const KINDS = { early: "front in the left half", midway: "front far right", after: "shortly after the hit", steady: "nearly steady", any: "", porous: "porous-medium law", absorption: "absorption", boundary: "changing boundary value", violation: "invariant violation" };
export const GROUPS = { trained: "Trained", fields: "Held out: field or h", noise: "Held out: noise", layout: "Held out: layout", readings: "Held out: readings", shared: "Held out: shared errors", faults: "Held out: faults", tiers: "Held out: sensor tiers", physics: "Held out: other laws" };
export const model = { evals: [], train: null, files: {}, version: 0 };
export const tests = () => model.files["tests.json"] ?? model.files["config.json"]?.tests ?? {};
export const title = key => tests()[key]?.title ?? key;
export const groupOf = k => tests()[k]?.group ?? (tests()[k]?.split === "held out" ? "held" : "trained");
export const scroll = table => h("div", { class: "scroll" }, table.el);
const SVG = "http://www.w3.org/2000/svg";

function timeline(steps, window) {
	const svg = document.createElementNS(SVG, "svg"), first = steps[0].gap || 1, x = gap => 4 + 92 * (1 - gap / first);
	svg.setAttribute("viewBox", "0 0 100 12");
	svg.setAttribute("preserveAspectRatio", "none");
	svg.setAttribute("role", "img");
	svg.setAttribute("aria-label", shown(t`${steps.length} readings`));
	svg.style.cssText = "width:100%;height:22px;display:block";
	const axis = document.createElementNS(SVG, "line");
	for (const [k, value] of [["x1", 2], ["x2", 98], ["y1", 6], ["y2", 6]]) axis.setAttribute(k, value);
	axis.style.cssText = "stroke:var(--muted);stroke-width:0.4";
	svg.append(axis);
	for (const { gap, n } of steps) {
		const dot = document.createElementNS(SVG, "ellipse"), r = 0.8 + 2.2 * Math.sqrt(n / 32);
		for (const [k, value] of [["cx", x(gap)], ["cy", 6], ["rx", r / 2.2], ["ry", r]]) dot.setAttribute(k, value);
		dot.style.cssText = `fill:var(${gap === 0 ? "--ink" : "--s1"})`;
		const tip = document.createElementNS(SVG, "title");
		tip.textContent = shown(gap === 0 ? t`latest reading · ${n} samples` : t`${sci(window * gap / first)} t_hit before the latest · ${n} samples`);
		dot.append(tip);
		svg.append(dot);
	}
	return svg;
}
const ORDER = ["series", "standard", "shared", "latest", "mixed", "removed", "faults", "clean", "fine", "tiers", "unlabeled", "labeled",
	"mislabeled", "precise", "failing", "more", "drift", "jitter", "many", "repeated", "big_faults", "dense", "stack", "novel_mix", "cauchy",
	"interior", "wiggly", "loud", "saturated", "censored_out", "crowded", "unseen", "calibration_out", "h_out", "long", "clock_out",
	"logspaced", "brief", "span", "p_out", "laws", "bump", "reversed", "growth", "transport"];
const RANK = new Map(ORDER.map((key, i) => [key, i]));
const LEVELS = ["easy", "medium", "hard"];
const DETAILS = "plap.details", GROUP = "plap.examples";
const GROUP_NAMES = Object.entries(GROUPS).map(([g, name]) => [g, g === "trained" ? name : name.replace("Held out: ", "").replace(/^./, c => c.toUpperCase())]);

export const examplesTab = {
	id: "examples",
	label: "Examples",
	mount(panel) {
		this.version = -1;
		this.open = load(DETAILS) === true;
		this.note = h("p", { class: "note" });
		this.grid = h("div", { class: "examples" });
		this.empty = h("div", { class: "card empty" });
		this.timer = h("span", { class: "timer" });
		this.liveNote = h("p", { class: "note" });
		this.live = h("div", { class: "examples" });
		this.liveBox = h("section", { class: "live-sample hidden" }, h("div", { class: "live-head" }, h("h3", { text: "Training sample" }), this.timer), this.liveNote, this.live);
		this.expand = h("button", { class: "btn small", onclick: () => {
			this.open = !this.open;
			store(DETAILS, this.open);
			frame(() => { for (const d of panel.querySelectorAll("details.more")) d.open = this.open; this.paintExpand(); });
		} });
		this.paintExpand();
		this.group = load(GROUP) ?? "trained";
		const groups = seg([...GROUP_NAMES, ["all", "All"]], this.group, g => { this.group = g; store(GROUP, g); frame(() => this.paintGrid()); });
		for (const b of groups.children) if (GROUPS[b.dataset.value]?.startsWith("Held out")) b.title = t(GROUPS[b.dataset.value]);
		this.marks = h("input", { type: "checkbox", class: "switch", checked: sensorMarks.on, "aria-label": "Sensor marks", onchange: () => {
			sensorMarks.on = this.marks.checked;
			frame(() => { this.refill(); });
		} });
		this.legend = h("div", { class: "live-head examples-head" }, h("h3", { text: "Test sets" }), groups, this.note,
			hint(h("label", { class: "muted" }, this.marks, "Sensor marks"), "Marker shape by tier label."), this.expand);
		panel.append(this.liveBox, this.legend, this.empty, this.grid);
		setInterval(() => frame(() => this.tick()), 1000);
	},
	paintExpand() {
		text(this.expand, this.open ? "Hide all details" : "Show all details");
	},
	tick() {
		const s = model.files["sample.json"];
		if (!s) return;
		const left = s.t + s.every - Date.now() / 1000, whole = Math.ceil(Math.max(0, left));
		text(this.timer, !this.active ? "the run is not training" : left > 0 ? t`next in ${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}` : "next sample after this step");
	},
	update(panel, runs) {
		this.active = ACTIVE.has(runs?.summary?.state);
		this.tick();
		if (this.version === model.version) return;
		this.version = model.version;
		const ex = model.files["examples.json"], s = model.files["sample.json"];
		const live = !!s?.prediction?.field;
		toggle(this.liveBox, "hidden", !live);
		if (live) text(this.liveNote, `${t`step ${s.step.toLocaleString()}`} · ${s.averaged ? t("averaged weights") : t("raw weights")}`);
		const ready = !!ex?.predictions?.[0]?.field;
		toggle(this.empty, "hidden", ready);
		toggle(this.legend, "hidden", !ready);
		text(this.empty, !ex ? "Waiting for the first evaluation." : ready ? "" : "These examples come from the constant-p network and are not shown.");
		const rank = e => (e.frame.kind === "midway" ? 0 : ORDER.length + 1) + (RANK.get(e.frame.set) ?? ORDER.length);
		this.frames = ready ? ex.frames.map((f, i) => ({ frame: f, pred: ex.predictions[i] })).map((e, i) => [e, i])
			.sort(([a, i], [b, j]) => rank(a) - rank(b) || i - j).map(([e]) => e) : [];
		this.ready = ready;
		if (ready) text(this.note, t`step ${ex.step.toLocaleString()}`);
		this.names = { classes: ex?.classes ?? s?.classes ?? [], families: ex?.families ?? s?.families ?? {}, shared: ex?.shared ?? s?.shared, laws: ex?.laws ?? s?.laws };
		this.liveItems = live ? [{ frame: s.frame, pred: s.prediction }] : [];
		this.refill();
	},
	refill() {
		keyed(this.live, this.liveItems ?? [], () => "train", e => this.create(e), (node, e) => this.fill(node, e));
		this.paintGrid();
	},
	paintGrid() {
		const frames = (this.frames ?? []).filter(e => this.group === "all" || groupOf(e.frame.set) === this.group);
		if (this.ready) {
			toggle(this.empty, "hidden", frames.length > 0);
			text(this.empty, frames.length ? "" : "No examples in this group.");
		}
		keyed(this.grid, frames, e => `${e.frame.set}/${e.frame.kind}/${e.frame.index}`, e => this.create(e), (node, e) => this.fill(node, e));
	},
	create({ frame: f }) {
		const kind = LEVELS.includes(f.kind) ? `#${LEVELS.indexOf(f.kind) + 1}` : KINDS[f.kind] ?? this.names.families[f.kind] ?? f.kind;
		const node = h("div", { class: "card example" }, h("h3", { text: t(f.title ?? title(f.set)) + (kind ? ` · ${t(kind)}` : "") }));
		node.note = node.appendChild(h("p", { class: "note" }));
		node.data = new Plot(node, 110, solution);
		node.key = node.appendChild(sensorKey());
		const rows = (n = 4) => Array.from({ length: n }, () => h("div", { class: "kind-row" }, h("span", { class: "name" }), h("span", { class: "track" }), h("span", { class: "pct" })));
		node.lawVerdict = h("span");
		node.law = node.appendChild(h("div", { class: "kinds" }, h("div", { class: "kinds-head" }, hint(h("span", { text: "Law" }), "The network's probability that the data follow the p(x)-Laplacian or another law."), node.lawVerdict), ...rows(2)));
		node.field = new Plot(node, 200, field);
		node.main = new Table("kit compact estimates");
		node.mainBox = node.appendChild(scroll(node.main));
		const body = h("div", { class: "stack" });
		node.status = h("span", { class: "status" });
		node.more = h("details", { class: "more", open: this.open }, h("summary", null, h("span", { text: "Details" }), node.status), body);
		node.more.addEventListener("toggle", () => frame(() => this.paintField(node)));
		node.append(node.more);
		node.timeline = hint(h("div", { class: "timeline" }), "Readings from the earliest to the latest; dot area: samples.");
		body.append(node.timeline);
		if (f.truth.sigma) node.sigma = new Plot(body, 130, spread);
		node.rest = new Table("kit compact estimates");
		node.verdict = h("span");
		node.kinds = h("div", { class: "kinds" }, h("div", { class: "kinds-head" }, h("span", { text: "Noise type" }), node.verdict), ...rows());
		node.present = h("div", { class: "kinds" }, h("div", { class: "kinds-head" }, hint(h("span", { text: "Noise families present" }), "Probability that each noise family is present. Bold: the true ones."), h("span")), ...rows());
		node.shared = new Table("kit compact estimates");
		node.sharedBox = h("div", { class: "scroll" }, node.shared.el);
		body.append(scroll(node.rest), node.kinds, node.present, node.sharedBox);
		return node;
	},
	fill(node, { frame: f, pred }) {
		const tr = f.truth, pow = v => sci(10 ** v), dec = v => fixed(v, 3);
		const { classes, families } = this.names;
		const more = f.layers > 2 ? " " + t`and ${f.layers - 1} more families` : f.layers > 1 ? " " + t("and 1 more family") : "";
		const noise = f.family && tr.kind !== 0 ? `${t(families[f.family] ?? f.family)}${more}, ${t`${noiseText(tr.noise)} of h`}` : f.sigma > 0 ? t`noise ${sci(f.sigma)}` : t("No noise");
		const shared = f.shared?.length ? " · " + t`shared ${f.shared.map(name => t(name)).join(", ")}` : "";
		const told = f.facts?.length ? " · " + t`stated: ${f.facts.map(name => t(name)).join(", ")}` : "";
		const series = f.history?.length ? t`${f.history.length + 1} readings × ${f.x.length}` : t`${f.x.length} samples`;
		const law = tr.law > 0, other = pred.law ? 1 - pred.law[0] : null;
		text(node.note, law ? "" : `${noise} · ${series}${shared}${told}`);
		for (const el of [node.note, node.field.el, node.mainBox, node.more]) toggle(el, "hidden", law);
		toggle(node.law, "hidden", !law);
		if (law) this.fillLaw(node, other);
		const faulty = s => s != null && f.faults?.[s] > 0, slot = new Map(f.x.map((v, i) => [v, f.sensor?.[i]]));
		const mark = k => ({ label: f.labels?.[k] ?? 0, faulty: faulty(k), flagged: (pred.fault?.[k]?.[0] ?? 0) > 0.5, doubted: doubted(f.labels?.[k], pred.tier?.[k]) });
		const marks = f.sensor ? f.sensor.map(mark) : null, shapes = sensorMarks.on;
		const history = (f.history ?? []).map(r => ({ ...r, marks: r.x.map((v, i) => ({ ...mark(r.sensor?.[i] ?? slot.get(v)), flagged: false, doubted: false })) }));
		node.fieldData = { cells: f.cells, jumps: f.jumps, band: pred.field, curve: pred.curve, samples: pred.samples, jumpProb: pred.jumps, front: tr.front };
		this.paintField(node);
		node.data.set({ profile: f.profile, x: f.x, u: f.u, front: law ? null : tr.front, band: law ? null : pred.front, history, marks: law ? null : marks, shapes: shapes && !law, compact: true });
		node.key.update(law ? {} : keyOf(marks, history, {}, shapes));
		node.sigma?.set({ truth: tr.sigma, band: pred.sigma, empty: pred.sigma ? null : "This checkpoint has no σ(x) head." });
		const steps = f.history?.length ? [...f.history.map(r => ({ gap: 10 ** r.lag, n: r.x.length })), { gap: 0, n: f.x.length }] : [];
		node.timeline.replaceChildren(...(steps.length ? [timeline(steps, f.window)] : []));
		toggle(node.timeline, "hidden", !steps.length);
		const row = (name, truth, q, show, value) => { const mark = inside(q, value); return [name, truth, { text: show(q[1]), alt: `${show(q[0])} – ${show(q[2])}` }, { text: mark.slice(0, 1), cls: mark ? (mark.startsWith("✓") ? "in" : "out") : null }]; };
		const known = (v, show) => v == null ? "–" : show(v);
		const head = ["", "true", "estimate", ""];
		node.main.render(head, [row("h", known(tr.h, pow), pred.h, pow, tr.h), row("t", known(tr.t, pow), pred.t, pow, tr.t), row("front", known(tr.front, dec), pred.front, dec, tr.front)]);
		const rest = [];
		if (tr.remaining != null) rest.push(row("time to x = 1", pow(tr.remaining), pred.remaining, pow, tr.remaining));
		if (pred.noise && tr.noise != null) rest.push(row("noise / h", noiseText(tr.noise), pred.noise, noiseText, tr.noise));
		rest.push(["arrived", tr.arrived == null ? "–" : tr.arrived > 0.5 ? "yes" : "no", t`${(100 * pred.arrived).toFixed(0)} % yes`, ""]);
		node.rest.render(head, rest);
		const checks = [];
		const check = (key, label, ok) => checks.push({ key, text: `${ok ? "✓" : "✗"} ${t(label)}`, ok });
		if (other != null) check("law", law ? "another law" : "p-Laplacian", law === other > 0.5);
		const verdict = law ? null : rangeVerdict(pred.range), outside = verdict ? outsideTruth(tr.h, f.cells, tr.front, pred.range.trained) : null;
		if (outside != null) check("range", verdict.flagged ? "flagged outside the trained range" : "not flagged outside the trained range", verdict.flagged === outside);
		const typed = !!pred.kind && tr.kind != null;
		toggle(node.kinds, "hidden", !typed);
		if (typed) {
			const order = pred.kind.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).map(([, i]) => i);
			const shown = order.slice(0, 3).includes(tr.kind) ? order.slice(0, 4) : [...order.slice(0, 3), tr.kind];
			const right = order[0] === tr.kind;
			check("kind", "noise type", right);
			text(node.verdict, right ? "✓ most probable class is the true one" : "✗ most probable class is not the true one");
			attr(node.verdict, "class", right ? "in" : "out");
			const family = tr.kind > 0 && classes[tr.kind] !== families[f.family] ? ` (${t(families[f.family])})` : "";
			shown.forEach((c, i) => {
				const el = node.kinds.children[i + 1];
				toggle(el, "truth", c === tr.kind);
				text(el.children[0], t(classes[c]) + (c === tr.kind ? `${family} · ${t("true")}` : ""));
				bar(el.children[1], pred.kind[c]);
				text(el.children[2], share(pred.kind[c]));
			});
		}
		this.fillErrors(node, tr, pred, check);
		const found = marks?.filter(m => m.faulty && m.flagged).length ?? 0, bad = marks?.filter(m => m.faulty).length ?? 0, alarms = marks?.filter(m => !m.faulty && m.flagged).length ?? 0;
		if (bad || alarms) check("faults", [bad && t`${found} of ${bad} faulty sensors found`, alarms && (alarms > 1 ? t`${alarms} false alarms` : t("1 false alarm"))].filter(Boolean).join(" · "), found === bad && !alarms);
		const tiered = Array.isArray(tr.tier) && pred.tier ? tr.tier.map((k, i) => [k, i]).filter(([k]) => k >= 0) : [];
		if (tiered.length) {
			const right = tiered.filter(([k, i]) => (pred.tier[i]?.[0] > 0.5) === (k === 1)).length, doubts = marks?.filter(m => m.doubted).length ?? 0;
			check("tiers", t`${right} of ${tiered.length} tiers right` + (doubts ? " · " + (doubts > 1 ? t`${doubts} labels doubted` : t("1 label doubted")) : ""), right === tiered.length);
		}
		keyed(node.status, checks, c => c.key, () => h("span"), (el, c) => { text(el, c.text); attr(el, "class", c.ok ? "in" : "out"); });
	},
};

examplesTab.fillLaw = function (node, other) {
	text(node.lawVerdict, other == null ? "This checkpoint has no law output." : other > 0.5 ? "✓ flagged as another law" : "fits a p(x)-Laplacian");
	attr(node.lawVerdict, "class", other == null ? null : other > 0.5 ? "in" : "muted");
	[["p(x)-Laplacian", other == null ? null : 1 - other, false], ["Another law · true", other, true]].forEach(([name, v, truth], i) => {
		const el = node.law.children[i + 1];
		toggle(el, "hidden", v == null);
		toggle(el, "truth", truth);
		text(el.children[0], name);
		bar(el.children[1], v ?? 0);
		text(el.children[2], v == null ? "" : share(v));
	});
};

examplesTab.paintField = function (node) {
	const open = node.more.open;
	node.field.set({ ...node.fieldData, samples: open ? node.fieldData.samples : null, curve: open ? node.fieldData.curve : null });
};

examplesTab.fillErrors = function (node, tr, pred, check) {
	const probs = pred.present, truth = Array.isArray(tr.present) ? tr.present : null;
	toggle(node.present, "hidden", !probs);
	if (probs) {
		const order = probs.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).map(([, i]) => i);
		const shown = (truth ? [...order.filter(i => truth[i]), ...order.filter(i => !truth[i])] : order).slice(0, 4).sort((a, b) => probs[b] - probs[a]);
		const missed = truth ? order.filter(i => truth[i] && probs[i] <= 0.5).length : 0, extra = truth ? order.filter(i => !truth[i] && probs[i] > 0.5).length : 0;
		const status = node.present.firstChild.lastChild;
		text(status, !truth ? "" : missed + extra ? "✗ " + [missed && t`${missed} missed`, extra && t`${extra} falsely present`].filter(Boolean).join(" · ") : "✓ every class right");
		attr(status, "class", !truth ? null : missed + extra ? "out" : "in");
		if (truth) check("present", "noise families", !(missed + extra));
		shown.forEach((c, i) => {
			const el = node.present.children[i + 1];
			toggle(el, "truth", !!truth?.[c]);
			text(el.children[0], t(this.names.classes[c] ?? c) + (truth?.[c] ? ` · ${t("true")}` : ""));
			bar(el.children[1], probs[c]);
			text(el.children[2], share(probs[c]));
		});
	}
	toggle(node.sharedBox, "hidden", !pred.shared);
	if (!pred.shared) return;
	node.shared.render(SHARED_HEAD, sharedRows(pred.shared, Array.isArray(tr.shared) ? SHARED_KEYS.map((_, k) => ({ on: !!tr.shared[k], size: Array.isArray(tr.shared_size) ? tr.shared_size[k] : null })) : null, this.names.shared));
	if (Array.isArray(tr.shared)) check("shared", "shared errors", SHARED_KEYS.every((_, k) => (pred.shared[k]?.[0] > 0.5) === !!tr.shared[k]));
};
