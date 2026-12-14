import { Chart, setSpan } from "./chart.js";
import { live } from "./live.js";
import { icon } from "./icons.js";
import { api, attr, bar, card, coalesce, confirm, fmt, frame, h, hashState, hint, hold, info, keyed, plain, seg, setHash, tabbar, text, toast, toggle } from "./ui.js";

export const ACTIVE = new Set(["starting", "running", "stopping"]);
export const SPANS = [["1", "All"], ["0.5", "50%"], ["0.25", "25%"], ["0.1", "10%"], ["change", "Since change"]];

const capital = s => s.charAt(0).toUpperCase() + s.slice(1);

export function paramsForm(schema, values, { running = false, onChange = null } = {}) {
	const form = h("div", { class: "form" });
	const fields = new Map();
	const groups = new Map();
	for (const spec of schema) {
		let target = form;
		if (spec.group) {
			if (!groups.has(spec.group)) groups.set(spec.group, form.appendChild(h("fieldset", null, h("legend", { text: spec.group }))));
			target = groups.get(spec.group);
		}
		const base = values[spec.name] ?? spec.default;
		let input;
		if (spec.kind === "bool") input = h("input", { type: "checkbox", checked: !!base });
		else if (spec.choices) input = h("select", null, spec.choices.map(c => h("option", { value: String(c), text: String(c), selected: String(c) === String(base) })));
		else {
			const numeric = spec.kind === "int" || spec.kind === "float";
			input = h("input", { type: numeric ? "number" : "text", value: base == null ? "" : Array.isArray(base) ? base.join(", ") : String(base), step: spec.step ?? (spec.kind === "int" ? 1 : "any"), min: spec.min, max: spec.max, spellcheck: false });
		}
		const locked = running && !spec.live;
		input.disabled = locked;
		const note = h("small");
		const name = hint(h("span", { text: capital(spec.label || spec.name.split(".").pop().replaceAll("_", " ")) }), spec.help);
		const label = h("span", null, name, spec.live ? h("span", { class: "tag", title: "Editable while running", text: "live" }) : null);
		const field = h("label", { class: "field" + (locked ? " locked" : "") + (spec.advanced ? " advanced" : ""), title: locked ? "Stop the run to change this parameter" : null }, label, input, note);
		const read = () => spec.kind === "bool" ? input.checked : input.value === "" && spec.nullable ? null : input.value;
		const initial = String(read());
		fields.set(spec.name, { spec, input, field, note, read, initial });
		input.addEventListener("input", () => { toggle(field, "changed", String(read()) !== initial); toggle(field, "invalid", false); text(note, ""); onChange && onChange(); });
		target.append(field);
	}
	if (schema.some(spec => spec.advanced)) {
		const toggleBox = h("input", { type: "checkbox", class: "switch" });
		toggleBox.addEventListener("change", () => toggle(form, "show-advanced", toggleBox.checked));
		form.prepend(h("div", { class: "bar" }, h("label", { class: "muted" }, toggleBox, "Advanced")));
	}
	return {
		el: form,
		changes() {
			const out = {};
			for (const [name, f] of fields) if (String(f.read()) !== f.initial) out[name] = f.read();
			return out;
		},
		all() {
			const out = {};
			for (const [name, f] of fields) out[name] = f.read();
			return out;
		},
		errors(map) {
			for (const [name, msg] of Object.entries(map || {})) {
				const f = fields.get(name);
				if (f) { toggle(f.field, "invalid", true); text(f.note, msg); }
			}
		},
	};
}

export function mark(row, x) {
	const at = +(row[x] ?? row.update ?? row.step);
	if (!Number.isFinite(at)) return null;
	if (row.phase === "restored") return { x: at, color: "warn", text: `restored ${row.backup} (previous state: backups/${row.before})` };
	return typeof row.mark === "string" ? { x: at, color: row.color || "ink-2", text: row.mark } : null;
}

const JOB_SILENCE = 45;

export class Runs {
	constructor(parent, { meta, charts = [], tiles = [], tabs = [], log = "log.jsonl", drop = [], smoothing = 0.6, keep = 5000, x = "step",
		subscribe = null, item = null, start = null, estimate = null, onRows = null, onSelect = null, console = null,
		form = null, startNow = true, toolbar = [], render = null, status = null, recentDays = 3, compare = [], compareX = [], alerts = [], marks = mark, pad = null } = {}) {
		this.meta = meta;
		this.spec = { charts, tiles, tabs, log, drop, keep, x, subscribe, item, start, estimate, onRows, onSelect, console, form, startNow, toolbar, render, status, recentDays, compare, compareX, alerts, marks, pad };
		this.live = live();
		this.list = [];
		this.name = null;
		this.summary = null;
		this.status = {};
		this.rows = [];
		this.last = null;
		this.subs = [];
		this.pending = null;
		this.rate = null;
		this._prev = null;
		this.smoothing = smoothing;
		const state = hashState();
		this.tab = state.tab || "overview";
		this.wanted = state.run || null;
		this.span = state.span === "change" ? "change" : +state.span || 1;
		this._span();
		this._paint = coalesce(() => this._render());
		this._build(parent);
		this.live.sub({ sub: "runs" }, ({ value }) => {
			this.list = value || [];
			if (!this.name && this.list.length) this.select(this.wanted && this.list.some(r => r.name === this.wanted) ? this.wanted : this.list[0].name);
			this.summary = this.list.find(r => r.name === this.name) || this.summary;
			this._paint();
		});
		setInterval(() => this._paint(), 1000);
	}

	_build(parent) {
		const newBtn = h("button", { class: "btn small", title: "New run", onclick: () => { this._menu(false); this.create(); } }, icon("plus", 14), "New run");
		this.firstRun = h("button", { class: "btn primary small", text: "New run", onclick: () => this.create() });
		this.titleEl = h("h2", { class: "ellipsis" });
		this.pickBtn = h("button", { class: "kit-picker", "aria-haspopup": "listbox", title: "Switch run" }, this.titleEl, icon("chevron-down", 16));
		this.filter = h("input", { type: "search", placeholder: "Filter", spellcheck: false });
		this.lists = { active: h("div", { class: "list" }), recent: h("div", { class: "list" }), history: h("div", { class: "list" }) };
		this.groups = { active: h("div", { class: "group", text: "Active" }), recent: h("div", { class: "group", text: "Recent" }) };
		this.historyBtn = h("button", { class: "btn quiet small", style: { width: "100%" } });
		this.showHistory = false;
		this.historyBtn.addEventListener("click", e => { e.stopPropagation(); this.showHistory = !this.showHistory; this._renderMenu(); });
		this.filter.addEventListener("input", () => this._renderMenu());
		this.menuEl = h("div", { class: "kit-menu kit-runs-menu", role: "listbox" },
			h("div", { class: "row", style: { padding: "4px 4px 8px", flexWrap: "nowrap" } }, this.filter, newBtn),
			this.groups.active, this.lists.active, this.groups.recent, this.lists.recent, this.historyBtn, this.lists.history,
			h("div", { class: "empty hidden", text: "No runs yet." }));
		this.menuOpen = false;
		this.pickBtn.addEventListener("click", e => { e.stopPropagation(); this._menu(!this.menuOpen); });
		document.addEventListener("click", e => { if (this.menuOpen && !this.menuEl.contains(e.target)) this._menu(false); });
		document.addEventListener("keydown", e => { if (e.key === "Escape" && this.menuOpen) this._menu(false); });
		const picker = h("div", { class: "kit-switch", style: { flex: "none", maxWidth: "70%" } }, this.pickBtn, this.menuEl);
		this.pill = h("span", { class: "pill" });
		this.btn = {
			start: h("button", { class: "btn primary", title: "Start the run", onclick: () => this.act("start") }, icon("play", 15), "Start"),
			save: h("button", { class: "btn icon", title: "Save now: write a checkpoint at the next step", "aria-label": "Save now", onclick: () => this.act("save") }, icon("save", 16)),
			stop: h("button", { class: "btn", title: "Save and stop after the current step", onclick: () => this.act("stop") }, icon("stop", 15), "Stop"),
			kill: h("button", { class: "btn danger icon", title: "Force stop: hold to kill the trainer without saving", "aria-label": "Force stop" }, icon("bolt", 16)),
		};
		hold(this.btn.kill, 700, () => this.act("kill"));
		this.dog = h("input", { type: "checkbox", class: "switch" });
		this.dog.addEventListener("change", async () => {
			try { await api(`/api/runs/${encodeURIComponent(this.name)}/watchdog`, { method: "POST", body: { on: this.dog.checked } }); }
			catch (e) { toast(e.message, "error"); }
		});
		this.dogEl = this.meta.watchdog ? h("label", { class: "muted", title: "Restart the run after a crash or hang" }, this.dog, "Auto-restart") : null;
		this.track = h("div", { class: "track" });
		this.progress = h("div", { class: "progress num ellipsis" });
		this.beat = h("span", { class: "num" });
		this.saved = h("span", { class: "num" });
		this.host = h("span", { class: "ellipsis" });
		this.facts = h("div", { class: "meta" },
			h("span", { title: "Last heartbeat" }, icon("activity", 13), this.beat), h("span", { title: "Last checkpoint" }, icon("save", 13), this.saved),
			h("span", { class: "host" }, icon("server", 13), this.host));
		this.statusEl = this.spec.status ? h("div", { class: "stack tight" }, ...[].concat(this.spec.status)) : null;
		this.alertsEl = this.spec.alerts.length ? h("div", { class: "alerts" }) : null;
		const head = h("div", { class: "card kit-head" },
			h("div", { class: "row between" }, h("div", { class: "row nowrap", style: { minWidth: 0, flex: "1 1 auto" } }, picker, this.pill, this.firstRun),
				h("div", { class: "btns" }, this.dogEl, this.btn.start, this.btn.stop, this.btn.save, this.btn.kill)),
			this.track, h("div", { class: "row nowrap", style: { gap: "16px" } }, this.progress, this.facts), this.alertsEl, this.statusEl);
		const tabList = [{ id: "overview", label: "Overview" }, ...this.spec.tabs.map(t => ({ id: t.id, label: t.label, icon: t.icon, short: t.short })),
			...(this.spec.compare.length ? [{ id: "compare", label: "Compare" }] : []), { id: "params", label: "Parameters", sep: true }, { id: "console", label: "Console" },
			...(this.meta.jobs?.length ? [{ id: "jobs", label: "Jobs" }] : []), ...(this.meta.backups ? [{ id: "backups", label: "Backups" }] : [])];
		this.tabs = tabbar(tabList, this.tab, id => this.show(id));
		this.smooth = h("input", { type: "range", min: 0, max: 0.99, step: 0.01, value: this.smoothing, "aria-label": "Smoothing", style: { width: "110px" } });
		const resmooth = coalesce(() => { for (const c of this.charts) if (c.smoothable) c.setSmooth(this.smoothing); });
		this.smooth.addEventListener("input", () => { this.smoothing = +this.smooth.value; resmooth(); });
		this.panels = {};
		this.tilesEl = h("div", { class: "tiles" });
		this.hint = null;
		this.tileEls = this.spec.tiles.map(t => {
			const value = h("div", { class: "value", text: "–" }), line = h("div", { class: "line" + (t.lines > 1 ? " two" : "") });
			const el = this.tilesEl.appendChild(h("div", { class: "tile" + (t.lines > 1 ? " tall" : "") }, hint(h("div", { class: "label", text: t.label }), t.hint), value, line));
			return { t, el, value, line };
		});
		const grid = h("div", { class: "grid" }), more = h("div", { class: "grid" });
		this.charts = [];
		for (const c of this.spec.charts) this._chart(c.fold ? more : grid, c);
		const folded = this.spec.charts.some(c => c.fold) ? h("details", { class: "fold" }, h("summary", { text: "More charts" }), more) : null;
		const span = seg(SPANS, String(this.span), v => {
			this.span = v === "change" ? v : +v;
			setHash({ span: this.span === 1 ? null : v });
			this._span();
		});
		span.title = "Shown range: the last part of the run, or everything since the last change that restarted the training warnings";
		this.hint = h("div", { class: "kit-chartbar" }, h("div", { class: "row" }, span, info("Drag across a chart to zoom; double-click or the reset button restores it. Click a legend entry to hide its series.")),
			h("label", null, "Smoothing", this.smooth));
		this.panels.overview = h("div", { class: "stack" }, this.tilesEl, this.spec.charts.length ? this.hint : null, grid, folded);
		this.paramsEl = h("div", { class: "stack" });
		this.panels.params = h("div", { class: "card stack" }, this.paramsEl);
		this.consoleEl = h("pre", { class: "console" });
		this.panels.console = h("div", { class: "card" }, this.consoleEl);
		if (this.meta.backups) {
			this.backupsEl = h("div", { class: "stack" });
			this.panels.backups = h("div", { class: "card stack" }, this.backupsEl);
		}
		if (this.meta.jobs?.length) this._buildJobs();
		if (this.spec.compare.length) this._buildCompare();
		for (const t of this.spec.tabs) {
			this.panels[t.id] = h("div", { class: "stack" });
			if (t.charts) {
				const tabGrid = this.panels[t.id].appendChild(h("div", { class: "grid" }));
				for (const c of t.charts) this._chart(tabGrid, c);
			}
			t.mount && t.mount(this.panels[t.id], this);
		}
		const content = h("div", { class: "stack" }, head, h("div", { class: "kit-viewbar" }, this.tabs, this.spec.toolbar.length ? h("div", { class: "tools" }, ...this.spec.toolbar) : null), ...Object.values(this.panels));
		parent.append(content);
		this.show(this.tab);
	}

	_chart(grid, c) {
		const box = card(c.title, c.note);
		hint(box.querySelector("h3"), c.hint);
		if (c.wide) box.classList.add("wide");
		grid.append(box);
		if (c.mount) { c.mount(box, this); return null; }
		const chart = new Chart(box, { x: c.x || this.spec.x, series: c.series, log: c.log, height: c.height || 260, smooth: c.smooth === false ? 0 : this.smoothing, yMin: c.yMin, yMax: c.yMax, yFormat: c.format, robust: c.robust, filter: c.filter, legend: c.legend !== false, refs: c.refs });
		chart.smoothable = c.smooth !== false;
		chart.card = box;
		this.charts.push(chart);
		return chart;
	}

	paint() {
		this._paint();
	}

	redraw() {
		for (const c of this.charts) c.dirty();
		this._paint();
	}

	show(id) {
		if (!this.panels[id]) id = "overview";
		this.tab = id;
		this.tabs.set(id);
		for (const [k, el] of Object.entries(this.panels)) toggle(el, "hidden", k !== id);
		setHash({ tab: id === "overview" ? null : id });
		if (id === "console") this._console();
		if (id === "params") this._params();
		if (id === "backups") this._backups();
		if (id === "jobs") this._jobConsoles();
		if (id === "compare") this._compareRuns();
		for (const c of this.charts) c.dirty();
		this._paint();
	}

	select(name) {
		if (name === this.name) return;
		for (const s of this.subs) s.close();
		this.subs = [];
		this.consoleSub = null;
		this.jobSubs = null;
		this.name = name;
		this.summary = this.list.find(r => r.name === name) || null;
		this.status = {};
		this.rows = [];
		this.last = null;
		this.rate = null;
		this._prev = null;
		this.pending = null;
		this.consoleEl.textContent = "";
		for (const c of this.charts) c.clear();
		setHash({ run: name });
		const log = typeof this.spec.log === "function" ? this.spec.log(name, this) : this.spec.log;
		if (log) this.setLog(log);
		this.subs.push(this.live.sub({ sub: "json", run: name, file: "live.json" }, msg => {
			const st = msg.value || {};
			if (st.done != null && st.updated) {
				if (this._prev && (st.unit !== this._prev.unit || st.done < this._prev.done)) this.rate = null;
				else if (this._prev && st.updated > this._prev.t) {
					const r = (st.done - this._prev.done) / (st.updated - this._prev.t);
					this.rate = this.rate == null ? r : 0.8 * this.rate + 0.2 * r;
				}
				this._prev = { t: st.updated, done: st.done, unit: st.unit };
			}
			this.status = st;
			this._paint();
		}));
		if (this.spec.subscribe) for (const sub of this.spec.subscribe(name, this) || []) this.subs.push(sub);
		if (this.spec.onSelect) this.spec.onSelect(name, this);
		if (this.summary?.live?.inference_only && this.tab === "overview") this.show("playground");
		if (this.tab === "console") this._console();
		if (this.tab === "params") this._params();
		if (this.tab === "backups") this._backups();
		if (this.tab === "jobs") this._jobConsoles();
		this._paint();
	}

	_buildJobs() {
		this.jobEls = this.meta.jobs.map(job => {
			const pill = h("span", { class: "pill" }), info = h("span", { class: "muted num ellipsis" });
			const out = h("pre", { class: "console", style: { height: "180px" } });
			const label = h("span", { text: "Start" }), track = h("div", { class: "track" }), progress = h("div", { class: "muted num ellipsis" });
			const start = h("button", { class: "btn primary small", onclick: () => this._job(job.name, "start") }, icon("play", 13), label);
			const stop = h("button", { class: "btn small", title: `Ask the job to stop; kill it after ${job.grace ?? 10} seconds`, onclick: () => this._job(job.name, "stop") }, icon("stop", 13), "Stop");
			const parts = h("div", { class: "job-parts" });
			const meter = h("div", { class: "stack tight hidden" }, track, progress, parts);
			const el = h("div", { class: "card stack tight" }, h("div", { class: "row between" }, h("div", { class: "row", style: { minWidth: 0 } }, hint(h("h3", { text: job.label }), job.help), pill, info), h("div", { class: "btns" }, start, stop)), meter, out);
			return { job, pill, info, out, start, stop, el, label, track, progress, meter, parts };
		});
		this.panels.jobs = h("div", { class: "stack" }, ...this.jobEls.map(j => j.el));
	}

	_jobConsoles() {
		if (!this.name || !this.jobEls || this.jobSubs === this.name) return;
		this.jobSubs = this.name;
		for (const j of this.jobEls) {
			j.out.textContent = "";
			let pending = "", reset = false;
			const flush = coalesce(() => {
				const stick = j.out.scrollHeight - j.out.scrollTop - j.out.clientHeight < 24;
				if (reset) j.out.textContent = pending; else j.out.append(pending);
				pending = ""; reset = false;
				if (stick) j.out.scrollTop = j.out.scrollHeight;
			});
			this.subs.push(this.live.sub({ sub: "text", run: this.name, file: `jobs/${j.job.name}.txt`, tail: 100000 }, msg => {
				if (msg.kind !== "text") return;
				const chunk = plain(msg.text);
				if (msg.reset) { pending = chunk; reset = true; } else pending += chunk;
				flush();
			}));
		}
	}

	async _job(key, verb) {
		if (!this.name) return;
		try {
			const info = await api(`/api/runs/${encodeURIComponent(this.name)}/jobs/${encodeURIComponent(key)}/${verb}`, { method: "POST" });
			this.summary = { ...this.summary, ...info };
		} catch (e) { toast(e.message, "error", 5000); }
		this._paint();
	}

	_renderJobs() {
		const states = this.summary?.jobs || {};
		for (const j of this.jobEls) {
			const st = states[j.job.name] || { state: "idle" };
			attr(j.pill, "data-state", st.state);
			text(j.pill, st.state);
			const parts = [];
			if (st.started) parts.push(`started ${fmt.ago(st.started)}`);
			if (st.ended) parts.push(`ended ${fmt.ago(st.ended)}`);
			if (st.code != null) parts.push(`exit ${st.code}`);
			text(j.info, parts.join(" · "));
			j.start.disabled = st.state === "running";
			j.stop.disabled = st.state !== "running";
			const p = st.progress, running = st.state === "running";
			toggle(j.meter, "hidden", !p);
			const partial = !!p && p.done > 0 && p.total != null && p.done < p.total;
			text(j.label, !running && partial ? "Continue" : "Start");
			if (!p) continue;
			bar(j.track, p.total ? (p.done ?? 0) / p.total : 0);
			const silent = running && p.beat != null ? Date.now() / 1000 - p.beat : 0;
			const line = [p.total != null ? `${(p.done ?? 0).toLocaleString()} of ${p.total.toLocaleString()} ${p.unit ?? ""}`.trim() : null,
				running && p.eta != null ? `about ${fmt.dur(p.eta)} left` : null, p.note,
				silent > JOB_SILENCE ? `no heartbeat for ${fmt.dur(silent)}: the job may hang` : running ? `alive ${fmt.ago(p.beat)}` : partial ? "Continue resumes from the saved progress" : null];
			text(j.progress, line.filter(Boolean).join(" · "));
			attr(j.progress, "data-state", silent > JOB_SILENCE ? "warn" : null);
			j.parts.replaceChildren(...(p.parts ?? []).map(q => {
				const state = q.done >= q.total ? "done" : q.current && running ? "running" : q.done > 0 ? "partial" : "waiting";
				const mark = { done: "✓", running: "▶", partial: "◐", waiting: "·" }[state];
				return h("div", { class: "job-part", "data-state": state, title: q.sets || null },
					h("span", { text: mark }), h("span", { text: q.name }), h("span", { class: "num", text: `${q.done.toLocaleString()} / ${q.total.toLocaleString()}` }),
					h("span", { class: "num", text: state === "done" ? "done" : q.eta != null ? `≈ ${fmt.dur(q.eta)}` : "" }), h("span", { class: "muted ellipsis", text: q.detail ?? "" }));
			}));
		}
	}

	_buildCompare() {
		const metrics = this.spec.compare;
		const xs = [{ key: "step", label: "step", get: r => r.step }, { key: "hours", label: "hours", get: (r, first) => (r.t - first.t) / 3600 }, ...this.spec.compareX];
		let chosen = new Set();
		try { chosen = new Set(JSON.parse(localStorage.getItem(`kit-compare-${this.meta.project}`) || "[]")); } catch { /* storage unavailable */ }
		this.cmp = { metric: metrics[0], x: xs[0], xs, chosen, data: new Map() };
		const pickMetric = seg(metrics.map(m => [m.key, m.label]), metrics[0].key, k => { this.cmp.metric = metrics.find(m => m.key === k); this._compareChart(); });
		const pickX = seg(xs.map(x => [x.key, x.label]), xs[0].key, k => { this.cmp.x = xs.find(x => x.key === k); this._compareChart(); });
		this.cmp.list = h("div", { class: "kit-chips" });
		const box = card(metrics[0].label);
		box.classList.add("wide");
		this.cmp.box = box;
		this.cmp.title = box.querySelector("h3");
		pickX.title = "x axis";
		this.panels.compare = h("div", { class: "stack" }, h("div", { class: "kit-chartbar" }, h("div", { class: "row" }, pickMetric, info("Click runs to add or remove them; each line is one run.")), pickX), this.cmp.list, h("div", { class: "grid" }, box));
		this._compareChart();
	}

	_compareRuns() {
		const c = this.cmp;
		if (!c) return;
		if (!c.chosen.size && this.name) c.chosen.add(this.name);
		const names = this.list.map(r => r.name);
		keyed(c.list, names, n => n, n => {
			const b = h("button", { class: "kit-chip", "data-id": n }, h("i"), n);
			b.addEventListener("click", () => {
				if (c.chosen.has(n)) c.chosen.delete(n); else c.chosen.add(n);
				try { localStorage.setItem(`kit-compare-${this.meta.project}`, JSON.stringify([...c.chosen])); } catch { /* storage unavailable */ }
				this._compareRuns();
			});
			return b;
		}, () => {});
		for (const [n, d] of c.data) if (!c.chosen.has(n) || !names.includes(n)) { d.sub.close(); c.data.delete(n); }
		for (const n of c.chosen) if (names.includes(n) && !c.data.has(n)) this._compareLoad(n);
		const order = [...c.data.keys()];
		for (const b of c.list.children) {
			const i = order.indexOf(b.dataset.id);
			toggle(b, "off", i < 0);
			b.style.setProperty("--c", i < 0 ? "" : `var(--s${(i % 8) + 1})`);
		}
		this._compareChart();
	}

	async _compareLoad(name) {
		const c = this.cmp, keys = this.spec.compare;
		const d = { rows: [], first: null, cfg: {}, sub: null };
		c.data.set(name, d);
		const redraw = coalesce(() => this._compareChart());
		d.sub = this.live.sub({ sub: "log", run: name, file: typeof this.spec.log === "string" ? this.spec.log : "log.jsonl", drop: this.spec.drop }, msg => {
			if (msg.kind === "error" || !msg.rows) return;
			if (msg.reset) d.rows = [];
			for (const r of msg.rows) {
				if (d.first == null && r.t != null) d.first = r;
				const values = {};
				let any = false;
				for (const m of keys) {
					const v = m.get ? m.get(r) : r[m.key];
					if (v != null && Number.isFinite(+v)) { values[m.key] = +v; any = true; }
				}
				if (any) d.rows.push({ step: r.step, t: r.t, values });
			}
			redraw();
		});
		const info = await api(`/api/runs/${encodeURIComponent(name)}`).catch(() => null);
		d.cfg = flatten(info?.config || {});
		redraw();
	}

	_compareChart() {
		const c = this.cmp;
		if (!c) return;
		const names = [...c.data.keys()];
		const key = names.join("|") + "/" + c.metric.key;
		if (!c.chart || c.key !== key) {
			if (c.chart) c.chart.destroy();
			c.key = key;
			c.chart = new Chart(c.box, { x: "x", xName: c.x.label, series: names.map((n, i) => ({ key: n, label: n, color: `s${(i % 8) + 1}`, smooth: false, dots: true })),
				log: c.metric.log, yFormat: c.metric.format, height: 360 });
		}
		c.chart.xName = c.x.label;
		text(c.title, c.metric.label);
		const rows = [];
		for (const [n, d] of c.data) for (const r of d.rows) {
			const v = r.values[c.metric.key], x = c.x.get({ step: r.step, t: r.t }, d.first || r, d.cfg);
			if (v != null && Number.isFinite(x)) rows.push({ x, [n]: v });
		}
		rows.sort((a, b) => a.x - b.x);
		c.chart.clear();
		c.chart.push(rows);
	}

	async _backups() {
		if (!this.name || !this.backupsEl) return;
		const name = this.name;
		const list = await api(`/api/runs/${encodeURIComponent(name)}/backups`).catch(e => ({ error: e.message }));
		if (name !== this.name) return;
		const active = ACTIVE.has(this.summary?.state);
		const now = h("button", { class: "btn", onclick: async () => {
			try { const r = await api(`/api/runs/${encodeURIComponent(name)}/backup`, { method: "POST" }); toast(r.requested ? "Checkpoint requested." : `Backup ${r.name} written.`, "ok"); this._backups(); }
			catch (e) { toast(e.message, "error"); }
		} }, icon(active ? "save" : "archive", 15), active ? "Save now" : "Back up now");
		const rows = Array.isArray(list) ? list.map(b => h("tr", null,
			h("td", { class: "mono", text: b.name }), h("td", { text: b.update == null ? "–" : fmt.num(b.update) }), h("td", { text: fmt.ago(b.time) }),
			h("td", { text: fmt.bytes(b.bytes) }),
			h("td", null, h("button", { class: "btn small", disabled: active, title: active ? "Stop the run first" : "Replace the checkpoint with this backup", onclick: async () => {
				if (!await confirm(`Restore ${b.name}?`, "The current checkpoint is backed up first, then replaced by this backup.", { ok: "Restore", danger: true })) return;
				try { await api(`/api/runs/${encodeURIComponent(name)}/restore`, { method: "POST", body: { backup: b.name } }); toast(`Restored ${b.name}.`, "ok"); this._backups(); }
				catch (e) { toast(e.message, "error", 5000); }
			} }, icon("restore", 13), "Restore")))) : [];
		this.backupsEl.replaceChildren(
			h("div", { class: "row between" }, h("div", { class: "row" }, h("h3", { text: list.error || `${rows.length} ${rows.length === 1 ? "backup" : "backups"}` }),
				info(`${this.meta.backup_every ? `Numbered backups every ${fmt.num(this.meta.backup_every)} steps, thinned to all of the last five, every fifth of the last fifty and every 25th.` : "Numbered backups are pruned by tiers."} Named backups are kept.`)), now),
			h("div", { class: "scroll" }, h("table", { class: "kit" }, h("thead", null, h("tr", null, ...["Backup", "Update", "Written", "Size", ""].map(t => h("th", { text: t })))), h("tbody", null, rows))));
	}

	_span() {
		const x = this.spec.x, at = r => +(r[x] ?? r.update ?? r.step);
		if (this.span !== "change") return setSpan(this.span, x);
		const change = this.rows.findLast(r => r.reset && Number.isFinite(at(r)));
		const last = this.rows.length ? at(this.rows[this.rows.length - 1]) : NaN;
		if (!change || !Number.isFinite(last)) {
			this.spanFrom = null;
			return setSpan(1, x);
		}
		const from = at(change), pad = this.spec.pad ? this.spec.pad(this.rows, from) : 0.05 * (last - from);
		if (from - pad !== this.spanFrom) setSpan({ from: from - pad }, x);
		this.spanFrom = from - pad;
	}

	_alerts() {
		const key = `${this.name}:${this.rows.length}:${this.last?.t ?? ""}`;
		if (!this.alertsEl || key === this.alertKey) return;
		this.alertKey = key;
		const rows = this.rows.slice(this.rows.findLastIndex(r => r.reset) + 1);
		const found = this.spec.alerts.map(a => a.check(rows, this)).filter(Boolean).sort((a, b) => (b.state === "bad") - (a.state === "bad"));
		this.alertsEl.replaceChildren(...(found.length ? found.map(f => h("span", { class: "pill", "data-state": f.state, title: f.text, text: f.text }))
			: this.rows.length ? [h("span", { class: "quiet", title: "Training warnings" }, icon("check-circle", 14), "No warnings")] : []));
	}

	setLog(file) {
		if (this.logSub) { this.logSub.close(); this.subs = this.subs.filter(s => s !== this.logSub); }
		this.logFile = file;
		this.rows = [];
		this.last = null;
		this.marks = [];
		for (const c of this.charts) { c.clear(); c.setMarks(this.marks); }
		this.logSub = this.live.sub({ sub: "log", run: this.name, file, drop: this.spec.drop }, msg => {
			if (msg.kind === "error") return;
			if (msg.reset) { this.rows = []; this.marks = []; for (const c of this.charts) { c.clear(); c.setMarks(this.marks); } }
			if (!msg.rows.length) return;
			const found = msg.rows.map(row => this.spec.marks?.(row, this.spec.x)).filter(Boolean)
				.map(m => ({ ...m, text: `${this.spec.x} ${fmt.num(m.x)}: ${m.text}` }));
			if (found.length) { this.marks = [...this.marks, ...found]; for (const c of this.charts) c.setMarks(this.marks); }
			for (const c of this.charts) c.push(msg.rows);
			for (const row of msg.rows) this.rows.push(row);
			if (this.rows.length > this.spec.keep * 1.2) this.rows.splice(0, this.rows.length - this.spec.keep);
			this.last = this.rows[this.rows.length - 1];
			if (this.span === "change") this._span();
			if (this.spec.onRows) this.spec.onRows(msg.rows, this, !!msg.reset);
			this._paint();
		});
		this.subs.push(this.logSub);
		this._paint();
	}

	_console() {
		if (!this.name || this.consoleSub) return;
		const el = this.consoleEl;
		let pending = "", reset = false;
		const flush = coalesce(() => {
			const stick = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
			if (reset) el.textContent = pending; else el.append(pending);
			pending = ""; reset = false;
			if (el.childNodes.length > 400) el.textContent = el.textContent.slice(-300000);
			if (stick) el.scrollTop = el.scrollHeight;
		});
		const file = typeof this.spec.console === "function" ? this.spec.console(this.name, this) : this.spec.console;
		this.consoleSub = this.live.sub({ sub: "text", run: this.name, file: file || "console.txt", tail: 200000 }, msg => {
			if (msg.kind !== "text") return;
			const chunk = plain(msg.text);
			if (msg.reset) { pending = chunk; reset = true; } else pending += chunk;
			flush();
		});
		this.subs.push(this.consoleSub);
	}

	async _params() {
		if (!this.name) return;
		const name = this.name;
		const info = await api(`/api/runs/${encodeURIComponent(name)}`).catch(e => ({ error: e.message }));
		if (name !== this.name) return;
		const schema = this.meta.schema || [];
		if (!schema.length) { this.paramsEl.replaceChildren(h("div", { class: "empty", text: "No editable parameters." })); return; }
		const active = ACTIVE.has(info.state);
		const restart = active && !!this._restartEdit;
		const running = active && !restart;
		const flat = flatten(info.config || {});
		const apply = h("button", { class: "btn primary", disabled: true }, icon(restart ? "refresh" : "check", 15), restart ? "Restart with changes" : running ? "Apply live" : "Save");
		const form = paramsForm(schema, flat, { running, onChange: () => { apply.disabled = !Object.keys(form.changes()).length; } });
		apply.addEventListener("click", async () => {
			if (restart && !await confirm(`Restart ${name}?`, "The run saves and stops, takes the new parameters and starts again.", { ok: "Restart" })) return;
			try {
				const res = await api(`/api/runs/${encodeURIComponent(name)}/params${restart ? "?restart=1" : ""}`, { method: "POST", body: form.changes() });
				toast(restart ? "Stopping; the run restarts with the new parameters." : res.pending ? "Sent; the trainer applies it at its next step." : "Parameters saved.", "ok");
				this._restartEdit = false;
				this._params();
			} catch (e) { form.errors(e.errors); toast(e.message, "error", 5000); }
		});
		const editAll = h("input", { type: "checkbox", class: "switch", checked: restart });
		editAll.addEventListener("change", () => { this._restartEdit = editAll.checked; this._params(); });
		const del = h("button", { class: "btn danger", disabled: running, onclick: async () => {
			if (!await confirm(`Delete ${name}?`, "The run directory moves to the trash folder of the runs directory.", { ok: "Delete", danger: true })) return;
			try { await api(`/api/runs/${encodeURIComponent(name)}`, { method: "DELETE" }); toast(`${name} moved to the trash.`, "ok"); this.name = null; }
			catch (e) { toast(e.message, "error"); }
		} }, icon("trash", 15), "Delete");
		const pending = this.summary?.pending ? h("div", { class: "pill", "data-state": "pending", text: "restart pending: " + Object.entries(this.summary.pending).map(([k, v]) => `${k}=${v}`).join(", ") }) : null;
		this.paramsEl.replaceChildren(
			h("div", { class: "row between" }, h("span", { class: "muted", text: restart ? "Applying restarts the run." : running ? "Live fields apply now." : "Changes apply at the next start." }),
				h("div", { class: "btns" }, active ? h("label", { class: "muted", title: "Edit every field; applying saves, stops and restarts the run" }, editAll, "Restart to apply") : null,
					h("button", { class: "btn quiet", onclick: () => this._params() }, icon("restore", 15), "Reset"), apply)),
			...(pending ? [pending] : []), form.el, h("div", { class: "btns", style: { justifyContent: "flex-end" } },
				h("button", { class: "btn", title: "New run from this run's checkpoint, log and parameters", onclick: () => this.create(name, info.config) }, icon("branch", 15), "Branch"), del));
	}

	async act(action) {
		if (!this.name) return;
		const name = this.name;
		const b = this.btn[action];
		let body;
		if (action === "start" && this.spec.start) {
			body = await this.spec.start(this);
			if (body === null) return;
		}
		this.pending = { action, t: performance.now(), state: this.summary?.state };
		attr(b, "data-busy", 1);
		this._paint();
		try {
			const info = await api(`/api/runs/${encodeURIComponent(name)}/${action}`, { method: "POST", body });
			if (name === this.name) { this.summary = { ...this.summary, ...info }; }
			if (action === "save") toast("Checkpoint requested.", "ok");
		} catch (e) {
			toast(e.message, "error", 5000);
			this.pending = null;
		} finally {
			attr(b, "data-busy", null);
			this._paint();
		}
	}

	async create(source = null, config = null) {
		const schema = (this.meta.schema || []).filter(spec => spec.name !== "preset" && (!this.spec.form || this.spec.form(spec)));
		const presets = source ? [] : this.meta.presets || [];
		const stamp = new Date().toISOString().slice(5, 16).replace(/[-T:]/g, "");
		const name = h("input", { type: "text", placeholder: "Name", value: source ? `${source}-${stamp}` : stamp, spellcheck: false });
		const preset = presets.length ? h("select", null, presets.map(p => h("option", { value: p, text: p, selected: p === "smoke" }))) : null;
		const start = h("input", { type: "checkbox", class: "switch", checked: this.spec.startNow });
		const restart = source ? h("input", { type: "checkbox", class: "switch" }) : null;
		const values = this.meta.preset_values || {};
		const holder = h("div", { style: { maxHeight: "55vh", overflow: "auto" } });
		const note = h("div", { class: "muted num", style: { minHeight: "1.45em" } });
		const estimate = () => { if (this.spec.estimate) text(note, this.spec.estimate(form.all(), this) || ""); };
		let form;
		const build = () => {
			form = paramsForm(schema, flatten(source ? config || {} : preset ? values[preset.value] || {} : {}), { onChange: estimate });
			holder.replaceChildren(form.el);
			estimate();
		};
		build();
		preset?.addEventListener("change", build);
		const dlg = h("dialog", { class: "kit", style: { maxWidth: "min(880px, calc(100vw - 32px))", width: "100%" } },
			h("div", { class: "stack" }, h("h3", { text: source ? `Branch ${source}` : "New run" }),
				h("div", { class: "row", style: { alignItems: "flex-end" } }, h("label", { class: "field", style: { flex: "1" } }, h("span", { text: "Name" }), name),
					preset ? h("label", { class: "field" }, h("span", { text: "Preset" }), preset) : null,
					restart ? hint(h("label", { class: "muted", style: { height: "30px" } }, restart, "Count from step 0"), "The new run starts its step count, log and charts at 0 from the source's weights, without the source's history.") : null,
					h("label", { class: "muted", style: { height: "30px" } }, start, "Start now")),
				holder, note,
				h("div", { class: "row", style: { justifyContent: "flex-end" } },
					h("button", { class: "btn", text: "Cancel", onclick: () => dlg.close() }),
					h("button", { class: "btn primary", text: source ? "Branch" : "Create", onclick: async () => {
						try {
							const body = { name: name.value.trim(), preset: preset?.value, values: form.all(), start: start.checked, restart: !!restart?.checked };
							const res = source ? await api(`/api/runs/${encodeURIComponent(source)}/branch`, { method: "POST", body }) : await api("/api/runs", { method: "POST", body });
							if (source && start.checked) await api(`/api/runs/${encodeURIComponent(res.name)}/start`, { method: "POST" });
							dlg.close();
							this.wanted = res.name;
							this.select(res.name);
							toast(`Created ${res.name}.`, "ok");
						} catch (e) { form.errors(e.errors); toast(e.message, "error", 5000); }
					} }))));
		dlg.addEventListener("close", () => dlg.remove());
		document.body.append(dlg);
		dlg.showModal();
	}

	_menu(open) {
		this.menuOpen = open;
		toggle(this.menuEl, "open", open);
		if (open) { this._renderMenu(); if (this.list.length > 8) frame(() => this.filter.focus()); }
	}

	_renderMenu() {
		if (!this.menuOpen) return;
		const q = this.filter.value.trim().toLowerCase();
		toggle(this.filter, "hidden", this.list.length <= 8);
		const recentCutoff = Date.now() / 1000 - (this.spec.recentDays ?? 3) * 86400;
		const when = r => r.log_updated || r.started || 0;
		const groups = { active: [], recent: [], history: [] };
		for (const r of this.list) {
			if (q && !r.name.toLowerCase().includes(q)) continue;
			if (ACTIVE.has(r.state)) groups.active.push(r);
			else if (r.name === this.name || when(r) >= recentCutoff) groups.recent.push(r);
			else groups.history.push(r);
		}
		if (!groups.active.length && !groups.recent.length && groups.history.length) groups.recent.push(groups.history.shift());
		const open = this.showHistory || !!q;
		for (const k of ["active", "recent", "history"]) {
			const items = k === "history" && !open ? [] : groups[k];
			keyed(this.lists[k], items, r => r.name, r => {
				const node = h("div", { class: "item", tabindex: 0, role: "option" }, h("span", { class: "name ellipsis" }), h("span", { class: "pill" }), h("span", { class: "meta ellipsis num" }), h("div", { class: "track" }));
				node.addEventListener("click", e => { e.stopPropagation(); this.select(node._name); this._menu(false); });
				node.addEventListener("keydown", e => { if (e.key === "Enter") { this.select(node._name); this._menu(false); } });
				return node;
			}, (node, r) => {
				node._name = r.name;
				const [nm, pill, meta, track] = node.children;
				toggle(node, "on", r.name === this.name);
				text(nm, r.name);
				attr(pill, "data-state", r.state);
				text(pill, r.state);
				const lv = r.live || {};
				const custom = this.spec.item ? this.spec.item(r, this) : null;
				text(meta, custom || lv.message || (lv.done != null ? `${lv.unit || "step"} ${fmt.num(lv.done)}${lv.total ? " / " + fmt.num(lv.total) : ""}` : when(r) ? "updated " + fmt.ago(when(r)) : ""));
				bar(track, lv.total ? lv.done / lv.total : 0);
			});
		}
		toggle(this.groups.active, "hidden", !groups.active.length);
		toggle(this.groups.recent, "hidden", !groups.recent.length);
		toggle(this.historyBtn, "hidden", !groups.history.length || !!q);
		text(this.historyBtn, open ? "Hide older runs" : `Show ${groups.history.length} older ${groups.history.length === 1 ? "run" : "runs"}`);
		toggle(this.menuEl.lastChild, "hidden", this.list.length > 0);
	}

	_render() {
		this._renderMenu();
		const s = this.summary;
		toggle(this.firstRun, "hidden", !!s);
		const frozen = !!s?.live?.inference_only;
		toggle(this.btn.start.parentElement, "hidden", !s || frozen);
		toggle(this.facts, "hidden", !s || frozen);
		if (!s) {
			text(this.titleEl, this.name || (this.list.length ? "Choose a run" : "No runs yet"));
			text(this.progress, "Choose New run for a small training run or install the pretrained model as described in the README.");
			return;
		}
		const stateNow = s.state;
		if (this.pending && (stateNow !== this.pending.state || performance.now() - this.pending.t > 15000)) this.pending = null;
		const shown = this.pending ? { start: "starting", stop: "stopping", kill: "stopping", save: stateNow }[this.pending.action] : stateNow;
		text(this.titleEl, s.name);
		attr(this.pill, "data-state", shown);
		text(this.pill, frozen ? "inference" : shown);
		const st = { ...(s.live || {}), ...this.status };
		const active = ACTIVE.has(stateNow);
		this.btn.start.disabled = active || !!this.pending || !!st.inference_only;
		this.btn.start.title = st.inference_only ? "Inference only. Create a new run to train." : "Start the run";
		this.btn.save.disabled = !(stateNow === "running" || stateNow === "stopping");
		this.btn.stop.disabled = !active || stateNow === "stopping" || !!this.pending;
		this.btn.kill.disabled = !active;
		text(this.host, s.host || "–");
		attr(this.host.parentNode, "title", [s.host && `Host ${s.host}`, s.pid && `pid ${s.pid}`, s.started && `started ${fmt.time(s.started)}`].filter(Boolean).join("\n"));
		text(this.beat, st.updated ? fmt.dur(Date.now() / 1000 - st.updated) : "–");
		text(this.saved, st.saved?.t ? fmt.dur(Date.now() / 1000 - st.saved.t) : "–");
		bar(this.track, st.total ? st.done / st.total : 0);
		const parts = [];
		if (s.error || st.error) parts.push(`error: ${s.error || st.error}`);
		if (st.done != null) parts.push(`${st.unit || "step"} ${fmt.num(st.done)}${st.total ? " / " + fmt.num(st.total) : ""}`);
		if (active && this.rate > 0) {
			parts.push(`${fmt.num(this.rate, 3)} ${st.unit || "step"}/s`);
			if (st.total) parts.push(`ETA ${fmt.dur((st.total - st.done) / this.rate)}`);
		}
		if (st.message) parts.push(st.message);
		if (s.pending) parts.push("restart pending");
		if (s.watchdog) {
			if (this.dog.checked !== s.watchdog.on && document.activeElement !== this.dog) this.dog.checked = s.watchdog.on;
			if (s.watchdog.note) parts.push(`watchdog: ${s.watchdog.note}`);
		}
		text(this.progress, parts.join(" · "));
		attr(this.progress, "title", parts.join("\n"));
		this._alerts();
		for (const c of this.charts) if (c.card) toggle(c.card, "hidden", this.rows.length > 0 && !c.filled);
		if (this.tab === "overview") for (const { t, el, value, line } of this.tileEls) {
			const v = t.value(this.last || {}, st, this);
			text(value, v);
			if (t.optional) toggle(el, "hidden", !!this.last && (v == null || v === "" || v === "–"));
			if (t.line) text(line, t.line(this.last || {}, st, this));
			if (t.state) attr(value, "data-state", t.state(this.last || {}, st, this));
		}
		if (this.tab === "jobs" && this.jobEls) this._renderJobs();
		if (this.tab === "compare" && this.cmp && this.cmp.names !== this.list.length) { this.cmp.names = this.list.length; this._compareRuns(); }
		for (const t of this.spec.tabs) if (t.update && this.tab === t.id) t.update(this.panels[t.id], this);
		if (this.spec.render) this.spec.render(this);
	}
}

export function flatten(obj, prefix = "", out = {}) {
	for (const [k, v] of Object.entries(obj)) {
		if (v && typeof v === "object" && !Array.isArray(v)) flatten(v, prefix + k + ".", out);
		else out[prefix + k] = v;
	}
	return out;
}
