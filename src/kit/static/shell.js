import { live } from "./live.js";
import { watch as watchSockets } from "./socket.js";
import { icon } from "./icons.js";
import { api, attr, bar, fmt, h, shown, t, tabbar, text, toggle } from "./ui.js";

const THEMES = ["auto", "light", "dark"];
const THEME_ICONS = { auto: "contrast", light: "sun", dark: "moon" };

function storedTheme() {
	try { return localStorage.getItem("kit-theme") || "auto"; } catch { return "auto"; }
}

function applyTheme(t) {
	if (t === "auto") document.documentElement.removeAttribute("data-theme");
	else document.documentElement.setAttribute("data-theme", t);
	try { localStorage.setItem("kit-theme", t); } catch {}
}

applyTheme(storedTheme());

function storedCharts() {
	try { return localStorage.getItem("kit-charts") === "3" ? "3" : "2"; } catch { return "2"; }
}

function applyCharts(n) {
	document.documentElement.setAttribute("data-charts", n);
	try { localStorage.setItem("kit-charts", n); } catch {}
}

applyCharts(storedCharts());

export function shell({ title, tabs = [], tab = null, onTab = null, full = false, system = true, tools = [] } = {}) {
	const nav = tabbar(tabs, tab, id => select(id));
	const gpu = h("span", { class: "kit-meter", title: "GPU busy and VRAM" }, h("span", { text: "GPU" }), h("span", { class: "track" }), h("span", { class: "num", text: "–" }));
	const cpu = h("span", { class: "kit-meter", title: "CPU and memory" }, h("span", { text: "CPU" }), h("span", { class: "track" }), h("span", { class: "num short", text: "–" }));
	const conn = h("span", { class: "kit-conn", title: "Live connection" });
	const theme = h("button", { class: "btn quiet small icon" });
	const showTheme = mode => { theme.replaceChildren(icon(THEME_ICONS[mode], 15)); theme.title = shown(t`Theme: ${mode}`); };
	showTheme(storedTheme());
	theme.addEventListener("click", () => {
		const next = THEMES[(THEMES.indexOf(storedTheme()) + 1) % THEMES.length];
		applyTheme(next);
		showTheme(next);
	});
	const layout = h("button", { class: "btn quiet small icon" });
	const showCharts = n => { applyCharts(n); layout.replaceChildren(icon("columns-" + n, 15)); layout.title = shown(t`Charts per row: ${n}`); };
	showCharts(storedCharts());
	layout.addEventListener("click", () => {
		const next = storedCharts() === "3" ? "2" : "3";
		showCharts(next);
	});
	if (!system) { gpu.remove(); cpu.remove(); }
	const brand = h("span", { class: "kit-brand" }, h("span", { class: "kit-mark" }, icon("grid", 15)), h("span", { text: title }));
	const bar_ = h("header", { class: "kit-bar" }, brand, nav,
		h("span", { class: "kit-status" }, ...tools, ...(system ? [gpu, cpu] : []), conn, layout, theme));
	const main = h("main", { class: "kit-main" + (full ? " full" : "") });
	if (full) document.documentElement.classList.add("kit-full");
	document.body.prepend(bar_, main);
	document.title = shown(title);
	const panels = new Map();
	let current = null;
	function select(id, silent = false) {
		current = id;
		nav.set(id);
		for (const [k, el] of panels) toggle(el, "hidden", k !== id);
		if (!silent && onTab) onTab(id);
	}
	const L = live();
	watchSockets(st => {
		attr(conn, "data-on", st.open ? 1 : 0);
		conn.title = shown(st.sockets.map(s => `${st.sockets.length > 1 ? s.name + ": " : ""}${t(s.open ? "connected" : "reconnecting")}${s.rtt == null ? "" : `, ${s.rtt.toFixed(1)} ms`}`).join("\n"));
	});
	if (system) L.sub({ sub: "system" }, ({ value: s }) => {
		const g = (s.gpus || []).reduce((a, b) => (!a || b.total > a.total ? b : a), null);
		if (g) {
			bar(gpu.children[1], g.used / g.total);
			text(gpu.children[2], `${g.busy ?? "–"}% · ${fmt.bytes(g.used).replace(" GiB", "G")}`);
		} else toggle(gpu, "hidden", true);
		if (s.memory) bar(cpu.children[1], s.memory.used / s.memory.total);
		text(cpu.children[2], s.cpu == null ? "–" : `${Math.round(s.cpu)}%`);
	});
	return {
		main, select, get tab() { return current; },
		panel(id) {
			const el = h("section", { class: "stack" });
			panels.set(id, el);
			main.append(el);
			if (id === (tab ?? panels.keys().next().value)) select(id, true);
			else toggle(el, "hidden", current !== id);
			return el;
		},
	};
}

export { api };
