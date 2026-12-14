import { icon } from "./icons.js";

const language = { code: "en", strings: new Map(), plural: null, missing: new Set(), produced: new Set() };
const SHOWN = new Set(["title", "aria-label", "placeholder", "label", "alt"]);

export function setLanguage(code, strings = {}) {
	language.code = code || "en";
	language.strings = new Map(Object.entries(strings || {}));
	language.plural = new Intl.PluralRules(language.code);
	document.documentElement.lang = language.code;
}

export const missing = () => [...language.missing].sort();

function lookup(key, values = []) {
	const entry = language.strings.get(key);
	if (entry == null) {
		if (language.code !== "en" && /[A-Za-z]{2}/.test(key) && !language.produced.has(key) && language.missing.size < 5000) language.missing.add(key);
		return null;
	}
	if (typeof entry === "string") return entry;
	const n = values.find(v => typeof v === "number" || (typeof v === "string" && /^-?\d+(\.\d+)?$/.test(v)));
	return entry[language.plural.select(n == null ? 5 : +n)] ?? entry.other;
}

export function t(text, ...values) {
	if (language.code === "en") return Array.isArray(text) && text.raw ? text.reduce((a, part, i) => a + values[i - 1] + part) : text;
	if (!(Array.isArray(text) && text.raw)) return text == null ? text : lookup(String(text)) ?? text;
	const key = text.reduce((a, part, i) => a + `{${i - 1}}` + part);
	const pattern = lookup(key, values);
	const value = v => typeof v === "string" ? lookup(v) ?? v : v;
	const out = pattern == null ? text.reduce((a, part, i) => a + value(values[i - 1]) + part) : pattern.replace(/\{(\d+)\}/g, (_, i) => value(values[+i]));
	if (language.produced.size > 5000) language.produced.clear();
	language.produced.add(out);
	return out;
}

export function shown(value) {
	if (value == null || language.code === "en") return value;
	const s = String(value), hit = /[A-Za-z]{2}/.test(s) ? lookup(s) : null;
	return (hit ?? s).replace(/(?<=\d),(?=\d{3}(?!\d))/g, "\u202f").replace(/(?<![\d.])(\d+)\.(\d+)(?![.\d])/g, "$1,$2");
}

export function h(tag, attrs, ...kids) {
	const el = document.createElement(tag);
	if (attrs) for (const [k, v] of Object.entries(attrs)) {
		if (v == null || v === false) continue;
		if (k === "class") el.className = v;
		else if (k === "text") el.textContent = shown(v);
		else if (SHOWN.has(k) && typeof v === "string") el.setAttribute(k, shown(v));
		else if (k === "style" && typeof v === "object") { for (const [sk, sv] of Object.entries(v)) if (sk.startsWith("--")) el.style.setProperty(sk, sv); else el.style[sk] = sv; }
		else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
		else if (k in el && typeof v !== "string") el[k] = v;
		else el.setAttribute(k, v === true ? "" : v);
	}
	for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(typeof kid === "object" ? kid : shown(kid));
	return el;
}

const queue = [];
let queued = false;

function flush(t) {
	queued = false;
	const jobs = queue.splice(0);
	for (const job of jobs) job(t);
}

export function card(title, note, ...kids) {
	return h("section", { class: "card" }, h("header", null, h("h3", { text: title }), h("span", { class: "sub", text: note || "" })), ...kids);
}

export function hint(el, value) {
	if (!value) return el;
	el.title = shown(value);
	el.classList.add("hint");
	return el;
}

export function info(value) {
	return value ? h("span", { class: "kit-info", title: value, tabindex: 0, "aria-label": value }, icon("info", 15)) : null;
}

export function tabbar(items, value, onChange) {
	const el = h("nav", { class: "kit-tabbar", role: "tablist" });
	const nodes = [];
	for (const t of items) {
		if (t.sep && nodes.length) el.append(h("span", { class: "sep", "aria-hidden": "true" }));
		const glyph = icon(t.icon ?? t.id);
		const words = t.short ? [h("span", { class: "long", text: t.label }), h("span", { class: "short", text: t.short })] : [t.label];
		const node = h(t.href ? "a" : "button", { href: t.href, role: "tab", class: glyph ? "iconic" : null, "aria-label": t.label,
			onclick: t.href ? null : () => { el.set(t.id); onChange?.(t.id); } }, glyph, h("span", { class: "label" }, ...words));
		node._id = t.id;
		node._label = t.label;
		nodes.push(node);
		el.append(node);
	}
	const fit = () => {
		if (!el.clientWidth) return;
		for (const node of nodes) toggle(node, "bare", false);
		for (let i = nodes.length - 1; i >= 0 && el.scrollWidth > el.clientWidth + 1; i--)
			if (nodes[i].classList.contains("iconic") && !nodes[i].classList.contains("on")) toggle(nodes[i], "bare", true);
		for (const node of nodes) attr(node, "title", node.classList.contains("bare") ? node._label : null);
	};
	el.set = id => {
		for (const node of nodes) { toggle(node, "on", node._id === id); attr(node, "aria-selected", node._id === id); }
		const active = nodes.find(node => node._id === id);
		frame(() => { fit(); if (active && el.scrollWidth > el.clientWidth) active.scrollIntoView({ block: "nearest", inline: "nearest" }); });
	};
	new ResizeObserver(() => frame(fit)).observe(el);
	el.set(value);
	return el;
}

export function frame(job) {
	queue.push(job);
	if (!queued) { queued = true; requestAnimationFrame(flush); }
}

export function loop(fn) {
	let last = null, on = true;
	const tick = t => {
		if (!on) return;
		const dt = last == null ? 0 : Math.min(0.25, (t - last) / 1000);
		last = t;
		fn(dt, t);
		frame(tick);
	};
	frame(tick);
	return () => { on = false; };
}

export function coalesce(job) {
	let pending = false;
	return () => {
		if (pending) return;
		pending = true;
		frame(t => { pending = false; job(t); });
	};
}

export function text(el, value) {
	const s = value == null ? "" : String(value);
	if (el._text !== s) { el._text = s; el.textContent = shown(s); }
}

export function attr(el, name, value) {
	const s = value == null ? null : String(value);
	if (el["_a_" + name] === s) return;
	el["_a_" + name] = s;
	if (s == null) el.removeAttribute(name); else el.setAttribute(name, SHOWN.has(name) ? shown(s) : s);
}

export function toggle(el, cls, on) {
	if (el.classList.contains(cls) !== !!on) el.classList.toggle(cls, !!on);
}

export function bar(track, fraction, vertical = false) {
	const f = Number.isFinite(fraction) ? Math.max(0, Math.min(1, fraction)) : 0;
	const fill = track.firstChild || track.appendChild(document.createElement("i"));
	if (fill._f !== f) { fill._f = f; fill.style.transform = vertical ? `scaleY(${f})` : `scaleX(${f})`; }
}

let tipEl;

export const tip = {
	show(content, x, y) {
		tipEl ||= document.body.appendChild(h("div", { class: "kit-tip", role: "tooltip" }));
		if (tipEl._c !== content) { tipEl._c = content; if (typeof content === "string") tipEl.textContent = shown(content); else tipEl.replaceChildren(content); }
		const w = tipEl.offsetWidth, hgt = tipEl.offsetHeight;
		const tx = x + 14 + w > innerWidth ? x - 14 - w : x + 14, ty = Math.min(innerHeight - hgt - 4, Math.max(4, y + 14));
		tipEl.style.transform = `translate(${Math.round(tx)}px, ${Math.round(ty)}px)`;
		tipEl.classList.add("on");
	},
	hide() { tipEl?.classList.remove("on"); },
};

export function keyed(parent, items, key, create, update) {
	const old = parent._keyed || new Map();
	const next = new Map();
	let cursor = parent.firstChild;
	for (const item of items) {
		const k = key(item);
		let node = old.get(k);
		if (!node) node = create(item);
		next.set(k, node);
		update(node, item);
		if (node !== cursor) parent.insertBefore(node, cursor);
		else cursor = cursor.nextSibling;
	}
	for (const [k, node] of old) if (!next.has(k)) node.remove();
	parent._keyed = next;
}

const SI = ["", "k", "M", "G", "T", "P"];

export const fmt = {
	num(v, digits = 3) {
		if (v == null || !Number.isFinite(+v)) return "–";
		v = +v;
		const a = Math.abs(v);
		if (a !== 0 && (a < 1e-3 || a >= 1e6)) return v.toExponential(2);
		if (Number.isInteger(v)) return v.toLocaleString("en-US");
		if (a >= 10 ** digits) return v.toFixed(0);
		return v.toPrecision(digits).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
	},
	fixed(v, d = 2) { return v == null || !Number.isFinite(+v) ? "–" : (+v).toFixed(d); },
	si(v, digits = 3) {
		if (v == null || !Number.isFinite(+v)) return "–";
		let a = Math.abs(v), i = 0;
		while (a >= 1000 && i < SI.length - 1) { a /= 1000; v /= 1000; i++; }
		return (i ? (+v).toPrecision(digits).replace(/\.0+$/, "") : fmt.num(v, digits)) + SI[i];
	},
	pct(v, d = 1) { return v == null || !Number.isFinite(+v) ? "–" : (100 * v).toFixed(d) + "%"; },
	bytes(v) {
		if (v == null || !Number.isFinite(+v)) return "–";
		const u = ["B", "KiB", "MiB", "GiB", "TiB"];
		let i = 0;
		while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
		return (i ? v.toFixed(v < 10 ? 2 : 1) : v) + " " + u[i];
	},
	dur(s) {
		if (s == null || !Number.isFinite(+s)) return "–";
		s = Math.max(0, Math.round(s));
		const d = Math.floor(s / 86400), hh = Math.floor(s % 86400 / 3600), m = Math.floor(s % 3600 / 60), ss = s % 60;
		if (d) return `${d}d ${hh}h`;
		if (hh) return `${hh}h ${String(m).padStart(2, "0")}m`;
		if (m) return `${m}m ${String(ss).padStart(2, "0")}s`;
		return `${ss}s`;
	},
	ago(t) { return t == null ? "–" : fmt.dur(Date.now() / 1000 - t) + " ago"; },
	time(t) { return t == null ? "–" : new Date(t * 1000).toLocaleString(); },
};

export async function api(path, { method = "GET", body, signal } = {}) {
	const init = { method, signal, headers: {} };
	if (body !== undefined) { init.body = JSON.stringify(body); init.headers["Content-Type"] = "application/json"; }
	const res = await fetch(path, init);
	const type = res.headers.get("content-type") || "";
	const data = type.includes("json") ? await res.json() : await res.text();
	if (!res.ok) {
		const error = new Error((data && data.error) || (typeof data === "string" && data) || res.statusText);
		error.errors = data && data.errors;
		error.status = res.status;
		throw error;
	}
	return data;
}

let toasts;

export function toast(message, kind = "info", ms = 3200) {
	toasts ||= document.body.appendChild(h("div", { class: "kit-toasts", role: "status", "aria-live": "polite" }));
	const el = toasts.appendChild(h("div", { class: "kit-toast", "data-kind": kind, text: message }));
	setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 180); }, ms);
}

export function confirm(title, message, { ok = "Confirm", danger = false } = {}) {
	return new Promise(resolve => {
		const dlg = h("dialog", { class: "kit" },
			h("h3", { text: title }), h("p", { text: message }),
			h("div", { class: "row", style: { justifyContent: "flex-end" } },
				h("button", { class: "btn", value: "", text: "Cancel", onclick: () => dlg.close("") }),
				h("button", { class: `btn ${danger ? "danger solid" : "primary"}`, text: ok, onclick: () => dlg.close("ok") })));
		dlg.addEventListener("close", () => { resolve(dlg.returnValue === "ok"); dlg.remove(); });
		document.body.append(dlg);
		dlg.showModal();
	});
}

export function hold(button, ms, action) {
	button.classList.add("hold");
	let start = 0, raf = 0;
	const reset = () => { cancelAnimationFrame(raf); start = 0; button.style.setProperty("--hold", 0); };
	const tick = now => {
		const f = Math.min(1, (now - start) / ms);
		button.style.setProperty("--hold", f);
		if (f >= 1) { reset(); action(); } else raf = requestAnimationFrame(tick);
	};
	button.addEventListener("pointerdown", e => {
		if (button.disabled || e.button !== 0) return;
		start = performance.now();
		raf = requestAnimationFrame(tick);
	});
	for (const ev of ["pointerup", "pointerleave", "pointercancel"]) button.addEventListener(ev, reset);
	button.addEventListener("keydown", e => { if (e.key === "Enter" && e.shiftKey) action(); });
}

export function seg(options, value, onChange) {
	const el = h("div", { class: "seg", role: "tablist" });
	const set = v => {
		for (const b of el.children) {
			toggle(b, "on", b.dataset.value === v);
			if (b.dataset.value === v && el.scrollWidth > el.clientWidth) frame(() => b.scrollIntoView({ block: "nearest", inline: "nearest" }));
		}
	};
	for (const [v, label] of options) el.append(h("button", { "data-value": v, role: "tab", text: label, onclick: () => { set(v); onChange(v); } }));
	set(value);
	el.set = set;
	return el;
}

const ANSI = /\x1b\[[0-9;?]*[A-Za-z]/g;

export function plain(text) {
	return text.replace(ANSI, "");
}

export function css(name) {
	return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function hashState() {
	return Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
}

export function setHash(patch) {
	const p = new URLSearchParams(location.hash.slice(1));
	for (const [k, v] of Object.entries(patch)) if (v == null || v === "") p.delete(k); else p.set(k, v);
	const next = "#" + p.toString();
	if (next !== location.hash) history.replaceState(null, "", next);
}
