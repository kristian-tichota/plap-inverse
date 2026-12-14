const finite = v => typeof v === "number" && Number.isFinite(v);
const getter = key => typeof key === "function" ? key : r => r[key];
const plain = v => Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3);

function values(rows, key) {
	const get = getter(key), out = [];
	for (const r of rows) { const v = get(r); if (finite(v)) out.push(v); }
	return out;
}

function median(a) {
	const s = [...a].sort((x, y) => x - y);
	return s.length ? s[s.length >> 1] : NaN;
}

function blocks(v, n, skip) {
	const out = [];
	for (let i = Math.floor(v.length * skip); i + n <= v.length - n; i += n) out.push(median(v.slice(i, i + n)));
	return out;
}

export function rise(label, key, { n = 20, skip = 0.2, warn = 3, bad = 10, format = plain } = {}) {
	return { label, check(rows) {
		const v = values(rows, key);
		if (v.length < 4 * n) return null;
		const now = median(v.slice(-n)), low = Math.min(...blocks(v, n, skip));
		const ratio = now / low;
		if (!(low > 0) || !(ratio >= warn)) return null;
		return { state: ratio >= bad ? "bad" : "warn", text: `${label} ×${ratio.toFixed(1)} its lowest level (${format(now)} against ${format(low)})` };
	} };
}

export function worse(label, key, warn, bad, { n = 1, skip = 0, format = plain } = {}) {
	return { label, check(rows) {
		const v = values(rows, key);
		if (v.length < 2 * n + 1) return null;
		const now = median(v.slice(-n)), best = Math.min(...blocks(v, n, skip));
		const gap = now - best;
		if (!(gap >= warn)) return null;
		return { state: gap >= bad ? "bad" : "warn", text: `${label} ${format(gap)} above its best (${format(now)} against ${format(best)})` };
	} };
}

export function above(label, key, warn, bad, { format = plain } = {}) {
	return { label, check(rows) {
		const v = values(rows, key);
		const now = v[v.length - 1];
		if (!(now >= warn)) return null;
		return { state: now >= bad ? "bad" : "warn", text: `${label} ${format(now)}` };
	} };
}
