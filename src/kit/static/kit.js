import { shell } from "./shell.js";
import { api, setLanguage } from "./ui.js";

export { Chart, colors, label, nice, setSpan, wilson } from "./chart.js";
export { Live, live } from "./live.js";
export { Socket, state as sockets, watch as watchSockets } from "./socket.js";
export { ACTIVE, Runs, SPANS, flatten, mark, paramsForm } from "./runs.js";
export { above, rise, worse } from "./alerts.js";
export { ICONS, icon } from "./icons.js";
export { shell } from "./shell.js";
export { Stage } from "./stage.js";
export * from "./ui.js";

export async function boot(options = {}) {
	const meta = await api("/api/meta");
	if (meta.lang) setLanguage(meta.lang, meta.strings);
	return { meta, shell: shell({ title: meta.title, system: meta.system !== false, ...options }) };
}
