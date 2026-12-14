const NS = "http://www.w3.org/2000/svg";
const DOT = "fill='currentColor' stroke='none'";

export const ICONS = {
	grid: "<rect x='4' y='4' width='6.5' height='6.5' rx='1.5'/><rect x='13.5' y='4' width='6.5' height='6.5' rx='1.5'/><rect x='4' y='13.5' width='6.5' height='6.5' rx='1.5'/><rect x='13.5' y='13.5' width='6.5' height='6.5' rx='1.5'/>",
	"log-out": "<path d='M14.5 4.5H18a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2h-3.5M9.5 16.5L5 12l4.5-4.5M5 12h10.5'/>",
	"columns-2": "<rect x='3.5' y='5' width='7.5' height='14' rx='1.5'/><rect x='13' y='5' width='7.5' height='14' rx='1.5'/>",
	"columns-3": "<rect x='2.5' y='5' width='5' height='14' rx='1.25'/><rect x='9.5' y='5' width='5' height='14' rx='1.25'/><rect x='16.5' y='5' width='5' height='14' rx='1.25'/>",
	sliders: "<path d='M4 6.5h8M16 6.5h4M4 12h1.5M9.5 12H20M4 17.5h6M14 17.5h6'/><circle cx='14' cy='6.5' r='2'/><circle cx='7.5' cy='12' r='2'/><circle cx='12' cy='17.5' r='2'/>",
	terminal: "<rect x='3' y='4.5' width='18' height='15' rx='2.5'/><path d='M7 9.5l2.75 2.5L7 14.5M12.5 15H17'/>",
	archive: "<rect x='3' y='4' width='18' height='4.5' rx='1.25'/><path d='M5 8.5V18a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5M10 12.5h4'/>",
	jobs: "<path d='M4 6.75l2 2 3.5-3.75M4 12.25l2 2 3.5-3.75M12.5 7H20M12.5 12.5H20M12.5 18H20'/><circle cx='6.5' cy='18' r='1.75'/>",
	compare: "<path d='M4 4v14.5a1.5 1.5 0 0 0 1.5 1.5H20'/><path d='M7.5 11.5L11 8l3.5 2.5 5-5M7.5 16.5l3.5-3 3.5 1.5 5-4'/>",
	play: "<path d='M6.5 4.5v15L19 12z'/>",
	stop: "<rect x='5.5' y='5.5' width='13' height='13' rx='2'/>",
	pause: "<rect x='6' y='5' width='4' height='14' rx='1'/><rect x='14' y='5' width='4' height='14' rx='1'/>",
	save: "<path d='M6 4h10.5L20 7.5V18a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z'/><path d='M8.5 4v4h6V4M7.5 20v-6h9v6'/>",
	bolt: "<path d='M13.5 3L5.5 13.5h6L10.5 21l8-10.5h-6z'/>",
	plus: "<path d='M12 5v14M5 12h14'/>",
	branch: "<circle cx='7' cy='5.75' r='2'/><circle cx='7' cy='18.25' r='2'/><circle cx='17' cy='7.5' r='2'/><path d='M7 7.75v8.5M17 9.5c0 4.5-10 2.5-10 6.75'/>",
	trash: "<path d='M4 6.5h16M9.5 6.5v-2a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1v2M6 6.5l.9 12.6a1.5 1.5 0 0 0 1.5 1.4h7.2a1.5 1.5 0 0 0 1.5-1.4L18 6.5M10 10.5v6M14 10.5v6'/>",
	restore: "<path d='M4.76 14.44A7.5 7.5 0 1 0 6.7 7.2M6.7 3.7v3.5h3.5M12 9v3.5l2.5 1.5'/>",
	refresh: "<path d='M19.24 14.44A7.5 7.5 0 1 1 17.3 7.2M17.3 3.7v3.5h-3.5'/>",
	x: "<path d='M6 6l12 12M18 6L6 18'/>",
	check: "<path d='M4.5 12.5l5 5 10-10.5'/>",
	"chevron-down": "<path d='M6 9l6 6 6-6'/>",
	"chevron-right": "<path d='M9 6l6 6-6 6'/>",
	search: "<circle cx='10.5' cy='10.5' r='6.5'/><path d='M15.25 15.25L20 20'/>",
	info: `<circle cx='12' cy='12' r='9'/><path d='M12 11v5.5'/><circle cx='12' cy='7.75' r='1.1' ${DOT}/>`,
	alert: `<path d='M11.27 4.81Q12 3.5 12.73 4.81L20.27 18.19Q21 19.5 19.5 19.5H4.5Q3 19.5 3.73 18.19z'/><path d='M12 9.5V14'/><circle cx='12' cy='16.75' r='1.1' ${DOT}/>`,
	"alert-octagon": `<path d='M8.5 3.5h7l5 5v7l-5 5h-7l-5-5v-7z'/><path d='M12 7.75v5'/><circle cx='12' cy='16' r='1.1' ${DOT}/>`,
	"check-circle": "<circle cx='12' cy='12' r='9'/><path d='M8 12.25L10.75 15 16 9.5'/>",
	sun: "<circle cx='12' cy='12' r='4'/><path d='M12 3.25v2.5M12 18.25v2.5M3.25 12h2.5M18.25 12h2.5M5.81 5.81l1.77 1.77M16.42 16.42l1.77 1.77M5.81 18.19l1.77-1.77M16.42 7.58l1.77-1.77'/>",
	moon: "<path d='M20 14.5A8.5 8.5 0 1 1 9.5 4a8 8 0 0 0 10.5 10.5z'/>",
	contrast: `<circle cx='12' cy='12' r='9'/><path d='M12 6a6 6 0 0 1 0 12z' ${DOT}/>`,
	activity: "<path d='M3 12h4l2.5-6 5 12 2.5-6h4'/>",
	list: `<path d='M9 6.5h11M9 12h11M9 17.5h11'/><circle cx='5' cy='6.5' r='1.15' ${DOT}/><circle cx='5' cy='12' r='1.15' ${DOT}/><circle cx='5' cy='17.5' r='1.15' ${DOT}/>`,
	server: `<rect x='3.5' y='4' width='17' height='7' rx='2'/><rect x='3.5' y='13' width='17' height='7' rx='2'/><circle cx='7.25' cy='7.5' r='1.1' ${DOT}/><circle cx='7.25' cy='16.5' r='1.1' ${DOT}/>`,
	chat: "<path d='M5 4h14a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-8l-4.5 3.5V17H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z'/>",
	database: "<path d='M4.5 6a7.5 2.75 0 1 0 15 0a7.5 2.75 0 1 0-15 0M4.5 6v12a7.5 2.75 0 0 0 15 0V6M4.5 12a7.5 2.75 0 0 0 15 0'/>",
	trending: "<path d='M3.5 16.75l5.5-5.5 3.5 3.5 7.5-7.5M15 7.25h5v5'/>",
	trophy: "<path d='M7.5 4h9v6.25a4.5 4.5 0 0 1-9 0z'/><path d='M7.5 6H4.5v1.5a3.5 3.5 0 0 0 3.25 3.5M16.5 6h3v1.5a3.5 3.5 0 0 1-3.25 3.5M12 14.75V20M8.5 20h7'/>",
	crown: "<path d='M4 7.5l4 4.5 4-7 4 7 4-4.5-1.5 11h-13z'/>",
	cpu: "<rect x='6' y='6' width='12' height='12' rx='1.5'/><rect x='9.5' y='9.5' width='5' height='5' rx='.75'/><path d='M9.5 3v3M14.5 3v3M9.5 18v3M14.5 18v3M3 9.5h3M3 14.5h3M18 9.5h3M18 14.5h3'/>",
	gamepad: `<rect x='3' y='6.5' width='18' height='11' rx='5.5'/><path d='M8 10v4M6 12h4'/><circle cx='15.25' cy='13' r='1.1' ${DOT}/><circle cx='17.25' cy='11' r='1.1' ${DOT}/>`,
	target: `<circle cx='12' cy='12' r='9'/><circle cx='12' cy='12' r='5'/><circle cx='12' cy='12' r='1.5' ${DOT}/>`,
	replay: "<path d='M11.5 6v12L4 12zM20 6v12l-8.5-6z'/>",
	folder: "<path d='M3.5 7a2 2 0 0 1 2-2h4l2 2.5h7a2 2 0 0 1 2 2V17a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z'/>",
	bars: "<path d='M5.5 20v-7M12 20V4.5M18.5 20V9'/>",
	eye: "<path d='M3 12c2-4 5.2-6.5 9-6.5s7 2.5 9 6.5c-2 4-5.2 6.5-9 6.5S5 16 3 12z'/><circle cx='12' cy='12' r='3'/>",
	route: "<circle cx='6' cy='18' r='2'/><circle cx='18' cy='6' r='2'/><path d='M8 18h7.5a3 3 0 0 0 0-6h-7a3 3 0 0 1 0-6H16'/>",
	layers: "<path d='M12 5l8.5 4.5L12 14 3.5 9.5z'/><path d='M3.5 14.5L12 19l8.5-4.5'/>",
	document: "<path d='M14 3.5H7a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5z'/><path d='M14 3.5v5h5M8.5 12.5h7M8.5 16h7'/>",
	flask: "<path d='M9 3.5h6M10 3.5v6l-5.3 8.6a1.6 1.6 0 0 0 1.36 2.4h11.88a1.6 1.6 0 0 0 1.36-2.4L14 9.5v-6M6.9 14.5h10.2'/>",
	"pulse-square": "<rect x='3.5' y='3.5' width='17' height='17' rx='2.5'/><path d='M7 12h2.5l1.5-3.5 2 7 1.5-3.5H17'/>",
	lightbulb: "<path d='M9.5 16.5c0-1.2-.6-2.2-1.57-3.18A5.75 5.75 0 1 1 16.07 13.32c-.97.98-1.57 1.98-1.57 3.18z'/><path d='M10 19.75h4'/>",
	book: "<path d='M12 6.5c-1.8-1.3-4.5-2-8-2V18c3.5 0 6.2.7 8 2 1.8-1.3 4.5-2 8-2V4.5c-3.5 0-6.2.7-8 2zM12 6.5V20'/>",
	gauge: `<path d='M5.99 19.01A8.5 8.5 0 1 1 18.01 19.01'/><path d='M12 13l3.5-3.5'/><circle cx='12' cy='13' r='1.5' ${DOT}/>`,
	cards: "<rect x='9' y='6.5' width='10.5' height='14' rx='1.75'/><path d='M9 17.5H6.25A1.75 1.75 0 0 1 4.5 15.75V5.25A1.75 1.75 0 0 1 6.25 3.5h7A1.75 1.75 0 0 1 15 5.25V6.5'/>",
	accessibility: `<circle cx='12' cy='12' r='9'/><circle cx='12' cy='7.5' r='1.25' ${DOT}/><path d='M7.75 10h8.5M12 10v4M9.5 18l2.5-4 2.5 4'/>`,
	log: "<rect x='4.5' y='3.5' width='15' height='17' rx='2'/><path d='M8 8h8M8 12h8M8 16h4.5'/>",
	repeat: "<path d='M4.5 11.5v-2a3 3 0 0 1 3-3h12M16.5 3.5l3 3-3 3M19.5 12.5v2a3 3 0 0 1-3 3h-12M7.5 20.5l-3-3 3-3'/>",
	"zoom-reset": "<path d='M4 9V6a2 2 0 0 1 2-2h3M15 4h3a2 2 0 0 1 2 2v3M20 15v3a2 2 0 0 1-2 2h-3M9 20H6a2 2 0 0 1-2-2v-3'/><rect x='9' y='9' width='6' height='6' rx='1'/>",
	download: "<path d='M12 4v10.5M7.5 10l4.5 4.5 4.5-4.5M4.5 15.5V18a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-2.5'/>",
	upload: "<path d='M12 14.5V4M7.5 8.5L12 4l4.5 4.5M4.5 15.5V18a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-2.5'/>",
	clock: "<circle cx='12' cy='12' r='9'/><path d='M12 7v5l3.5 2'/>",
	gpu: "<path d='M3 4.5h2v15'/><rect x='7.5' y='6.5' width='13.5' height='10' rx='1.5'/><circle cx='12' cy='11.5' r='2.5'/><path d='M17.5 9.5v4M10 16.5v3h6.5v-3'/>",
	memory: "<rect x='3' y='5.5' width='18' height='9.5' rx='1.5'/><rect x='6' y='8.25' width='4.5' height='3.5' rx='.75'/><rect x='13.5' y='8.25' width='4.5' height='3.5' rx='.75'/><path d='M6 15v3.5M10 15v3.5M14 15v3.5M18 15v3.5'/>",
	pencil: "<path d='M4 20l1.2-4.7L15.4 5.1a2 2 0 0 1 2.8 0l.7.7a2 2 0 0 1 0 2.8L8.7 18.8z'/><path d='M13.5 7l3.5 3.5'/>",
	dot: `<circle cx='12' cy='12' r='4' ${DOT}/>`,
	more: `<circle cx='5.5' cy='12' r='1.5' ${DOT}/><circle cx='12' cy='12' r='1.5' ${DOT}/><circle cx='18.5' cy='12' r='1.5' ${DOT}/>`,
	external: "<path d='M18 13.5V18a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4.5M14 4h6v6M20 4l-8.5 8.5'/>",
	bell: "<path d='M6.5 15v-4.5a5.5 5.5 0 0 1 11 0V15l2 2.5h-15z'/><path d='M10 20.5h4M12 3v2'/>",
	filter: "<path d='M4 4.5h16l-6 7.5v6l-4 2v-8z'/>",
	timeline: "<path d='M3.5 19.5h17M5 4.5h6M9 9.5h8M13 14.5h6'/>",
	user: "<circle cx='12' cy='7.5' r='3.5'/><path d='M5 20a7 6 0 0 1 14 0'/>",
	users: "<circle cx='9' cy='8' r='3.25'/><path d='M3 20a6 5.5 0 0 1 12 0M14.5 4.95a3.25 3.25 0 1 1 1.6 6.25M17 14.5c2.2.6 3.75 2.8 3.75 5.5'/>",
};

const ALIAS = {
	overview: "grid", params: "sliders", parameters: "sliders", console: "terminal", backups: "archive", runs: "list", machines: "server",
	monitor: "activity", data: "database", learning: "trending", league: "trophy", bosses: "crown", workers: "cpu", games: "gamepad",
	tactics: "target", history: "restore", incidents: "alert-octagon", files: "folder", strength: "bars", watch: "eye", behavior: "route",
	stages: "layers", samples: "document", tests: "flask", faults: "pulse-square", diagnostics: "pulse-square", examples: "lightbulb",
	guide: "book", system: "gauge", board: "cards", accessible: "accessibility", selfplay: "repeat", start: "play", kill: "bolt",
	new: "plus", delete: "trash", alerts: "bell", auto: "contrast", light: "sun", dark: "moon", close: "x", warning: "alert",
	ram: "memory", settings: "sliders", playground: "pencil",
};

const ATTRS = {
	viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.75", "stroke-linecap": "round",
	"stroke-linejoin": "round", "aria-hidden": "true", class: "kit-icon", focusable: "false",
};

const cache = new Map();

export function icon(name, size = 16) {
	const key = Object.hasOwn(ALIAS, name) ? ALIAS[name] : name;
	if (!Object.hasOwn(ICONS, key)) return null;
	let proto = cache.get(key);
	if (!proto) {
		proto = document.createElementNS(NS, "svg");
		for (const [k, v] of Object.entries(ATTRS)) proto.setAttribute(k, v);
		proto.innerHTML = ICONS[key];
		cache.set(key, proto);
	}
	const el = proto.cloneNode(true);
	el.setAttribute("width", size);
	el.setAttribute("height", size);
	return el;
}
