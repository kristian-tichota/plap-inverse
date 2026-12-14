const sockets = new Set();
const watchers = new Set();

function notify() {
	for (const fn of watchers) fn(state());
}

export function state() {
	const list = [...sockets];
	return { open: list.every(s => s.open), sockets: list.map(s => ({ name: s.name, open: s.open, rtt: s.rtt })) };
}

export function watch(fn) {
	watchers.add(fn);
	fn(state());
	return () => watchers.delete(fn);
}

export class Socket {
	constructor(path, { name = path, onOpen = null, onMessage = null, onClose = null, ping = false, queue = false } = {}) {
		this.onClose = onClose;
		this.queue = queue ? [] : null;
		this.url = /^wss?:/.test(path) ? path : `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`;
		this.name = name;
		this.onOpen = onOpen;
		this.onMessage = onMessage;
		this.open = false;
		this.rtt = null;
		this.delay = 250;
		this.closed = false;
		sockets.add(this);
		this.connect();
		if (ping) this.timer = setInterval(() => this.send({ ping: performance.now() }), 5000);
	}

	connect() {
		const ws = this.ws = new WebSocket(this.url);
		ws.onopen = () => {
			this.delay = 250;
			this.open = true;
			if (this.onOpen) this.onOpen(this);
			if (this.queue) for (const data of this.queue.splice(0)) ws.send(data);
			notify();
		};
		ws.onmessage = e => {
			let msg;
			try { msg = JSON.parse(e.data); } catch { return; }
			if (msg.kind === "pong" && msg.ping != null) { this.rtt = performance.now() - msg.ping; notify(); return; }
			if (this.onMessage) this.onMessage(msg, this);
		};
		ws.onclose = event => {
			if (this.ws !== ws) return;
			const was = this.open;
			this.open = false;
			this.closeEvent = event;
			notify();
			if ((was || event.code >= 4000 || event.code === 1008) && this.onClose) this.onClose(this, event);
			if (this.closed) return;
			setTimeout(() => this.connect(), this.delay);
			this.delay = Math.min(4000, this.delay * 2);
		};
	}

	send(obj) {
		const data = typeof obj === "string" ? obj : JSON.stringify(obj);
		if (!this.ws || this.ws.readyState !== 1) {
			if (this.queue) this.queue.push(data);
			return false;
		}
		this.ws.send(data);
		return true;
	}

	close() {
		this.closed = true;
		clearInterval(this.timer);
		sockets.delete(this);
		this.ws?.close();
		notify();
	}
}
