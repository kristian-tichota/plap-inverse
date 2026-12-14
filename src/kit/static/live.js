import { Socket } from "./socket.js";

export class Live {
	constructor(path = "/api/live") {
		this.subs = new Map();
		this.count = 0;
		this.watchers = new Set();
		this.socket = new Socket(path, {
			name: "live",
			ping: true,
			onOpen: s => {
				for (const [id, sub] of this.subs) s.send({ ...sub.spec, id, offset: sub.offset });
				s.send({ ping: performance.now() });
				this.emit();
			},
			onMessage: msg => {
				const sub = this.subs.get(msg.topic);
				if (!sub) return;
				if (msg.kind === "rows") sub.offset = msg.offset;
				sub.fn(msg);
			},
		});
	}

	get open() { return this.socket.open; }
	get rtt() { return this.socket.rtt; }

	send(obj) {
		return this.socket.send(obj);
	}

	sub(spec, fn) {
		const id = "t" + (++this.count);
		const sub = { spec, fn, offset: spec.offset || 0 };
		this.subs.set(id, sub);
		this.send({ ...spec, id, offset: sub.offset });
		return { close: () => { if (this.subs.delete(id)) this.send({ id, unsub: 1 }); } };
	}

	watch(fn) {
		this.watchers.add(fn);
		fn(this);
		return () => this.watchers.delete(fn);
	}

	emit() {
		for (const fn of this.watchers) fn(this);
	}
}

let shared;

export function live() {
	return shared ||= new Live();
}
