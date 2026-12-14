import { h } from "./ui.js";

export class Stage {
	constructor(parent, width, height, { onResize = null, max = 3, crop = null } = {}) {
		this.crop = crop;
		this.width = width;
		this.height = height;
		this.max = max;
		this.onResize = onResize;
		this.el = parent.appendChild(h("div", { class: "kit-stage" }));
		this.canvas = this.el.appendChild(h("canvas"));
		this.ctx = this.canvas.getContext("2d");
		this.scale = 1;
		this.ratio = 1;
		this.left = 0;
		this.top = 0;
		this._ro = new ResizeObserver(([e]) => this._fit(e.contentRect));
		this._ro.observe(this.el);
	}

	_fit(rect) {
		if (!rect.width || !rect.height) return;
		const view = (this.crop && this.crop(rect.width / rect.height)) || { x: 0, y: 0, w: this.width, h: this.height };
		const scale = Math.min(rect.width / view.w, rect.height / view.h);
		const ratio = Math.min(this.max, (devicePixelRatio || 1) * scale);
		const w = Math.round(this.width * scale), hgt = Math.round(this.height * scale);
		this.scale = scale;
		this.ratio = ratio;
		this.view = view;
		this.left = Math.round((rect.width - view.w * scale) / 2 - view.x * scale);
		this.top = Math.round((rect.height - view.h * scale) / 2 - view.y * scale);
		Object.assign(this.canvas.style, { width: w + "px", height: hgt + "px", transform: `translate(${this.left}px, ${this.top}px)` });
		this.canvas.width = Math.round(this.width * ratio);
		this.canvas.height = Math.round(this.height * ratio);
		this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
		if (this.onResize) this.onResize(this);
	}

	begin() {
		this.ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
		return this.ctx;
	}

	point(event) {
		const r = this.canvas.getBoundingClientRect();
		return { x: (event.clientX - r.left) / r.width * this.width, y: (event.clientY - r.top) / r.height * this.height };
	}

	destroy() {
		this._ro.disconnect();
		this.el.remove();
	}
}
