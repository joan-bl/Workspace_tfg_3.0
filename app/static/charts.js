/* Gráficos SVG mínimos siguiendo la guía de visualización:
   barras ≤24 px con extremo redondeado de 4 px y base recta, separación de 2 px,
   rejilla tenue, etiquetas selectivas y tooltip en cada marca. */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const tipEl = () => document.getElementById("tooltip");

  function showTip(evt, html) {
    const t = tipEl();
    t.innerHTML = html;
    t.hidden = false;
    const pad = 14;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    const r = t.getBoundingClientRect();
    if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
    t.style.left = x + "px";
    t.style.top = y + "px";
  }
  function hideTip() { tipEl().hidden = true; }

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  const fmt = (v, d = 1) => (v == null || !isFinite(v)) ? "–" :
    v.toLocaleString("es-ES", { minimumFractionDigits: d, maximumFractionDigits: d });

  // Barra vertical con extremo superior redondeado y base recta
  function barPath(x, y0, w, y1) {
    const h = y0 - y1;
    if (h <= 0) return "";
    const r = Math.min(4, h, w / 2);
    return `M${x},${y0}L${x},${y1 + r}Q${x},${y1} ${x + r},${y1}L${x + w - r},${y1}Q${x + w},${y1} ${x + w},${y1 + r}L${x + w},${y0}Z`;
  }

  function axisY(svg, m, W, H, max, ticks, unitFmt) {
    for (let i = 0; i <= ticks; i++) {
      const v = max * i / ticks, y = m.t + (H - m.t - m.b) * (1 - i / ticks);
      el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, class: i === 0 ? "axis" : "grid" }, svg);
      const t = el("text", { x: m.l - 6, y: y + 3.5, "text-anchor": "end" }, svg);
      t.textContent = unitFmt(v);
    }
  }

  /* Columnas: items [{label, value, color, tip, highlight}] */
  function columns(container, items, opt = {}) {
    container.innerHTML = "";
    const W = container.clientWidth || 400, H = opt.height || 170;
    const m = { t: 14, r: 8, b: 26, l: 40 };
    const svg = el("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opt.title || "" }, container);
    const max = opt.max || niceMax(Math.max(...items.map(d => d.value || 0)) * 1.08);
    axisY(svg, m, W, H, max, 4, v => fmt(v, opt.tickDigits ?? (max < 5 ? 1 : 0)));
    const band = (W - m.l - m.r) / items.length;
    const bw = Math.min(24, band * 0.6);
    const y0 = H - m.b;
    items.forEach((d, i) => {
      const cx = m.l + band * (i + .5);
      const y1 = m.t + (H - m.t - m.b) * (1 - Math.min(d.value || 0, max) / max);
      el("path", { d: barPath(cx - bw / 2, y0, bw, y1), fill: d.color || "var(--series-1)", opacity: d.dim ? .35 : 1 }, svg);
      const lab = el("text", { x: cx, y: H - 8, "text-anchor": "middle" }, svg);
      lab.textContent = d.label;
      if (d.highlight || opt.labelAll) {
        const v = el("text", { x: cx, y: y1 - 5, "text-anchor": "middle", class: "val" }, svg);
        v.textContent = fmt(d.value, opt.digits ?? 1);
      }
      const hit = el("rect", { x: m.l + band * i, y: m.t, width: band, height: H - m.t - m.b, class: "hit" }, svg);
      hit.addEventListener("mousemove", e => showTip(e, d.tip || `<b>${d.label}</b>: ${fmt(d.value, opt.digits ?? 1)} ${opt.unit || ""}`));
      hit.addEventListener("mouseleave", hideTip);
      if (d.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", d.onClick); }
    });
    return svg;
  }

  /* Histograma de valores numéricos */
  function histogram(container, values, opt = {}) {
    container.innerHTML = "";
    const W = container.clientWidth || 400, H = opt.height || 170;
    const m = { t: 12, r: 8, b: 30, l: 40 };
    const lo = opt.min ?? 0, hi = opt.max ?? Math.max(...values);
    const n = opt.bins || 30, step = (hi - lo) / n;
    const counts = new Array(n).fill(0);
    for (const v of values) { const k = Math.floor((v - lo) / step); if (k >= 0 && k < n) counts[k]++; else if (v >= hi) counts[n - 1]++; }
    const svg = el("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opt.title || "" }, container);
    const ymax = niceMax(Math.max(...counts) * 1.08);
    axisY(svg, m, W, H, ymax, 3, v => fmt(v, 0));
    const bw = (W - m.l - m.r) / n, y0 = H - m.b;
    counts.forEach((c, i) => {
      const x = m.l + bw * i, y1 = m.t + (H - m.t - m.b) * (1 - c / ymax);
      el("path", { d: barPath(x + 1, y0, Math.max(bw - 2, 1), y1), fill: opt.color || "var(--series-1)" }, svg);
      const hit = el("rect", { x, y: m.t, width: bw, height: H - m.t - m.b, class: "hit" }, svg);
      const range = i === n - 1 ? `≥ ${fmt(lo + step * i, 0)}` : `${fmt(lo + step * i, 0)}–${fmt(lo + step * (i + 1), 0)}`;
      hit.addEventListener("mousemove", e => showTip(e, `${range} ${opt.unit || ""}<br><b>${c}</b> ${opt.countLabel || "canales"}`));
      hit.addEventListener("mouseleave", hideTip);
    });
    for (let i = 0; i <= 4; i++) {
      const v = lo + (hi - lo) * i / 4, x = m.l + (W - m.l - m.r) * i / 4;
      const t = el("text", { x, y: H - 14, "text-anchor": i === 0 ? "start" : i === 4 ? "end" : "middle" }, svg);
      t.textContent = fmt(v, 0) + (i === 4 ? "+" : "");
    }
    if (opt.xlabel) { const t = el("text", { x: (W + m.l) / 2, y: H - 1, "text-anchor": "middle" }, svg); t.textContent = opt.xlabel; }
    (opt.markers || []).forEach(mk => {
      const x = m.l + (W - m.l - m.r) * (mk.value - lo) / (hi - lo);
      el("line", { x1: x, x2: x, y1: m.t, y2: y0, stroke: "var(--text-primary)", "stroke-width": 1 }, svg);
      const t = el("text", { x: x + 4, y: m.t + 8, class: "val" }, svg); t.textContent = mk.label;
    });
    return svg;
  }

  /* Rosa de sectores: sectors [{from, to, value, tip}] en grados (0 = derecha, antihorario) */
  function rose(container, sectors, opt = {}) {
    container.innerHTML = "";
    const S = Math.min(container.clientWidth || 300, opt.size || 260);
    const svg = el("svg", { class: "chart", viewBox: `0 0 ${S} ${S}`, height: S, role: "img", "aria-label": opt.title || "" }, container);
    const c = S / 2, R = S / 2 - 22;
    const max = opt.max || niceMax(Math.max(...sectors.map(s => s.value || 0)));
    [0.25, 0.5, 0.75, 1].forEach(f => el("circle", { cx: c, cy: c, r: R * f, fill: "none", class: "grid" }, svg));
    const lab = el("text", { x: c + 3, y: c - R - 4 }, svg); lab.textContent = `${fmt(max, opt.digits ?? 0)} ${opt.unit || ""}`;
    const pt = (a, r) => [c + r * Math.cos(-a * Math.PI / 180), c + r * Math.sin(-a * Math.PI / 180)];
    sectors.forEach(s => {
      const r = R * Math.min(s.value || 0, max) / max, gap = 1.5;
      const a0 = s.from + gap, a1 = s.to - gap;
      const [x0, y0] = pt(a0, r), [x1, y1] = pt(a1, r);
      const [ix0, iy0] = pt(a0, 6), [ix1, iy1] = pt(a1, 6);
      const d = `M${ix0},${iy0}L${x0},${y0}A${r},${r} 0 0 0 ${x1},${y1}L${ix1},${iy1}A6,6 0 0 1 ${ix0},${iy0}Z`;
      const p = el("path", { d, fill: opt.color || "var(--series-1)" }, svg);
      const [hx0, hy0] = pt(a0, R), [hx1, hy1] = pt(a1, R);
      const hit = el("path", { d: `M${c},${c}L${hx0},${hy0}A${R},${R} 0 0 0 ${hx1},${hy1}Z`, class: "hit" }, svg);
      hit.addEventListener("mousemove", e => { p.setAttribute("opacity", .8); showTip(e, s.tip); });
      hit.addEventListener("mouseleave", () => { p.removeAttribute("opacity"); hideTip(); });
      if (s.onHover) { hit.addEventListener("mouseenter", () => s.onHover(true)); hit.addEventListener("mouseleave", () => s.onHover(false)); }
    });
    return svg;
  }

  /* Dispersión de una sola serie con etiqueta por punto (pocas muestras) */
  function scatter(container, pts, opt = {}) {
    container.innerHTML = "";
    const W = container.clientWidth || 400, H = opt.height || 220;
    const m = { t: 14, r: 14, b: 34, l: 44 };
    const svg = el("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": opt.title || "" }, container);
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    const xmax = niceMax(Math.max(...xs) * 1.1), ymax = niceMax(Math.max(...ys) * 1.1);
    axisY(svg, m, W, H, ymax, 4, v => fmt(v, ymax < 5 ? 1 : 0));
    const X = v => m.l + (W - m.l - m.r) * v / xmax, Y = v => m.t + (H - m.t - m.b) * (1 - v / ymax);
    for (let i = 0; i <= 4; i++) { const t = el("text", { x: X(xmax * i / 4), y: H - 18, "text-anchor": "middle" }, svg); t.textContent = fmt(xmax * i / 4, xmax < 5 ? 1 : 0); }
    if (opt.xlabel) { const t = el("text", { x: (W + m.l) / 2, y: H - 2, "text-anchor": "middle" }, svg); t.textContent = opt.xlabel; }
    if (opt.ylabel) { const t = el("text", { x: m.l, y: 8 }, svg); t.textContent = opt.ylabel; }
    const placed = []; // cajas de etiquetas ya colocadas, para evitar solapes
    const fits = b => !placed.some(o => b.x < o.x + o.w && b.x + b.w > o.x && b.y < o.y + o.h && b.y + b.h > o.y);
    pts.forEach(p => {
      const cx = X(p.x), cy = Y(p.y);
      el("circle", { cx, cy, r: 6, fill: p.color || "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2, opacity: p.dim ? .4 : 1 }, svg);
      const lw = 7 * p.label.length + 4, lh = 13;
      const opts = [[cx + 9, cy + 4, "start"], [cx - 9, cy + 4, "end"], [cx, cy - 10, "middle"], [cx, cy + 18, "middle"]];
      let pick = opts[0];
      for (const o of opts) {
        const bx = o[2] === "start" ? o[0] : o[2] === "end" ? o[0] - lw : o[0] - lw / 2;
        const box = { x: bx, y: o[1] - 10, w: lw, h: lh };
        if (fits(box)) { pick = o; placed.push(box); break; }
      }
      const t = el("text", { x: pick[0], y: pick[1], "text-anchor": pick[2], class: p.highlight ? "val" : "" }, svg); t.textContent = p.label;
      const hit = el("circle", { cx, cy, r: 14, class: "hit" }, svg);
      hit.addEventListener("mousemove", e => showTip(e, p.tip));
      hit.addEventListener("mouseleave", hideTip);
      if (p.onClick) { hit.style.cursor = "pointer"; hit.addEventListener("click", p.onClick); }
    });
    return svg;
  }

  window.Charts = { columns, histogram, rose, scatter, showTip, hideTip, fmt, niceMax };
})();
