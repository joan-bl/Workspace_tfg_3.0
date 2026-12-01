/* Havers Analysis 3.0 — interfaz. Funciona en dos modos:
   local  (servidor Python: analizar muestras nuevas, corregir la corteza)
   demo   (archivos estáticos: todo lo demás, incluido el generador) */
(async function () {
  const $ = s => document.querySelector(s);
  const { fmt } = Charts;
  const ZONES = ["Endóstica", "Media", "Periosteal"];
  const ZONE_COLORS = ["#338ced", "#e76624", "#00a888"];
  const RAMPS = {
    density: { stops: ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"], name: "Densidad de canales" },
    porosity: { stops: ["#4d0f2a", "#8f1d4f", "#e24d8b", "#f09cbf", "#fbe0ec"], name: "Porosidad de canales" },
    rel_modulus: { stops: ["#2a1f66", "#4a37b0", "#9887ef", "#c6bdf7", "#ece8fd"], name: "Rigidez relativa E/E0" },
    bending_strain: { stops: ["#5c1414", "#a32a2b", "#eb6263", "#f3a3a3", "#fbe0e0"], name: "Deformación por flexión (peor dirección)" },
  };

  // ---------- modo ----------
  let LOCAL = false;
  try { const r = await fetch("/api/status"); LOCAL = r.ok && (await r.json()).mode === "local"; } catch (_) { /* demo */ }
  const DATA = LOCAL ? "/data/" : "data/";
  $("#modeBadge").textContent = LOCAL ? "Local · GPU" : "Demo";
  $("#btnAnalyze").hidden = !LOCAL;
  $("#btnEdit").hidden = !LOCAL;

  const index = await (await fetch(DATA + "index.json?" + Date.now())).json();
  const compareList = () => index.compare || index.samples;
  const state = { sample: null, meta: null, summary: null, canals: null, mapLayer: "none", grids: {}, colored: {}, summaries: {}, ver: Date.now() };

  // ---------- visor ----------
  const viewer = OpenSeadragon({
    element: $("#viewer"), drawer: "canvas", prefixUrl: "", showNavigationControl: false, showNavigator: true,
    navigatorPosition: "BOTTOM_RIGHT", navigatorSizeRatio: 0.16, navigatorBackground: "#000",
    maxZoomPixelRatio: 3, animationTime: 0.5, blendTime: 0.1, crossOriginPolicy: "Anonymous",
    gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true }, visibilityRatio: 0.6,
  });
  const cv = $("#overlay"), ctx = cv.getContext("2d");

  function imgToScreen() {
    const vp = viewer.viewport;
    const o = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0));
    const p = vp.imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0));
    const DS = (state.meta && state.meta.dzi_scale) || 1; // teselas a resolución reducida en la demo
    return { ox: o.x, oy: o.y, k: (p.x - o.x) / 1000 * DS };
  }

  // ---------- carga de muestra ----------
  function loadImage(url) {
    return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url; });
  }
  async function imageData(url) {
    const im = await loadImage(url);
    const c = document.createElement("canvas"); c.width = im.width; c.height = im.height;
    const x = c.getContext("2d"); x.drawImage(im, 0, 0);
    return x.getImageData(0, 0, im.width, im.height);
  }
  function lerpColor(stops, t) {
    const f = t * (stops.length - 1), i = Math.min(Math.floor(f), stops.length - 2), u = f - i;
    const a = parseInt(stops[i].slice(1), 16), b = parseInt(stops[i + 1].slice(1), 16);
    const ch = s => Math.round(((a >> s) & 255) * (1 - u) + ((b >> s) & 255) * u);
    return [ch(16), ch(8), ch(0)];
  }
  function colorize(grid, stops) {
    const { w, h, v } = grid, c = document.createElement("canvas"); c.width = w; c.height = h;
    const x = c.getContext("2d"), id = x.createImageData(w, h);
    const lut = []; for (let q = 0; q < 256; q++) lut.push(lerpColor(stops, Math.max(0, q - 1) / 254));
    for (let i = 0; i < v.length; i++) {
      const q = v[i]; if (!q) continue;
      const [r, g, b] = lut[q], t = (q - 1) / 254;
      id.data[i * 4] = r; id.data[i * 4 + 1] = g; id.data[i * 4 + 2] = b; id.data[i * 4 + 3] = 50 + 170 * t;
    }
    x.putImageData(id, 0, 0);
    return c;
  }

  async function loadSample(name) {
    $("#loading").hidden = false;
    state.sample = name;
    const base = `${DATA}${name}/web/`, v = `?v=${state.ver}`;
    const [meta, summary, canals] = await Promise.all([
      fetch(base + "meta.json" + v).then(r => r.json()),
      fetch(base + "summary.json" + v).then(r => r.json()),
      fetch(base + "canals.json" + v).then(r => r.json()),
    ]);
    Object.assign(state, { meta, summary, canals, grids: {}, colored: {} });
    state.summaries[name] = summary;
    // máscaras
    const m = await imageData(base + "masks.png" + v);
    const n = m.width * m.height, cortex = new Uint8Array(n), pores = new Uint8Array(n);
    for (let i = 0; i < n; i++) { cortex[i] = m.data[i * 4] > 127; pores[i] = m.data[i * 4 + 2] > 127; }
    state.masks = { w: m.width, h: m.height, cortex, pores };
    state.poresCanvas = maskCanvas(state.masks, pores, [253, 224, 71], 200);
    buildCanalIndex();
    document.querySelectorAll(".sample-tab").forEach(t => t.setAttribute("aria-current", t.dataset.s === name));
    viewer.open(base + "image.dzi");
    viewer.addOnceHandler("open", () => { $("#loading").hidden = true; draw(); });
    $("#canalCard").hidden = true;
    renderAllPanels();
    if (state.mapLayer !== "none") await ensureMap(state.mapLayer);
    updateLegend();
  }

  function maskCanvas(mk, arr, rgb, alpha) {
    const c = document.createElement("canvas"); c.width = mk.w; c.height = mk.h;
    const x = c.getContext("2d"), id = x.createImageData(mk.w, mk.h);
    for (let i = 0; i < arr.length; i++) if (arr[i]) { id.data.set([rgb[0], rgb[1], rgb[2], alpha], i * 4); }
    x.putImageData(id, 0, 0); return c;
  }

  async function ensureGrid(layer) {
    if (state.grids[layer]) return state.grids[layer];
    const d = await imageData(`${DATA}${state.sample}/web/maps/${layer}.png?v=${state.ver}`);
    const v = new Uint8Array(d.width * d.height); for (let i = 0; i < v.length; i++) v[i] = d.data[i * 4];
    return (state.grids[layer] = { w: d.width, h: d.height, v });
  }
  async function ensureMap(layer) {
    if (!state.colored[layer]) state.colored[layer] = colorize(await ensureGrid(layer), RAMPS[layer].stops);
    return state.colored[layer];
  }

  // índice espacial de canales (rejilla de 400 px)
  function buildCanalIndex() {
    const c = state.canals, G = 400, grid = new Map();
    for (let i = 0; i < c.x.length; i++) {
      const k = Math.floor(c.x[i] / G) * 100000 + Math.floor(c.y[i] / G);
      (grid.get(k) || grid.set(k, []).get(k)).push(i);
    }
    state.cindex = { G, grid };
  }
  function canalsIn(x0, y0, x1, y1) {
    const { G, grid } = state.cindex, out = [];
    if (![x0, y0, x1, y1].every(Number.isFinite)) return out;
    x0 = Math.max(x0, 0); y0 = Math.max(y0, 0);
    x1 = Math.min(x1, state.meta.width); y1 = Math.min(y1, state.meta.height);
    for (let gx = Math.floor(x0 / G); gx <= Math.floor(x1 / G); gx++)
      for (let gy = Math.floor(y0 / G); gy <= Math.floor(y1 / G); gy++) { const b = grid.get(gx * 100000 + gy); if (b) out.push(...b); }
    return out;
  }

  // ---------- dibujo de capas ----------
  function canalColor(i) {
    const c = state.canals, mode = $("#canalColor").value;
    if (!c.inC[i]) return "rgba(200,200,200,.55)";
    if (mode === "zone") return ZONE_COLORS[c.zone[i]] || "#9c9c9c";
    const t = mode === "d" ? (c.d[i] - 20) / 130 : (c.conf[i] - 0.4) / 0.6;
    const [r, g, b] = lerpColor(["#1757ac", "#338ced", "#84b9f3", "#e8f2fe"], Math.max(0, Math.min(1, t)));
    return `rgb(${r},${g},${b})`;
  }

  let editing = null; // { canvas, ctx, mask, dirty }
  let hoverSector = null;

  function draw() {
    if (!state.meta || !viewer.world.getItemCount()) return;
    const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const { ox, oy, k } = imgToScreen(), M = state.meta, op = +$("#opacity").value;
    if (!(k > 0) || !Number.isFinite(k)) return; // la imagen aún no tiene tamaño en pantalla
    const fullW = M.width * k, fullH = M.height * k;
    ctx.imageSmoothingEnabled = true;

    if (state.mapLayer !== "none" && state.colored[state.mapLayer]) {
      ctx.globalAlpha = op; ctx.drawImage(state.colored[state.mapLayer], ox, oy, fullW, fullH); ctx.globalAlpha = 1;
    }
    if ($("#chkPores").checked && state.poresCanvas) {
      ctx.globalAlpha = op; ctx.imageSmoothingEnabled = false; ctx.drawImage(state.poresCanvas, ox, oy, fullW, fullH);
      ctx.imageSmoothingEnabled = true; ctx.globalAlpha = 1;
    }
    if (editing) {
      ctx.globalAlpha = 0.45; ctx.imageSmoothingEnabled = false; ctx.drawImage(editing.canvas, ox, oy, fullW, fullH);
      ctx.imageSmoothingEnabled = true; ctx.globalAlpha = 1;
    }
    if ($("#chkMasks").checked && M.outlines) {
      ctx.lineWidth = 1.5; ctx.setLineDash([]);
      [["cortex", "rgba(255,255,255,.85)"], ["marrow", "rgba(132,185,243,.9)"]].forEach(([key, col]) => {
        ctx.strokeStyle = col; ctx.beginPath();
        for (const p of M.outlines[key]) {
          for (let j = 0; j < p.length; j += 2) { const X = ox + p[j] * k, Y = oy + p[j + 1] * k; j ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
          ctx.closePath();
        }
        ctx.stroke();
      });
    }
    if (hoverSector != null) drawSector(hoverSector, ox, oy, k);
    if ($("#chkCanals").checked) drawCanals(ox, oy, k, W, H);
    if ($("#chkMech").checked) drawMech(ox, oy, k);
    if (editing && editing.cursor) {
      const { x, y } = editing.cursor, r = +$("#brushSize").value / M.um_per_px / 2 * k;
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke();
    }
    updateScalebar(k);
  }

  function drawCanals(ox, oy, k, W, H) {
    const c = state.canals;
    const x0 = -ox / k, y0 = -oy / k, x1 = (W - ox) / k, y1 = (H - oy) / k;
    const ids = canalsIn(x0 - 200, y0 - 200, x1 + 200, y1 + 200);
    const detailed = k > 0.12; // a partir de aquí se ven contornos
    ctx.lineWidth = detailed ? Math.min(2.5, Math.max(1.2, k * 2)) : 1;
    for (const i of ids) {
      const X = ox + c.x[i] * k, Y = oy + c.y[i] * k;
      if (X < -50 || Y < -50 || X > W + 50 || Y > H + 50) continue;
      const col = canalColor(i);
      if (detailed) {
        ctx.strokeStyle = col; ctx.beginPath();
        const p = c.poly[i];
        if (p) { for (let j = 0; j < p.length; j += 2) { const px = X + p[j] * k, py = Y + p[j + 1] * k; j ? ctx.lineTo(px, py) : ctx.moveTo(px, py); } ctx.closePath(); }
        else ctx.arc(X, Y, Math.max(2, c.d[i] / state.meta.um_per_px / 2 * k), 0, 7);
        if (!c.inC[i]) ctx.setLineDash([4, 3]);
        const lw = ctx.lineWidth; // halo oscuro para que el contorno se lea sobre el hueso
        ctx.strokeStyle = "rgba(0,0,0,.55)"; ctx.lineWidth = lw + 2; ctx.stroke();
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.stroke(); ctx.setLineDash([]);
        if (state.selected === i) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 3; ctx.stroke(); ctx.lineWidth = Math.min(2.5, Math.max(1.2, k * 2)); }
      } else {
        ctx.fillStyle = col; ctx.fillRect(X - 1, Y - 1, 2.2, 2.2);
      }
    }
  }

  function drawMech(ox, oy, k) {
    const mech = state.summary.mechanics; if (!mech) return;
    const um = state.meta.um_per_px;
    const cx = mech.porosity_weighted.cx_mm * 1000 / um, cy = mech.porosity_weighted.cy_mm * 1000 / um;
    const t = mech.weakest_bending_axis_deg * Math.PI / 180, L = Math.max(state.meta.width, state.meta.height);
    ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 2; ctx.setLineDash([10, 6]);
    ctx.beginPath(); ctx.moveTo(ox + (cx - Math.cos(t) * L) * k, oy + (cy - Math.sin(t) * L) * k);
    ctx.lineTo(ox + (cx + Math.cos(t) * L) * k, oy + (cy + Math.sin(t) * L) * k); ctx.stroke(); ctx.setLineDash([]);
    const [px, py] = mech.max_bending_strain_px_small.map(v => v / state.meta.mask_scale);
    star(ox + px * k, oy + py * k, 11);
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(ox + cx * k, oy + cy * k, 4, 0, 7); ctx.fill();
  }
  function star(x, y, r) {
    ctx.beginPath();
    for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * 0.45 : r; ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); }
    ctx.closePath(); ctx.fillStyle = "#fbb315"; ctx.fill(); ctx.strokeStyle = "#0b0b0b"; ctx.lineWidth = 1.5; ctx.stroke();
  }
  function drawSector(s, ox, oy, k) {
    const [cx, cy] = state.summary.center_px, R = Math.max(state.meta.width, state.meta.height);
    const a0 = -s.angle_from_deg * Math.PI / 180, a1 = -s.angle_to_deg * Math.PI / 180;
    ctx.fillStyle = "rgba(255,255,255,.10)"; ctx.strokeStyle = "rgba(255,255,255,.6)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(ox + cx * k, oy + cy * k); ctx.arc(ox + cx * k, oy + cy * k, R * k, a1, a0); ctx.closePath(); ctx.fill(); ctx.stroke();
  }

  function updateScalebar(k) {
    const umPerScreenPx = state.meta.um_per_px / k;
    const target = 140 * umPerScreenPx;
    const nice = [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000].find(v => v >= target * 0.6) || 20000;
    const px = nice / umPerScreenPx;
    $("#scalebar .bar").style.width = px + "px";
    $("#scalebar span").textContent = nice >= 1000 ? `${nice / 1000} mm` : `${nice} µm`;
  }

  ["animation", "update-viewport", "resize", "open"].forEach(e => viewer.addHandler(e, draw));
  addEventListener("resize", draw);

  // ---------- interacción en el visor ----------
  function eventToImage(evt) {
    const r = cv.getBoundingClientRect();
    const p = viewer.viewport.viewerElementToImageCoordinates(new OpenSeadragon.Point(evt.clientX - r.left, evt.clientY - r.top));
    const DS = state.meta.dzi_scale || 1;
    return { x: p.x / DS, y: p.y / DS, sx: evt.clientX - r.left, sy: evt.clientY - r.top };
  }
  function gridValue(layer, x, y) {
    const g = state.grids[layer]; if (!g) return null;
    const gx = Math.floor(x / state.meta.width * g.w), gy = Math.floor(y / state.meta.height * g.h);
    if (gx < 0 || gy < 0 || gx >= g.w || gy >= g.h) return null;
    const q = g.v[gy * g.w + gx]; if (!q) return null;
    const mm = state.meta.maps[layer]; return mm.min + (q - 1) / 254 * (mm.max - mm.min);
  }
  $("#viewer").addEventListener("mousemove", e => {
    if (!state.meta) return;
    const p = eventToImage(e), um = state.meta.um_per_px;
    if (p.x < 0 || p.y < 0 || p.x > state.meta.width || p.y > state.meta.height) { $("#readout").textContent = ""; return; }
    let txt = `x ${fmt(p.x * um / 1000, 2)} mm · y ${fmt(p.y * um / 1000, 2)} mm`;
    if (state.mapLayer !== "none") {
      const v = gridValue(state.mapLayer, p.x, p.y), mm = state.meta.maps[state.mapLayer];
      txt += ` · ${RAMPS[state.mapLayer].name}: ${v == null ? "fuera de la corteza" : fmt(v, mm.max <= 1 ? 2 : 1) + " " + mm.unit}`;
    }
    $("#readout").textContent = txt;
  });
  $("#viewer").addEventListener("mouseleave", () => { $("#readout").textContent = ""; });

  viewer.addHandler("canvas-click", e => {
    if (!e.quick || editing || !state.canals) return;
    const p0 = viewer.viewport.viewerElementToImageCoordinates(e.position), { k } = imgToScreen();
    const p = { x: p0.x / (state.meta.dzi_scale || 1), y: p0.y / (state.meta.dzi_scale || 1) };
    const rad = Math.max(10 / k, 30), c = state.canals;
    let best = -1, bd = Infinity;
    for (const i of canalsIn(p.x - rad, p.y - rad, p.x + rad, p.y + rad)) {
      const d = Math.hypot(c.x[i] - p.x, c.y[i] - p.y), lim = Math.max(rad, c.d[i] / state.meta.um_per_px);
      if (d < lim && d < bd) { bd = d; best = i; }
    }
    state.selected = best >= 0 ? best : null;
    showCanalCard(best);
    draw();
  });

  function showCanalCard(i) {
    const card = $("#canalCard");
    if (i < 0 || i == null) { card.hidden = true; return; }
    const c = state.canals, um = state.meta.um_per_px;
    card.innerHTML = `<button class="x" aria-label="Cerrar">×</button>
      <h4>Canal #${i}</h4>
      <dl>
        <dt>Diámetro equivalente</dt><dd>${fmt(c.d[i], 1)} µm</dd>
        <dt>Área</dt><dd>${fmt(c.area[i], 0)} µm²</dd>
        <dt>Ejes (mayor × menor)</dt><dd>${fmt(c.major[i], 0)} × ${fmt(c.minor[i], 0)} µm</dd>
        <dt>Circularidad</dt><dd>${fmt(c.circ[i], 2)}</dd>
        <dt>Orientación</dt><dd>${fmt(c.orient[i], 0)}°</dd>
        <dt>Zona</dt><dd>${c.inC[i] ? ZONES[c.zone[i]] : "fuera de la corteza"}</dd>
        <dt>Profundidad</dt><dd>${c.rad[i] >= 0 ? fmt(c.rad[i] * 100, 0) + " %" : "–"}</dd>
        <dt>Confianza YOLO</dt><dd>${fmt(c.conf[i] * 100, 0)} %</dd>
        <dt>Contorno</dt><dd>${c.sam[i] ? "SAM (real)" : "elipse de la caja"}</dd>
        <dt>Posición</dt><dd>${fmt(c.x[i] * um / 1000, 2)}, ${fmt(c.y[i] * um / 1000, 2)} mm</dd>
      </dl>`;
    card.hidden = false;
    card.querySelector(".x").onclick = () => { card.hidden = true; state.selected = null; draw(); };
  }

  // ---------- controles de capas ----------
  document.querySelectorAll('input[name="map"]').forEach(r => r.addEventListener("change", async () => {
    state.mapLayer = r.value;
    if (r.value !== "none") { await ensureMap(r.value); }
    updateLegend(); draw();
  }));
  ["#chkCanals", "#chkMasks", "#chkPores", "#chkMech", "#opacity"].forEach(s => $(s).addEventListener("input", () => { updateLegend(); draw(); }));
  $("#canalColor").addEventListener("change", () => { updateLegend(); draw(); });
  $("#btnHome").onclick = () => viewer.viewport.goHome();
  const setLayers = open => { $("#layersPanel").classList.toggle("collapsed", !open); $("#btnLayersToggle").textContent = open ? "Ocultar" : "Mostrar"; $("#btnLayersToggle").setAttribute("aria-expanded", open); };
  $("#btnLayersToggle").onclick = () => setLayers($("#layersPanel").classList.contains("collapsed"));
  if (matchMedia("(max-width: 760px)").matches) setLayers(false);

  function updateLegend() {
    const L = $("#legend"); let html = "";
    if (state.mapLayer !== "none" && state.meta) {
      const mm = state.meta.maps[state.mapLayer], R = RAMPS[state.mapLayer];
      html += `<div>${R.name} <span class="muted">(${mm.unit})</span></div>
        <div class="ramp" style="background:linear-gradient(90deg,${R.stops.join(",")})"></div>
        <div class="ticks"><span>${fmt(mm.min, mm.max <= 1 ? 1 : 0)}</span><span>${fmt((mm.min + mm.max) / 2, mm.max <= 1 ? 1 : 0)}</span><span>${fmt(mm.max, mm.max <= 1 ? 1 : 0)}${state.mapLayer === "rel_modulus" || state.mapLayer === "bending_strain" ? "" : "+"}</span></div>`;
      if (state.mapLayer === "bending_strain") html += `<div class="muted" style="margin-top:4px">1 = máxima deformación de esta sección</div>`;
    }
    if ($("#chkCanals").checked) {
      const mode = $("#canalColor").value;
      html += `<div style="margin-top:${html ? 10 : 0}px">Canales</div>`;
      if (mode === "zone") html += `<div class="keys">${ZONES.map((z, i) => `<span class="key"><i class="sw" style="background:${ZONE_COLORS[i]}"></i>${z}</span>`).join("")}<span class="key"><i class="sw" style="background:#bbb"></i>Fuera de la corteza (excluido)</span></div>`;
      else html += `<div class="ramp" style="background:linear-gradient(90deg,#1757ac,#338ced,#84b9f3,#e8f2fe)"></div><div class="ticks">${mode === "d" ? "<span>20 µm</span><span>85</span><span>150+ µm</span>" : "<span>40 %</span><span>70</span><span>100 %</span>"}</div>`;
    }
    if ($("#chkMech").checked) html += `<div class="keys" style="margin-top:10px"><span class="key">– – Eje neutro de la flexión más desfavorable</span><span class="key"><i class="sw" style="background:#fbb315"></i>Punto de mayor deformación</span></div>`;
    L.innerHTML = html; L.hidden = !html;
  }

  // ---------- pestañas ----------
  document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("active", x === b));
    document.querySelectorAll(".tab-body").forEach(t => t.hidden = t.id !== "tab-" + b.dataset.tab);
    renderTab(b.dataset.tab);
  }));
  const activeTab = () => document.querySelector(".tabs button.active").dataset.tab;
  function renderAllPanels() { renderTab(activeTab()); }
  function renderTab(t) {
    ({ summary: renderSummary, zones: renderZones, mech: renderMech, compare: renderCompare, gen: renderGen, method: renderMethod })[t]();
  }

  const tile = (label, value, unit, note, wide) =>
    `<div class="tile${wide ? " wide" : ""}"><div class="label">${label}</div><div class="value">${value}<small>${unit || ""}</small></div>${note ? `<div class="note">${note}</div>` : ""}</div>`;

  function notices() {
    let h = "";
    if (state.meta && state.meta.scale_confirmed === false)
      h += `<div class="notice"><span class="icon">!</span><div><b>Escala sin confirmar.</b> Esta muestra no tiene TIF calibrado; se asume 1,515 µm/px como en AH1. Las medidas en µm y mm podrían estar escaladas.</div></div>`;
    if (state.meta && state.meta.has_cortex_override)
      h += `<div class="notice info"><span class="icon">i</span><div>La corteza de esta muestra se ha <b>corregido a mano</b>.</div></div>`;
    return h;
  }

  function renderSummary() {
    const s = state.summary, el = $("#tab-summary"); if (!s) return;
    const R = s.clark_evans_R, Rtxt = R > 1.05 ? "más regular que el azar" : R < 0.95 ? "agrupado" : "aleatorio";
    el.innerHTML = `
      ${notices()}
      <h3>Muestra ${s.sample}</h3>
      <div class="tiles">
        ${tile("Área cortical (Ct.Ar)", fmt(s["Ct.Ar_mm2"], 0), " mm²", `Sección total ${fmt(s["Tt.Ar_mm2"], 0)} mm² · corteza ${fmt(s["Ct.Ar/Tt.Ar_pct"], 0)} %`)}
        ${tile("Canales de Havers", s["N.Ca"].toLocaleString("es-ES"), "", `${s["N.Ca_excluded_outside_cortex"]} detecciones fuera del hueso, excluidas`)}
        ${tile("Densidad de canales", fmt(s["N.Ca/Ct.Ar_per_mm2"], 1), " /mm²", "≈ osteonas intactas por mm²")}
        ${tile("Diámetro del canal", fmt(s["Ca.Dm_median_um"], 0), " µm", `mediana · media ${fmt(s["Ca.Dm_mean_um"], 0)} · p90 ${fmt(s["Ca.Dm_p90_um"], 0)} µm`)}
        ${tile("Porosidad de canales", fmt(s["Ca.Ar/Ct.Ar_pct"], 1), " %", "cota inferior de la porosidad cortical")}
        ${tile("Espaciado (Clark-Evans R)", fmt(R, 2), "", Rtxt)}
      </div>
      <h3>Distribución del diámetro de canal</h3>
      <div id="histD"></div>
      <p class="lead">Diámetro equivalente (círculo de igual área) de los ${s["N.Ca"].toLocaleString("es-ES")} canales dentro de la corteza. Contorno real con SAM en el ${fmt(s.contour_method_sam_pct, 1)} % de los casos; el resto, elipse de la caja.</p>
      <h3>Calidad del análisis</h3>
      <div class="tiles">
        ${tile("Umbral de confianza", fmt(s.conf_threshold * 100, 0), " %", "detecciones YOLO por debajo, descartadas")}
        ${tile("Escala", fmt(s.um_per_px, 3), " µm/px", state.meta.scale_confirmed ? "calibración ImageJ (AH1)" : "asumida")}
        ${tile("Huecos por color", fmt(s.macroporosity_color_pct_EXPERIMENTAL, 1), " %", "experimental: sensible a la tinción", false)}
        ${tile("Tiempo de análisis", fmt(s.processing_s || 0, 0), " s", "RTX 3080")}
      </div>`;
    const c = state.canals, d = [];
    for (let i = 0; i < c.d.length; i++) if (c.inC[i]) d.push(c.d[i]);
    Charts.histogram($("#histD"), d, { min: 0, max: 200, bins: 40, unit: "µm", xlabel: "diámetro (µm)", markers: [{ value: s["Ca.Dm_median_um"], label: "mediana" }] });
  }

  function renderZones() {
    const s = state.summary, el = $("#tab-zones"); if (!s) return;
    const keys = ["endostica", "media", "periosteal"];
    el.innerHTML = `${notices()}
      <h3>Gradiente radial</h3>
      <p class="lead">La corteza se divide en tres tercios por profundidad, del borde de la médula (endóstico) a la superficie externa (periosteal).</p>
      <div class="muted" style="font-size:12px">Densidad de canales (/mm²)</div><div id="zDen"></div>
      <div class="muted" style="font-size:12px;margin-top:8px">Porosidad de canales (%)</div><div id="zPor"></div>
      <div class="notice"><span class="icon">!</span><div>En la zona endóstica hay cavidades de reabsorción grandes que el modelo no detecta como canales. Su porosidad real es mayor de lo que se ve aquí; actívalas en <b>Huecos por color</b>.</div></div>
      <h3>Sectores angulares</h3>
      <div class="seg" id="roseMetric">
        <label><input type="radio" name="rm" value="N.Ca/Ct.Ar_per_mm2" checked><span>Densidad</span></label>
        <label><input type="radio" name="rm" value="Ca.Ar/Ct.Ar_pct"><span>Porosidad</span></label>
        <label><input type="radio" name="rm" value="Ca.Dm_mean_um"><span>Diámetro</span></label>
      </div>
      <div id="rose" style="display:flex;justify-content:center"></div>
      <p class="lead">8 sectores de 45° alrededor del centro de la sección. Pasa el ratón por un sector para verlo en el visor. La orientación anatómica (anterior, posterior, medial, lateral) no está registrada en las imágenes: los ángulos son los de la imagen (0° = derecha).</p>`;
    const zitems = (key, unit, d) => keys.map((k, i) => ({ label: ZONES[i], value: s.zones[k][key], color: ZONE_COLORS[i], highlight: true, tip: `<b>${ZONES[i]}</b><br>${fmt(s.zones[k][key], d)} ${unit}<br><span class="muted">área ${fmt(s.zones[k]["Ct.Ar_mm2"], 0)} mm²</span>` }));
    Charts.columns($("#zDen"), zitems("N.Ca/Ct.Ar_per_mm2", "/mm²", 1), { height: 150, digits: 1 });
    Charts.columns($("#zPor"), zitems("Ca.Ar/Ct.Ar_pct", "%", 2), { height: 150, digits: 2 });
    const drawRose = () => {
      const key = el.querySelector('input[name="rm"]:checked').value;
      const unit = { "N.Ca/Ct.Ar_per_mm2": "/mm²", "Ca.Ar/Ct.Ar_pct": "%", "Ca.Dm_mean_um": "µm" }[key];
      Charts.rose($("#rose"), s.sectors.map(sec => ({
        from: sec.angle_from_deg, to: sec.angle_to_deg, value: sec[key],
        tip: `<b>${sec.angle_from_deg}°–${sec.angle_to_deg}°</b><br>${fmt(sec[key], 1)} ${unit}<br><span class="muted">área cortical ${fmt(sec["Ct.Ar_mm2"], 0)} mm²</span>`,
        onHover: on => { hoverSector = on ? sec : null; draw(); },
      })), { unit, digits: key === "Ca.Ar/Ct.Ar_pct" ? 1 : 0 });
    };
    el.querySelectorAll('input[name="rm"]').forEach(r => r.addEventListener("change", drawRose));
    drawRose();
  }

  function renderMech() {
    const s = state.summary, el = $("#tab-mech"); if (!s || !s.mechanics) return;
    const m = s.mechanics, g = m.geometric, w = m.porosity_weighted, loss = m.stiffness_loss_pct;
    el.innerHTML = `${notices()}
      <h3>La sección como una viga</h3>
      <p class="lead">La resistencia de un hueso largo a doblarse o retorcerse depende de cómo se reparte el hueso alrededor de su eje, y de cuánto lo debilitan los poros. Esto sustituye al índice de fragilidad de la versión 2.0.</p>
      <div class="tiles">
        ${tile("Rigidez a torsión (J)", fmt(g.J_mm4, 0), " mm⁴", `con porosidad: ${fmt(w.J_mm4, 0)} mm⁴`)}
        ${tile("Pérdida por porosidad", fmt(loss.torsion_J, 0), " %", "de rigidez a torsión frente a hueso macizo")}
        ${tile("Módulo resistente mínimo", fmt(m.Z_min_porosity_weighted_mm3, 0), " mm³", `geométrico ${fmt(m.Z_min_geometric_mm3, 0)} mm³ · mayor = más resistente`)}
        ${tile("Forma (Imax/Imin)", fmt(g.Imax_Imin, 2), "", "1 = igual de rígido en todas las direcciones")}
      </div>
      <h3>Rigidez conservada (%)</h3>
      <div id="mechBars"></div>
      <div class="btn-row"><button class="btn small" id="btnShowMech">Ver en el visor: deformación y eje crítico</button></div>
      <h3>Cómo se calcula</h3>
      <div class="method">
        <ol>
          <li>Momentos de inercia de la sección cortical (Ixx, Iyy, Imax, Imin, J), la base de la biomecánica de huesos largos.</li>
          <li>Cada punto pesa según su rigidez local <code>E/E0 = (1 − P)^10,92</code> (Schaffler y Burr, 1988), con P = porosidad local de canales.</li>
          <li>Flexión: la deformación crece con la distancia al eje neutro. Se busca la dirección de flexión más desfavorable (36 direcciones). La estrella marca dónde se iniciaría el fallo según el criterio de deformación máxima.</li>
        </ol>
        <p class="ref">Límites: un corte 2D, material isótropo, sin cargas reales ni geometría 3D. Sirve para <b>comparar</b> zonas y muestras, no para predecir la carga de rotura en newtons. La porosidad usada es una cota inferior, así que la pérdida real de rigidez es probablemente mayor.</p>
      </div>`;
    Charts.columns($("#mechBars"), [
      { label: "Torsión (J)", value: 100 - loss.torsion_J, color: "var(--series-7)", highlight: true },
      { label: "Flexión (Imax)", value: 100 - loss.bending_Imax, color: "var(--series-7)", highlight: true },
      { label: "Flexión (Imin)", value: 100 - loss.bending_Imin, color: "var(--series-7)", highlight: true },
    ], { max: 100, unit: "%", digits: 0, height: 150 });
    $("#btnShowMech").onclick = async () => {
      document.querySelector('input[name="map"][value="bending_strain"]').checked = true;
      state.mapLayer = "bending_strain"; await ensureMap("bending_strain");
      $("#chkMech").checked = true; updateLegend(); viewer.viewport.goHome(); draw();
    };
  }

  async function loadAllSummaries() {
    await Promise.all(compareList().filter(n => !state.summaries[n]).map(async n => {
      state.summaries[n] = await (await fetch(`${DATA}${n}/web/summary.json?v=${state.ver}`)).json();
    }));
  }

  const METRICS = [
    ["Ct.Ar_mm2", "Área cortical", "mm²", 0], ["Ct.Ar/Tt.Ar_pct", "Corteza / sección", "%", 0],
    ["N.Ca/Ct.Ar_per_mm2", "Densidad de canales", "/mm²", 1], ["Ca.Dm_median_um", "Diámetro mediano", "µm", 0],
    ["Ca.Ar/Ct.Ar_pct", "Porosidad de canales", "%", 1], ["clark_evans_R", "Clark-Evans R", "", 2],
    ["mech.loss", "Pérdida de rigidez (torsión)", "%", 0], ["mech.J", "J geométrico", "mm⁴", 0],
  ];
  const metricValue = (s, key) => key === "mech.loss" ? s.mechanics.stiffness_loss_pct.torsion_J : key === "mech.J" ? s.mechanics.geometric.J_mm4 : s[key];

  async function renderCompare() {
    const el = $("#tab-compare");
    el.innerHTML = `<p class="muted">Cargando…</p>`;
    await loadAllSummaries();
    const names = compareList();
    el.innerHTML = `
      <h3>Comparar muestras</h3>
      <label class="muted" style="font-size:12px">Medida
        <select id="cmpMetric" style="background:var(--surface-2);border:1px solid var(--border);border-radius:6px;padding:3px 6px;margin-left:6px">
          ${METRICS.map(m => `<option value="${m[0]}">${m[1]}</option>`).join("")}
        </select></label>
      <div id="cmpBars" style="margin-top:8px"></div>
      <p class="lead">Haz clic en una barra para abrir esa muestra.${LOCAL ? "" : " En esta demo se pueden abrir " + index.samples.join(", ") + "; el resto solo se compara."}</p>
      <h3>Densidad frente a diámetro</h3>
      <div id="cmpScatter"></div>
      <p class="lead">Más canales por mm² indican más remodelado acumulado; canales más anchos suben la porosidad. Ambas cosas restan rigidez a la sección.</p>
      <h3>Tabla</h3>
      <div class="table-wrap"><table class="data" id="cmpTable"></table></div>`;
    const drawBars = () => {
      const key = $("#cmpMetric").value, m = METRICS.find(x => x[0] === key);
      Charts.columns($("#cmpBars"), names.map(n => ({
        label: n, value: metricValue(state.summaries[n], key), highlight: n === state.sample, dim: n !== state.sample,
        tip: `<b>${n}</b><br>${m[1]}: ${fmt(metricValue(state.summaries[n], key), m[3])} ${m[2]}${n === "AH6" ? "<br><span class='muted'>escala sin confirmar</span>" : ""}`,
        onClick: index.samples.includes(n) ? () => selectSample(n) : null,
      })), { unit: m[2], digits: m[3], height: 180 });
    };
    $("#cmpMetric").addEventListener("change", drawBars); drawBars();
    Charts.scatter($("#cmpScatter"), names.map(n => {
      const s = state.summaries[n];
      return { x: s["N.Ca/Ct.Ar_per_mm2"], y: s["Ca.Dm_median_um"], label: n + (n === "AH6" ? "*" : ""), highlight: n === state.sample, dim: n !== state.sample,
        tip: `<b>${n}</b><br>${fmt(s["N.Ca/Ct.Ar_per_mm2"], 1)} canales/mm²<br>${fmt(s["Ca.Dm_median_um"], 0)} µm de diámetro mediano`, onClick: index.samples.includes(n) ? () => selectSample(n) : null };
    }), { xlabel: "densidad de canales (/mm²)", ylabel: "diámetro mediano (µm)", height: 230 });
    let sortKey = null, asc = true;
    const drawTable = () => {
      let rows = names.slice();
      if (sortKey) rows.sort((a, b) => (metricValue(state.summaries[a], sortKey) - metricValue(state.summaries[b], sortKey)) * (asc ? 1 : -1));
      $("#cmpTable").innerHTML = `<thead><tr><th>Muestra</th>${METRICS.map(m => `<th data-k="${m[0]}" title="${m[1]}">${m[1].split(" ")[0]}${m[2] ? ` (${m[2]})` : ""}</th>`).join("")}</tr></thead>
        <tbody>${rows.map(n => `<tr class="${n === state.sample ? "current" : ""}"><td>${n}${n === "AH6" ? "*" : ""}</td>${METRICS.map(m => `<td>${fmt(metricValue(state.summaries[n], m[0]), m[3])}</td>`).join("")}</tr>`).join("")}</tbody>`;
      $("#cmpTable").querySelectorAll("th[data-k]").forEach(th => th.onclick = () => { asc = sortKey === th.dataset.k ? !asc : false; sortKey = th.dataset.k; drawTable(); });
    };
    drawTable();
    el.insertAdjacentHTML("beforeend", `<p class="lead">* AH6: escala sin confirmar.</p>`);
  }

  // ---------- generador ----------
  let genResult = null, genRegion = null;
  function realStats() {
    const c = state.canals, pxmm = state.meta.um_per_px / 1000, s = state.summary;
    const diam = [[], [], []], xs = [], ys = [];
    for (let i = 0; i < c.d.length; i++) if (c.inC[i] && c.zone[i] >= 0) { diam[c.zone[i]].push(c.d[i]); xs.push(c.x[i] * pxmm); ys.push(c.y[i] * pxmm); }
    const nn = Generator.clarkEvans(xs, ys, s["Ct.Ar_mm2"]).nn;
    const dens = ["endostica", "media", "periosteal"].map(k => s.zones[k]["N.Ca/Ct.Ar_per_mm2"]);
    return { diam, nn, dens, R: s.clark_evans_R };
  }

  function renderGen() {
    const s = state.summary, el = $("#tab-gen"); if (!s) return;
    el.innerHTML = `
      <h3>Generador de distribuciones</h3>
      <p class="lead">Sucesor de la Distribution App. Genera canales para Grasshopper a partir de lo <b>medido en ${s.sample}</b>: la densidad de cada zona, el espaciado (Clark-Evans R) y los diámetros reales. Después comprueba que lo generado se parece a lo real.</p>
      <div class="form-grid">
        <label class="full">Forma de la sección
          <select id="gRegion"><option value="mask">Corte real de ${s.sample}</option><option value="annulus">Anillo paramétrico</option></select></label>
        <label>Diámetro exterior (mm) <input id="gRo" type="number" value="25" min="5" max="60" step="0.5"></label>
        <label>Grosor cortical (mm) <input id="gTh" type="number" value="6" min="1" max="20" step="0.5"></label>
        <label>Densidad × <input id="gDm" type="number" value="1" min="0.2" max="3" step="0.05"></label>
        <label>Diámetro × <input id="gDd" type="number" value="1" min="0.5" max="2" step="0.05"></label>
        <label>Clark-Evans R objetivo <input id="gR" type="number" value="${s.clark_evans_R.toFixed(2)}" min="0.8" max="1.6" step="0.01"></label>
        <label>Semilla <input id="gSeed" type="number" value="1" min="1" step="1"></label>
      </div>
      <p class="lead" style="margin-top:6px">«Densidad ×» y «Diámetro ×» simulan escenarios (p. ej. canales un 20 % más grandes). No son presets clínicos: el efecto sobre la rigidez se calcula con la misma relación de Schaffler y Burr.</p>
      <div class="btn-row"><button class="btn primary small" id="gRun">Generar</button>
        <button class="btn small" id="gCsv" disabled>CSV para Grasshopper</button>
        <button class="btn small" id="gJson" disabled>JSON con metadatos</button>
        <button class="btn ghost small" id="gReal">CSV de los canales reales</button></div>
      <canvas id="gCanvas" class="gen-canvas"></canvas>
      <div id="gStats"></div>`;
    const toggleAnn = () => { const a = $("#gRegion").value === "annulus"; $("#gRo").disabled = !a; $("#gTh").disabled = !a; };
    $("#gRegion").onchange = toggleAnn; toggleAnn();
    $("#gRun").onclick = runGen;
    $("#gCsv").onclick = () => download(`${s.sample}_generado.csv`, Generator.toCSV(genResult, genRegion), "text/csv");
    $("#gJson").onclick = () => download(`${s.sample}_generado.json`, JSON.stringify(genJson(), null, 1), "application/json");
    $("#gReal").onclick = () => download(`${s.sample}_canales_reales.csv`, realCSV(), "text/csv");
  }

  async function runGen() {
    const s = state.summary, rs = realStats();
    if ($("#gRegion").value === "mask") {
      const radial = await ensureGrid("radial"), mk = state.masks;
      genRegion = Generator.regionFromMask(mk.cortex, mk.w, mk.h, radial.v, radial.w, radial.h, state.meta.um_per_px / state.meta.mask_scale / 1000);
    } else genRegion = Generator.regionAnnulus(+$("#gRo").value / 2, +$("#gTh").value);
    $("#gRun").disabled = true; $("#gRun").textContent = "Generando…";
    await new Promise(r => setTimeout(r, 20));
    const t0 = performance.now();
    genResult = Generator.run({ region: genRegion, density: rs.dens, targetR: +$("#gR").value, diam: rs.diam, seed: +$("#gSeed").value,
      densMult: +$("#gDm").value, diamMult: +$("#gDd").value, realNN: rs.nn });
    genResult.params = { region: $("#gRegion").value, densMult: +$("#gDm").value, diamMult: +$("#gDd").value, targetR: +$("#gR").value, seed: +$("#gSeed").value, ms: performance.now() - t0 };
    $("#gRun").disabled = false; $("#gRun").textContent = "Generar";
    $("#gCsv").disabled = $("#gJson").disabled = false;
    drawGen(); genStats(s, rs);
  }

  function drawGen() {
    const c = $("#gCanvas"), dpr = devicePixelRatio || 1, W = c.clientWidth;
    c.width = W * dpr; c.height = W * dpr;
    const x = c.getContext("2d"); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, W, W);
    const r = genResult, pad = 10;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    r.xs.forEach((v, i) => { minX = Math.min(minX, v); maxX = Math.max(maxX, v); minY = Math.min(minY, r.ys[i]); maxY = Math.max(maxY, r.ys[i]); });
    const sc = (W - 2 * pad) / Math.max(maxX - minX, maxY - minY);
    const offX = pad + ((W - 2 * pad) - (maxX - minX) * sc) / 2, offY = pad + ((W - 2 * pad) - (maxY - minY) * sc) / 2;
    for (let i = 0; i < r.xs.length; i++) {
      x.fillStyle = ZONE_COLORS[r.zs[i]];
      x.beginPath(); x.arc(offX + (r.xs[i] - minX) * sc, offY + (r.ys[i] - minY) * sc, Math.max(0.8, r.d[i] / 1000 / 2 * sc), 0, 7); x.fill();
    }
    x.fillStyle = "#9c9c9c"; x.font = "11px system-ui";
    x.fillText(`${r.xs.length.toLocaleString("es-ES")} canales · ${fmt(maxX - minX, 1)} × ${fmt(maxY - minY, 1)} mm`, pad, W - 4);
  }

  function genStats(s, rs) {
    const st = genResult.stats, realP = s["Ca.Ar/Ct.Ar_pct"], dm = genResult.params.densMult, dd = genResult.params.diamMult;
    const scen = dm !== 1 || dd !== 1;
    const realE = Math.pow(1 - realP / 100, 10.92);
    const row = (k, real, gen, d, unit, note) => `<tr><td>${k}</td><td>${fmt(real, d)}${unit}</td><td>${fmt(gen, d)}${unit}</td><td class="muted">${note || ""}</td></tr>`;
    $("#gStats").innerHTML = `
      <h3>Validación: real frente a generado</h3>
      <div class="chart-legend">${ZONES.map((z, i) => `<span><i style="background:${ZONE_COLORS[i]}"></i>${z}</span>`).join("")}</div>
      <table class="data"><thead><tr><th>Medida</th><th>${s.sample}</th><th>Generado</th><th></th></tr></thead><tbody>
        ${row("Densidad (/mm²)", s["N.Ca/Ct.Ar_per_mm2"] * dm, st.density, 2, "", scen ? "objetivo × escenario" : "")}
        ${row("Clark-Evans R", +$("#gR").value, st.R, 3, "", `r0 = ${fmt(genResult.r0 * 1000, 0)} µm`)}
        ${row("Diámetro mediano (µm)", s["Ca.Dm_median_um"] * dd, st.medianD, 1, "", "")}
        ${row("Porosidad de canales (%)", scen ? NaN : realP, st.porosity, 2, "", scen ? `real ${fmt(realP, 2)} %` : "")}
        ${row("Rigidez relativa media", scen ? NaN : realE, st.relModulus, 3, "", scen ? `real ${fmt(realE, 3)}` : "(1−P)^10,92")}
        <tr><td>KS vecino más próximo</td><td colspan="2">${genResult.params.region === "mask" ? fmt(st.ksNN, 3) : "–"}</td><td class="muted">${genResult.params.region === "mask" ? (st.ksNN < 0.1 ? "muy parecido" : st.ksNN < 0.2 ? "parecido" : "distinto") : "solo con el corte real"}</td></tr>
      </tbody></table>
      <p class="lead">KS = diferencia máxima entre las distribuciones de distancia al vecino más próximo, real y generada (0 = idénticas). Mide si el patrón espacial se parece, no solo la media. ${st.unplaced ? `<br>${st.unplaced} canales no cupieron con la distancia mínima.` : ""}</p>
      ${scen ? `<div class="notice info"><span class="icon">i</span><div>Escenario: la porosidad pasa de ${fmt(realP, 1)} % a ${fmt(st.porosity, 1)} % y la rigidez relativa media de ${fmt(realE, 2)} a ${fmt(st.relModulus, 2)} (${fmt(100 * (st.relModulus / realE - 1), 0)} %).</div></div>` : ""}`;
  }

  function genJson() {
    const r = genResult, [cx, cy] = genRegion.center;
    return {
      metadata: { software: "Havers Analysis 3.0 · generador", generated: new Date().toISOString(), source_sample: state.sample,
        model: "Inhibición secuencial simple calibrada a Clark-Evans R; densidad por zona y diámetros remuestreados de la muestra",
        params: r.params, stats: r.stats, min_distance_um: r.r0 * 1000, units: { position: "mm (centrada, Y hacia arriba)", diameter: "µm" } },
      canals: r.xs.map((x, i) => ({ x_mm: +(x - cx).toFixed(4), y_mm: +(-(r.ys[i] - cy)).toFixed(4), diam_um: +r.d[i].toFixed(1), zone: ["endostica", "media", "periosteal"][r.zs[i]] })),
    };
  }

  function realCSV() {
    const c = state.canals, um = state.meta.um_per_px, [cx, cy] = state.summary.center_px;
    const zn = ["endostica", "media", "periosteal"], rows = ["section_name,x_mm,y_mm,z_mm,angle_degrees,radial_mm,canal_diam_um,zone"];
    for (let i = 0; i < c.d.length; i++) {
      if (!c.inC[i]) continue;
      const x = (c.x[i] - cx) * um / 1000, y = -(c.y[i] - cy) * um / 1000;
      rows.push(["Diáfisis", x.toFixed(4), y.toFixed(4), "0", ((Math.atan2(y, x) * 180 / Math.PI + 360) % 360).toFixed(2), Math.hypot(x, y).toFixed(4), c.d[i].toFixed(1), zn[c.zone[i]] || ""].join(","));
    }
    return rows.join("\n");
  }

  function download(name, text, type) {
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type })); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  function renderMethod() {
    $("#tab-method").innerHTML = `<div class="method">
      <h3>Qué hace esta herramienta</h3>
      <p>Analiza mosaicos de microscopía de secciones transversales de fémur humano. Localiza y mide los canales de Havers y calcula medidas histomorfométricas estándar y propiedades mecánicas de la sección.</p>
      <h4>1 · Detección</h4>
      <p>Modelo YOLO11s entrenado en Roboflow (TFG, 2025): mAP50 = 0,815, precisión 0,762, recall 0,791, según las métricas guardadas en el propio modelo. La imagen se recorre en trozos de 1.200 px solapados 256 px, a resolución nativa. Las cajas cortadas por un borde interior se descartan porque el canal aparece entero en el trozo vecino, y los duplicados se eliminan con NMS global.</p>
      <h4>2 · Hueso cortical</h4>
      <p>Procesamiento de imagen clásico: el tejido se separa por saturación de color (el hueso teñido frente a la resina). Se limita a zonas con al menos 2 canales/mm², porque los canales solo existen en la corteza. El mayor hueco interior es la cavidad medular. Las detecciones fuera de la corteza se excluyen. En la versión local se puede corregir a mano.</p>
      <h4>3 · Contorno de cada canal</h4>
      <p>SAM 2.1 (Segment Anything, Meta), un modelo general preentrenado que no se ha reentrenado, recibe la caja de YOLO y devuelve el contorno. Control de calidad: si el contorno no es convexo (solidez &lt; 0,85) o su área no encaja con la caja, se usa la elipse de la caja.</p>
      <h4>4 · Medidas</h4>
      <p>Nomenclatura ASBMR: Ct.Ar, Tt.Ar, Ma.Ar, N.Ca/Ct.Ar, Ca.Dm, Ca.Ar/Ct.Ar; gradiente en tercios radiales; 8 sectores; índice de Clark-Evans de vecino más próximo. Escala: 1,515 µm/px (calibración ImageJ del TIF de AH1).</p>
      <h4>5 · Mecánica</h4>
      <p>Teoría de vigas con módulo local E/E0 = (1−P)^10,92. Se dan momentos de inercia, J, módulo resistente mínimo y el mapa de deformación en la dirección de flexión más desfavorable.</p>
      <h4>Limitaciones</h4>
      <ul>
        <li>La densidad de canales ≈ osteonas intactas; no es la OPD forense, que suma fragmentos.</li>
        <li>La porosidad de canales es una cota inferior: no incluye Volkmann, lagunas ni cavidades de reabsorción grandes.</li>
        <li>Huesos arqueológicos con tinción y conservación variables; la capa de huecos por color es experimental.</li>
        <li>No se estima la edad: incluso estudios específicos con cortes femorales completos no han logrado un modelo fiable (Minella et al., 2025), y el modelo no detecta fragmentos de osteona.</li>
        <li>No es una herramienta diagnóstica.</li>
      </ul>
      <h4>Referencias</h4>
      <p class="ref">Dempster DW et al. (2013) Standardized nomenclature, symbols, and units for bone histomorphometry. J Bone Miner Res 28:2–17.<br>
      Schaffler MB, Burr DB (1988) Stiffness of compact bone: effects of porosity and density. J Biomech 21:13–16.<br>
      McCalden RW et al. (1993) Age-related changes in the tensile properties of cortical bone. J Bone Joint Surg Am 75:1193–1205.<br>
      Ruff CB, Hayes WC (1983) Cross-sectional geometry of Pecos Pueblo femora and tibiae. Am J Phys Anthropol 60:359–381.<br>
      Clark PJ, Evans FC (1954) Distance to nearest neighbor as a measure of spatial relationships in populations. Ecology 35:445–453.<br>
      Ravi N et al. (2024) SAM 2: Segment Anything in images and videos. arXiv:2408.00714.<br>
      Minella et al. (2025) Age estimation through osteon histomorphometry: femoral cross-sections from historical autopsy samples. Forensic Sci 5(4):50.</p>
      <h4>Autoría</h4>
      <p>TFG de Joan Blanch Jiménez (ELISAVA, 2025), proyecto Phygital Human Bone. Versión 3.0 desarrollada con Claude (Anthropic) a partir de la versión 2.0.</p>
    </div>`;
  }

  // ---------- edición manual de la corteza (solo local) ----------
  $("#btnEdit").onclick = () => {
    const mk = state.masks, c = document.createElement("canvas"); c.width = mk.w; c.height = mk.h;
    const x = c.getContext("2d"), id = x.createImageData(mk.w, mk.h);
    for (let i = 0; i < mk.cortex.length; i++) if (mk.cortex[i]) id.data.set([10, 172, 35, 255], i * 4);
    x.putImageData(id, 0, 0);
    editing = { canvas: c, ctx: x, painting: false };
    $("#editBar").hidden = false; $("#layersPanel").hidden = true;
    cv.classList.add("editing"); viewer.setMouseNavEnabled(false); brushLabel(); draw();
  };
  const brushLabel = () => { $("#brushLabel").textContent = `${fmt(+$("#brushSize").value / 1000, 2)} mm`; };
  $("#brushSize").oninput = () => { brushLabel(); draw(); };
  let spaceDown = false;
  addEventListener("keydown", e => { if (e.code === "Space" && editing && !spaceDown) { spaceDown = true; viewer.setMouseNavEnabled(true); cv.classList.remove("editing"); e.preventDefault(); } });
  addEventListener("keyup", e => { if (e.code === "Space" && editing) { spaceDown = false; viewer.setMouseNavEnabled(false); cv.classList.add("editing"); } });
  function paint(e) {
    const p = eventToImage(e), s = state.meta.mask_scale, r = +$("#brushSize").value / state.meta.um_per_px / 2 * s;
    const x = editing.ctx; x.globalCompositeOperation = document.querySelector('input[name="brush"]:checked').value === "add" ? "source-over" : "destination-out";
    x.fillStyle = x.strokeStyle = "rgb(10,172,35)";
    const cx = p.x * s, cy = p.y * s;
    if (editing.last) { // une con el punto anterior para que el trazo sea continuo
      x.lineWidth = 2 * r; x.lineCap = "round"; x.beginPath(); x.moveTo(editing.last[0], editing.last[1]); x.lineTo(cx, cy); x.stroke();
    }
    x.beginPath(); x.arc(cx, cy, r, 0, 7); x.fill(); x.globalCompositeOperation = "source-over";
    editing.last = [cx, cy];
  }
  cv.addEventListener("pointerdown", e => { if (!editing) return; editing.painting = true; cv.setPointerCapture(e.pointerId); paint(e); draw(); });
  cv.addEventListener("pointermove", e => { if (!editing) return; const p = eventToImage(e); editing.cursor = { x: p.sx, y: p.sy }; if (editing.painting) paint(e); draw(); });
  cv.addEventListener("pointerup", () => { if (editing) { editing.painting = false; editing.last = null; } });
  cv.addEventListener("wheel", e => {
    if (!editing) return; e.preventDefault();
    const r = cv.getBoundingClientRect(), pt = viewer.viewport.pointFromPixel(new OpenSeadragon.Point(e.clientX - r.left, e.clientY - r.top));
    viewer.viewport.zoomBy(e.deltaY < 0 ? 1.2 : 1 / 1.2, pt); viewer.viewport.applyConstraints();
  }, { passive: false });
  function endEdit() { editing = null; $("#editBar").hidden = true; $("#layersPanel").hidden = false; cv.classList.remove("editing"); viewer.setMouseNavEnabled(true); draw(); }
  $("#btnEditCancel").onclick = endEdit;
  async function afterRecompute() { state.ver = Date.now(); delete state.summaries[state.sample]; endEdit(); await loadSample(state.sample); }
  $("#btnEditSave").onclick = async () => {
    const mk = state.masks, src = editing.ctx.getImageData(0, 0, mk.w, mk.h).data;
    const out = document.createElement("canvas"); out.width = mk.w; out.height = mk.h;
    const ox = out.getContext("2d"), id = ox.createImageData(mk.w, mk.h);
    for (let i = 0; i < mk.w * mk.h; i++) { const v = src[i * 4 + 3] > 127 ? 255 : 0; id.data.set([v, v, v, 255], i * 4); }
    ox.putImageData(id, 0, 0);
    const blob = await new Promise(r => out.toBlob(r, "image/png"));
    const fd = new FormData(); fd.append("mask", blob, "cortex.png");
    $("#btnEditSave").disabled = true; $("#btnEditSave").textContent = "Recalculando…";
    const r = await fetch(`/api/samples/${state.sample}/cortex`, { method: "POST", body: fd });
    $("#btnEditSave").disabled = false; $("#btnEditSave").textContent = "Guardar y recalcular";
    if (!r.ok) { alertBox((await r.json()).detail || "Error"); return; }
    await afterRecompute();
  };
  $("#btnEditReset").onclick = async () => {
    $("#btnEditReset").disabled = true;
    await fetch(`/api/samples/${state.sample}/cortex`, { method: "DELETE" });
    $("#btnEditReset").disabled = false; await afterRecompute();
  };
  function alertBox(msg) { const t = $("#tooltip"); t.textContent = msg; t.hidden = false; t.style.left = "40%"; t.style.top = "70px"; setTimeout(() => t.hidden = true, 4000); }

  // ---------- analizar muestra nueva (solo local) ----------
  $("#btnAnalyze").onclick = () => { $("#jobLog").hidden = true; $("#dlgAnalyze").showModal(); };
  $("#formAnalyze").addEventListener("submit", async e => {
    if (e.submitter && e.submitter.value === "cancel") return;
    e.preventDefault();
    const f = e.target, fd = new FormData(f), log = $("#jobLog");
    log.hidden = false; log.textContent = "Subiendo imagen…"; $("#btnAnalyzeGo").disabled = true;
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) { log.textContent = j.detail || "Error"; $("#btnAnalyzeGo").disabled = false; return; }
    const poll = async () => {
      const st = await (await fetch(`/api/jobs/${j.job}`)).json();
      log.textContent = st.log.join("\n"); log.scrollTop = log.scrollHeight;
      if (st.state === "done") { $("#btnAnalyzeGo").disabled = false; index.samples = (await (await fetch(DATA + "index.json?" + Date.now())).json()).samples; renderSampleTabs(); $("#dlgAnalyze").close(); selectSample(j.sample); }
      else if (st.state === "error") { $("#btnAnalyzeGo").disabled = false; }
      else setTimeout(poll, 1500);
    };
    poll();
  });

  // ---------- muestras ----------
  function renderSampleTabs() {
    $("#sampleTabs").innerHTML = index.samples.map(n =>
      `<button class="sample-tab" data-s="${n}" aria-current="${n === state.sample}"><img src="${DATA}${n}/web/thumb.jpg" alt="">${n}</button>`).join("");
    document.querySelectorAll(".sample-tab").forEach(b => b.onclick = () => selectSample(b.dataset.s));
  }
  async function selectSample(n) {
    if (n === state.sample) return;
    history.replaceState(null, "", "#" + n);
    await loadSample(n);
  }
  renderSampleTabs();
  if (!LOCAL) {
    const w = $("#welcome"); w.hidden = false;
    $("#welcomeGo").onclick = () => { w.hidden = true; };
    $("#authorLink").hidden = false;
  }
  const first = index.samples.includes(location.hash.slice(1)) ? location.hash.slice(1) : (index.samples.includes("AH2") ? "AH2" : index.samples[0]);
  await loadSample(first);
})();
