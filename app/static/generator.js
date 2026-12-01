/* Generador de distribuciones de canales a partir de datos medidos (sucesor de la Distribution App 2.0).

   Modelo: proceso de inhibición secuencial simple (SSI, "hard-core"). Los puntos se colocan al azar
   y se rechaza cualquiera a menos de r0 de otro ya aceptado. r0 se calibra por bisección para
   reproducir el índice de Clark-Evans R medido. La densidad por zona radial (endóstica / media /
   periosteal) y los diámetros (remuestreo de los medidos en cada zona) salen de la muestra real.
   Validación: densidad, R, diámetro mediano, porosidad y distancia KS entre las distribuciones de
   distancia al vecino más próximo (real frente a generada). */
(function () {
  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      let t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }

  /* Distancias al vecino más próximo con rejilla */
  function nnDistances(xs, ys, cell) {
    const n = xs.length, grid = new Map(), key = (i, j) => i * 100003 + j;
    for (let k = 0; k < n; k++) {
      const kk = key(Math.floor(xs[k] / cell), Math.floor(ys[k] / cell));
      (grid.get(kk) || grid.set(kk, []).get(kk)).push(k);
    }
    const out = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const ci = Math.floor(xs[k] / cell), cj = Math.floor(ys[k] / cell);
      let best = Infinity;
      for (let ring = 1; ring <= 6; ring++) {
        for (let di = -ring; di <= ring; di++) for (let dj = -ring; dj <= ring; dj++) {
          if (Math.max(Math.abs(di), Math.abs(dj)) !== ring && ring > 1) continue;
          const b = grid.get(key(ci + di, cj + dj)); if (!b) continue;
          for (const o of b) if (o !== k) { const d = Math.hypot(xs[o] - xs[k], ys[o] - ys[k]); if (d < best) best = d; }
        }
        // Los puntos aún no visitados están a ≥ ring·cell: si ya hay uno más cerca, se para
        if (best <= ring * cell) break;
      }
      out[k] = best;
    }
    return out;
  }

  function clarkEvans(xs, ys, area) {
    const n = xs.length; if (n < 3) return { R: NaN, nn: new Float64Array(0) };
    const lam = n / area, cell = 1.2 / Math.sqrt(lam);
    const nn = nnDistances(xs, ys, cell);
    let s = 0; for (const d of nn) s += d;
    return { R: (s / n) / (0.5 / Math.sqrt(lam)), nn };
  }

  function ksDistance(a, b) {
    const A = Float64Array.from(a).sort(), B = Float64Array.from(b).sort();
    let i = 0, j = 0, d = 0;
    while (i < A.length && j < B.length) {
      if (A[i] <= B[j]) i++; else j++;
      d = Math.max(d, Math.abs(i / A.length - j / B.length));
    }
    return d;
  }

  const median = arr => { const s = Float64Array.from(arr).sort(); return s.length ? s[s.length >> 1] : NaN; };

  /* Regiones. Cada una ofrece: area[z] (mm²), sample(rng, z) -> [x, y] en mm, centro [cx, cy] */
  function regionFromMask(mask, w, h, radial, rw, rh, pxmm) {
    const pix = [[], [], []];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      const r = radial[Math.min(rh - 1, (y * rh / h) | 0) * rw + Math.min(rw - 1, (x * rw / w) | 0)];
      const rel = r ? (r - 1) / 254 : 0.5;
      pix[rel < 1 / 3 ? 0 : rel < 2 / 3 ? 1 : 2].push(y * w + x);
    }
    let sx = 0, sy = 0, n = 0;
    pix.forEach(p => p.forEach(i => { sx += i % w; sy += (i / w) | 0; n++; }));
    return {
      kind: "mask", w, h, pxmm,
      area: pix.map(p => p.length * pxmm * pxmm),
      center: [sx / n * pxmm, sy / n * pxmm],
      sample(rng, z) { const i = pix[z][(rng() * pix[z].length) | 0]; return [((i % w) + rng()) * pxmm, (((i / w) | 0) + rng()) * pxmm]; },
      outline: { mask, w, h },
    };
  }

  function regionAnnulus(Ro, thick) {
    const Ri = Math.max(Ro - thick, 0);
    const rb = [Ri, Ri + thick / 3, Ri + 2 * thick / 3, Ro];
    return {
      kind: "annulus", Ro, Ri,
      area: [0, 1, 2].map(z => Math.PI * (rb[z + 1] ** 2 - rb[z] ** 2)),
      center: [Ro, Ro],
      sample(rng, z) {
        const r = Math.sqrt(rb[z] ** 2 + rng() * (rb[z + 1] ** 2 - rb[z] ** 2)), a = rng() * 2 * Math.PI;
        return [Ro + r * Math.cos(a), Ro + r * Math.sin(a)];
      },
    };
  }

  /* Genera con distancia mínima r0. target[z] = número de puntos por zona */
  function ssi(region, target, r0, seed) {
    const rng = mulberry32(seed);
    const xs = [], ys = [], zs = [];
    const cell = Math.max(r0, 1e-3), grid = new Map(), key = (i, j) => i * 100003 + j;
    const r02 = r0 * r0;
    const order = [];
    target.forEach((n, z) => { for (let k = 0; k < n; k++) order.push(z); });
    for (let k = order.length - 1; k > 0; k--) { const j = (rng() * (k + 1)) | 0; [order[k], order[j]] = [order[j], order[k]]; }
    let fails = 0;
    for (const z of order) {
      let placed = false;
      for (let a = 0; a < 80 && !placed; a++) {
        const [x, y] = region.sample(rng, z);
        const ci = Math.floor(x / cell), cj = Math.floor(y / cell);
        let ok = true;
        if (r0 > 0) {
          outer: for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) {
            const b = grid.get(key(ci + di, cj + dj)); if (!b) continue;
            for (const o of b) { const dx = xs[o] - x, dy = ys[o] - y; if (dx * dx + dy * dy < r02) { ok = false; break outer; } }
          }
        }
        if (ok) {
          const id = xs.length; xs.push(x); ys.push(y); zs.push(z);
          const kk = key(ci, cj); (grid.get(kk) || grid.set(kk, []).get(kk)).push(id);
          placed = true;
        }
      }
      if (!placed) fails++;
    }
    return { xs, ys, zs, fails };
  }

  /* opts: region, density[3] (/mm²), targetR, diam[3] (arrays µm), seed, densMult, diamMult, realNN */
  function run(opts) {
    const { region, seed = 1 } = opts;
    const area = region.area.reduce((a, b) => a + b, 0);
    const target = region.area.map((A, z) => Math.round(A * opts.density[z] * (opts.densMult || 1)));
    const N = target.reduce((a, b) => a + b, 0);
    const lam = N / area, rMax = 1.6 / Math.sqrt(lam);
    let lo = 0, hi = rMax, best = null;
    for (let it = 0; it < 12; it++) {
      const r0 = (lo + hi) / 2;
      const g = ssi(region, target, r0, seed);
      const ce = clarkEvans(g.xs, g.ys, area);
      const cand = { ...g, r0, R: ce.R, nn: ce.nn };
      if (!best || Math.abs(cand.R - opts.targetR) < Math.abs(best.R - opts.targetR)) best = cand;
      if (ce.R < opts.targetR && g.fails < 0.01 * N) lo = r0; else hi = r0;
    }
    const rng = mulberry32(seed + 7);
    const dm = opts.diamMult || 1;
    const d = best.zs.map(z => { const pool = opts.diam[z].length ? opts.diam[z] : opts.diam.flat(); return pool[(rng() * pool.length) | 0] * dm; });
    const poreArea = d.reduce((s, v) => s + Math.PI * (v / 1000) ** 2 / 4, 0);
    const P = poreArea / area;
    return {
      xs: best.xs, ys: best.ys, zs: best.zs, d, r0: best.r0,
      stats: {
        N: best.xs.length, density: best.xs.length / area, R: best.R, area,
        medianD: median(d), porosity: 100 * P, relModulus: Math.pow(1 - P, 10.92),
        ksNN: opts.realNN && opts.realNN.length ? ksDistance(opts.realNN, best.nn) : NaN,
        unplaced: N - best.xs.length,
      },
    };
  }

  function toCSV(res, region, sectionName = "Diáfisis") {
    const [cx, cy] = region.center;
    const zn = ["endostica", "media", "periosteal"];
    const rows = ["section_name,x_mm,y_mm,z_mm,angle_degrees,radial_mm,canal_diam_um,zone"];
    for (let i = 0; i < res.xs.length; i++) {
      const x = res.xs[i] - cx, y = -(res.ys[i] - cy); // eje Y hacia arriba (convención CAD)
      const ang = (Math.atan2(y, x) * 180 / Math.PI + 360) % 360;
      rows.push([sectionName, x.toFixed(4), y.toFixed(4), "0", ang.toFixed(2), Math.hypot(x, y).toFixed(4),
        res.d[i].toFixed(1), zn[res.zs[i]]].join(","));
    }
    return rows.join("\n");
  }

  window.Generator = { run, toCSV, regionFromMask, regionAnnulus, clarkEvans, ksDistance, median, mulberry32 };
})();
