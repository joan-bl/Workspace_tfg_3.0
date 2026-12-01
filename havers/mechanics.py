"""Análisis mecánico de la sección: teoría de vigas con rigidez ponderada por porosidad.

Sustituye al "índice de fragilidad" de la Breaking App 2.0 (fórmula heurística sin base experimental).

Fundamento:
- La diáfisis femoral se modela como una viga. Su resistencia a flexión y torsión depende de cómo está
  repartido el material respecto al eje neutro: momentos de inercia de área I y momento polar J
  (método estándar en biomecánica de huesos largos; p. ej. Ruff & Hayes 1983, Am J Phys Anthropol 60:359-381).
- Cada píxel de corteza pesa según su rigidez local relativa. Se usa la relación potencial de
  Schaffler & Burr (1988, J Biomech 21:13-16): el módulo de Young crece con la fracción de volumen óseo
  (1 − P) elevada a ≈10.9. Se usa SOLO de forma relativa, E/E0 = (1 − P)^10.92, sin valores absolutos.
- La porosidad P local es la de canales de Havers medida (cota inferior). Por eso la rigidez relativa
  es una cota superior.
- Deformación por flexión en la dirección θ (Navier con módulo ponderado): ε = M·d_θ(x) / (E0·I_w,θ).
  El hueso cortical falla al superar una deformación casi constante (criterio de deformación), así que
  el punto crítico lo marca la geometría (la fibra más alejada del eje neutro) y la porosidad actúa
  reduciendo la rigidez de toda la sección (I_w). Para cada píxel se toma la peor dirección de flexión.
- Para comparar muestras: módulo resistente mínimo Z_min = min_θ I_w,θ / d_max,θ (mm³). Mayor = más resistente.
- Mapa local de rigidez relativa e(x): señala zonas debilitadas por la porosidad.

Limitaciones: modelo 2D de una sola sección, material isótropo y sin cargas reales del paciente.
Es comparativo (entre zonas y entre muestras), no predice cargas de rotura en newtons.
"""
from __future__ import annotations

import math

import numpy as np

SCHAFFLER_BURR_EXP = 10.92


def relative_modulus(porosity_pct: np.ndarray, exponent: float = SCHAFFLER_BURR_EXP) -> np.ndarray:
    p = np.clip(np.nan_to_num(porosity_pct, nan=0.0) / 100.0, 0, 0.99)
    return (1 - p) ** exponent


def _moments(mask, weight, px_mm):
    ys, xs = np.nonzero(mask)
    wgt = weight[ys, xs] if weight is not None else np.ones(len(xs))
    x = xs * px_mm
    y = ys * px_mm
    dA = px_mm ** 2
    W = wgt.sum() * dA
    cx, cy = (wgt * x).sum() * dA / W, (wgt * y).sum() * dA / W
    dx, dy = x - cx, y - cy
    Ixx = (wgt * dy ** 2).sum() * dA          # flexión alrededor del eje horizontal
    Iyy = (wgt * dx ** 2).sum() * dA
    Ixy = (wgt * dx * dy).sum() * dA
    avg = (Ixx + Iyy) / 2
    diff = math.sqrt(((Ixx - Iyy) / 2) ** 2 + Ixy ** 2)
    Imax, Imin = avg + diff, avg - diff
    theta = 0.5 * math.degrees(math.atan2(-2 * Ixy, Ixx - Iyy))
    return dict(area_mm2=W, cx_mm=cx, cy_mm=cy, Ixx_mm4=Ixx, Iyy_mm4=Iyy, Ixy_mm4=Ixy,
                Imax_mm4=Imax, Imin_mm4=Imin, J_mm4=Imax + Imin, principal_angle_deg=theta,
                Imax_Imin=Imax / max(Imin, 1e-12)), (xs, ys, dx, dy)


def section_analysis(cortex: np.ndarray, porosity_pct: np.ndarray, um_per_small_px: float,
                     n_dirs: int = 36) -> tuple[dict, np.ndarray, np.ndarray]:
    """Devuelve (propiedades, mapa de rigidez relativa, índice de deformación a flexión 0–1)."""
    px_mm = um_per_small_px / 1000.0
    e = relative_modulus(porosity_pct)
    e[~cortex] = 0
    geo, _ = _moments(cortex, None, px_mm)
    wtd, (xs, ys, dx, dy) = _moments(cortex, e, px_mm)

    # Distancia máxima a la fibra más alejada → módulo resistente (section modulus) Z = I / c
    r = np.sqrt(dx ** 2 + dy ** 2)
    out = {
        "geometric": geo,
        "porosity_weighted": wtd,
        "stiffness_loss_pct": {
            "bending_Imax": 100 * (1 - wtd["Imax_mm4"] / geo["Imax_mm4"]),
            "bending_Imin": 100 * (1 - wtd["Imin_mm4"] / geo["Imin_mm4"]),
            "torsion_J": 100 * (1 - wtd["J_mm4"] / geo["J_mm4"]),
        },
        "polar_section_modulus_Zp_mm3": geo["J_mm4"] / r.max(),
        "model": "Schaffler & Burr 1988, E/E0=(1-P)^10.92; teoría de vigas (Navier)",
    }

    # Índice de deformación por flexión: peor dirección para cada píxel
    def worst_case(mom):
        Ixx, Iyy, Ixy = mom["Ixx_mm4"], mom["Iyy_mm4"], mom["Ixy_mm4"]
        worst = np.zeros(len(xs))
        z_min, z_dir = np.inf, 0.0
        for k in range(n_dirs):
            t = math.pi * k / n_dirs
            d = -dx * math.sin(t) + dy * math.cos(t)  # distancia al eje neutro de dirección t
            I_t = Ixx * math.cos(t) ** 2 + Iyy * math.sin(t) ** 2 - 2 * Ixy * math.sin(t) * math.cos(t)
            worst = np.maximum(worst, np.abs(d) / max(I_t, 1e-12))
            z = I_t / np.abs(d).max()
            if z < z_min:
                z_min, z_dir = z, math.degrees(t)
        return worst, z_min, z_dir

    worst, zw, zdir = worst_case(wtd)
    _, zg, _ = worst_case(geo)
    out["Z_min_geometric_mm3"] = zg
    out["Z_min_porosity_weighted_mm3"] = zw
    out["weakest_bending_axis_deg"] = zdir
    strain = np.full(cortex.shape, np.nan, np.float32)
    strain[ys, xs] = worst / worst.max()
    i = int(np.argmax(worst))
    out["max_bending_strain_px_small"] = [int(xs[i]), int(ys[i])]
    e_map = np.where(cortex, e, np.nan).astype(np.float32)
    return out, e_map, strain
