"""Histomorfometría cortical a partir de canales detectados y máscaras de tejido.

Nomenclatura según Dempster et al. (2013), "Standardized nomenclature, symbols, and units for bone
histomorphometry", J Bone Miner Res 28(1):2-17.

Lo que se mide (y lo que NO):
- N.Ca/Ct.Ar  densidad de canales de Havers por mm² de corteza. Equivale aproximadamente a la densidad
              de osteonas intactas (cada osteona intacta tiene un canal). NO es la OPD completa
              (osteon population density) de la literatura forense, que suma además fragmentos de osteona,
              y el modelo no los detecta.
- Ca.Ar, Ca.Dm  área y diámetro equivalente de cada canal (µm², µm).
- Ca.Ar/Ct.Ar  porosidad de canales de Havers (%). Es una cota inferior de la porosidad cortical
              total: no incluye canales de Volkmann, lagunas de osteocitos ni grandes cavidades de reabsorción.
- Gradiente radial: las mismas medidas en tercios endóstico / medio / periosteal.
- Patrón espacial: índice de Clark-Evans R (1 = aleatorio, >1 = regular, <1 = agrupado).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .tissue import TissueMasks

ZONES = ["endostica", "media", "periosteal"]


def radial_position(m: TissueMasks) -> np.ndarray:
    """Profundidad relativa en la corteza: 0 = borde endóstico (médula), 1 = borde periosteal."""
    total = m.total.astype(np.uint8)
    d_out = cv2.distanceTransform(total, cv2.DIST_L2, 5)
    if m.marrow.any():
        d_in = cv2.distanceTransform((~m.marrow).astype(np.uint8), cv2.DIST_L2, 5)
        rel = d_in / np.maximum(d_in + d_out, 1e-6)
    else:
        rel = 1 - d_out / max(d_out.max(), 1e-6)
    return np.where(m.cortex, rel, np.nan).astype(np.float32)


def sector_index(m: TissueMasks, n_sectors: int = 8) -> tuple[np.ndarray, tuple[float, float]]:
    ys, xs = np.nonzero(m.total)
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.mgrid[0:m.total.shape[0], 0:m.total.shape[1]]
    ang = (np.degrees(np.arctan2(-(yy - cy), xx - cx)) + 360) % 360  # 0° = derecha, antihorario
    return (ang // (360 / n_sectors)).astype(np.int8), (cx / m.scale, cy / m.scale)


def build_canal_table(det_boxes, det_scores, shape_df: pd.DataFrame, m: TissueMasks, um_per_px: float,
                      rel_map: np.ndarray, sector_map: np.ndarray) -> pd.DataFrame:
    cx = (det_boxes[:, 0] + det_boxes[:, 2]) / 2
    cy = (det_boxes[:, 1] + det_boxes[:, 3]) / 2
    um2 = um_per_px ** 2
    df = pd.DataFrame({
        "x_px": cx, "y_px": cy,
        "x_um": cx * um_per_px, "y_um": cy * um_per_px,
        "conf": det_scores,
        "area_um2": shape_df["area_px"].to_numpy() * um2,
        "major_um": shape_df["major_px"].to_numpy() * um_per_px,
        "minor_um": shape_df["minor_px"].to_numpy() * um_per_px,
        "orientation_deg": shape_df["orientation_deg"].to_numpy(),
        "solidity": shape_df["solidity"].to_numpy(),
        "method": shape_df["method"].to_numpy(),
    })
    df["diam_eq_um"] = 2 * np.sqrt(df["area_um2"] / math.pi)
    df["aspect"] = df["major_um"] / df["minor_um"].clip(lower=1e-6)
    df["circularity"] = 4 * math.pi * shape_df["area_px"].to_numpy() / np.maximum(shape_df["perimeter_px"].to_numpy() ** 2, 1e-6)
    df.insert(0, "id", np.arange(len(df)))
    return assign_regions(df, m, rel_map, sector_map)


def assign_regions(df: pd.DataFrame, m: TissueMasks, rel_map: np.ndarray, sector_map: np.ndarray) -> pd.DataFrame:
    """(Re)asigna a cada canal: dentro/fuera de la corteza, profundidad radial, zona y sector."""
    cx, cy = df["x_px"].to_numpy(), df["y_px"].to_numpy()
    df["in_cortex"] = m.lookup(m.cortex, cx, cy)
    rel = m.lookup(rel_map, cx, cy)
    df["radial_pos"] = rel
    df["zone"] = pd.cut(rel, [-0.01, 1 / 3, 2 / 3, 1.01], labels=ZONES)
    df["sector"] = m.lookup(sector_map, cx, cy)
    return df


def clark_evans(x_um: np.ndarray, y_um: np.ndarray, area_um2: float) -> dict:
    if len(x_um) < 3:
        return dict(nn_mean_um=np.nan, clark_evans_R=np.nan)
    pts = np.column_stack([x_um, y_um])
    d, _ = cKDTree(pts).query(pts, k=2)
    nn = d[:, 1]
    lam = len(pts) / area_um2
    expected = 0.5 / math.sqrt(lam)
    return dict(nn_mean_um=float(nn.mean()), nn_median_um=float(np.median(nn)), clark_evans_R=float(nn.mean() / expected))


def summarize(df: pd.DataFrame, m: TissueMasks, um_per_px: float, rel_map: np.ndarray,
              sector_map: np.ndarray, n_sectors: int = 8) -> dict:
    um2_per_px_small = (um_per_px / m.scale) ** 2
    ct_um2 = float(m.cortex.sum()) * um2_per_px_small
    ma_um2 = float(m.marrow.sum()) * um2_per_px_small
    c = df[df["in_cortex"]]
    out = {
        "Tt.Ar_mm2": (ct_um2 + ma_um2) / 1e6,
        "Ct.Ar_mm2": ct_um2 / 1e6,
        "Ma.Ar_mm2": ma_um2 / 1e6,
        "Ct.Ar/Tt.Ar_pct": 100 * ct_um2 / max(ct_um2 + ma_um2, 1),
        "marrow_partly_unimaged": bool(m.marrow_has_no_image),
        "N.Ca": int(len(c)),
        "N.Ca_excluded_outside_cortex": int((~df["in_cortex"]).sum()),
        "N.Ca/Ct.Ar_per_mm2": len(c) / (ct_um2 / 1e6),
        "Ca.Ar_mean_um2": float(c["area_um2"].mean()),
        "Ca.Ar_median_um2": float(c["area_um2"].median()),
        "Ca.Dm_mean_um": float(c["diam_eq_um"].mean()),
        "Ca.Dm_median_um": float(c["diam_eq_um"].median()),
        "Ca.Dm_p90_um": float(c["diam_eq_um"].quantile(0.9)),
        "Ca.Ar/Ct.Ar_pct": 100 * float(c["area_um2"].sum()) / ct_um2,
        "aspect_median": float(c["aspect"].median()),
        "contour_method_sam_pct": 100 * float((c["method"] == "sam").mean()),
    }
    out.update(clark_evans(c["x_um"].to_numpy(), c["y_um"].to_numpy(), ct_um2))

    zones = {}
    for i, z in enumerate(ZONES):
        lo, hi = i / 3, (i + 1) / 3
        zmask = m.cortex & (rel_map >= lo) & (rel_map <= hi if i == 2 else rel_map < hi)
        zar = float(zmask.sum()) * um2_per_px_small
        cz = c[c["zone"] == z]
        zones[z] = {
            "Ct.Ar_mm2": zar / 1e6,
            "N.Ca/Ct.Ar_per_mm2": len(cz) / max(zar / 1e6, 1e-9),
            "Ca.Dm_mean_um": float(cz["diam_eq_um"].mean()) if len(cz) else None,
            "Ca.Ar/Ct.Ar_pct": 100 * float(cz["area_um2"].sum()) / max(zar, 1e-9),
        }
    out["zones"] = zones

    sectors = []
    for s in range(n_sectors):
        smask = m.cortex & (sector_map == s)
        sar = float(smask.sum()) * um2_per_px_small
        cs = c[c["sector"] == s]
        sectors.append({
            "sector": s, "angle_from_deg": s * 360 / n_sectors, "angle_to_deg": (s + 1) * 360 / n_sectors,
            "Ct.Ar_mm2": sar / 1e6,
            "N.Ca/Ct.Ar_per_mm2": len(cs) / max(sar / 1e6, 1e-9),
            "Ca.Ar/Ct.Ar_pct": 100 * float(cs["area_um2"].sum()) / max(sar, 1e-9),
            "Ca.Dm_mean_um": float(cs["diam_eq_um"].mean()) if len(cs) else None,
        })
    out["sectors"] = sectors
    return out


def density_maps(df: pd.DataFrame, m: TissueMasks, um_per_px: float, sigma_um: float = 500.0):
    """Mapas locales (rejilla reducida): densidad de canales (/mm²) y porosidad de canales (%)."""
    c = df[df["in_cortex"]]
    hs, ws = m.cortex.shape
    um_small = um_per_px / m.scale
    xi = np.clip((c["x_px"].to_numpy() * m.scale).astype(int), 0, ws - 1)
    yi = np.clip((c["y_px"].to_numpy() * m.scale).astype(int), 0, hs - 1)
    cnt = np.zeros((hs, ws), np.float32)
    area = np.zeros((hs, ws), np.float32)
    np.add.at(cnt, (yi, xi), 1.0)
    np.add.at(area, (yi, xi), c["area_um2"].to_numpy().astype(np.float32))
    sig = sigma_um / um_small
    cort = cv2.GaussianBlur(m.cortex.astype(np.float32), (0, 0), sig)
    cort_um2 = np.maximum(cort * um_small ** 2, 1e-6)
    dens = cv2.GaussianBlur(cnt, (0, 0), sig) / cort_um2 * 1e6
    poro = 100 * cv2.GaussianBlur(area, (0, 0), sig) / cort_um2
    valid = m.cortex & (cort > 0.2)
    dens[~valid] = np.nan
    poro[~valid] = np.nan
    return dens, poro
