"""Segmentación del corte: hueso cortical, cavidad medular, fondo y zonas sin imagen.

Procesamiento de imagen clásico (sin IA) a escala reducida:
1. Zonas sin imagen: el relleno negro del mosaico.
2. Tejido: píxeles más oscuros que el fondo (umbral de Otsu sobre la luminosidad L*).
3. Limpieza morfológica y componente conexa mayor = sección del hueso.
4. Agujero interior mayor = cavidad medular. Los agujeros menores (poros grandes, cavidades de reabsorción)
   pertenecen a la corteza.

Resultado en términos histomorfométricos estándar (Dempster et al., 2013, ASBMR):
  Tt.Ar  área total dentro del periostio
  Ma.Ar  área de la cavidad medular
  Ct.Ar  área cortical = Tt.Ar − Ma.Ar
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TissueMasks:
    scale: float              # factor de reducción respecto a la imagen nativa (p. ej. 1/8)
    no_image: np.ndarray      # bool, relleno negro del mosaico
    cortex: np.ndarray        # bool, hueso cortical (incluye poros internos)
    marrow: np.ndarray        # bool, cavidad medular
    total: np.ndarray         # bool, cortex | marrow (dentro del periostio)
    marrow_has_no_image: bool # True si parte de la cavidad no se fotografió (no afecta a Ct.Ar)
    pores: np.ndarray | None = None  # bool, huecos por color dentro de la corteza (EXPERIMENTAL)

    def lookup(self, mask: np.ndarray, x_px: np.ndarray, y_px: np.ndarray) -> np.ndarray:
        """Consulta la máscara en coordenadas de la imagen nativa."""
        xi = np.clip((x_px * self.scale).astype(int), 0, mask.shape[1] - 1)
        yi = np.clip((y_px * self.scale).astype(int), 0, mask.shape[0] - 1)
        return mask[yi, xi]

    def area_px(self, mask: np.ndarray) -> float:
        """Área en píxeles nativos."""
        return float(mask.sum()) / (self.scale ** 2)


def _disk(r: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def canal_density(shape_small, scale, um_per_px, x_px, y_px, sigma_um=300.0) -> np.ndarray:
    """Densidad local de canales (canales/mm²) en la rejilla reducida, por suavizado gaussiano."""
    hs, ws = shape_small
    counts = np.zeros((hs, ws), np.float32)
    xi = np.clip((np.asarray(x_px) * scale).astype(int), 0, ws - 1)
    yi = np.clip((np.asarray(y_px) * scale).astype(int), 0, hs - 1)
    np.add.at(counts, (yi, xi), 1.0)
    um_small = um_per_px / scale
    dens = cv2.GaussianBlur(counts, (0, 0), sigma_um / um_small)
    return dens / ((um_small ** 2) / 1e6)


def segment_tissue(image: np.ndarray, scale: float = 1 / 8, um_per_px: float = 1.515,
                   canal_xy: tuple[np.ndarray, np.ndarray] | None = None,
                   min_density_mm2: float = 2.0) -> TissueMasks:
    """canal_xy: centros de canales detectados (px nativos). Si se da, la corteza se limita a la zona
    donde hay canales de Havers (que solo existen en hueso cortical). Así se excluyen el fondo y el
    relleno de la cavidad medular aunque tengan el mismo color que el hueso."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    um_small = um_per_px / scale  # µm por píxel de la imagen reducida

    def r_um(um):  # radio en píxeles reducidos para una distancia en µm
        return max(1, int(round(um / um_small)))

    # 1. Relleno negro (sin imagen)
    no_image = small.max(axis=2) < 12
    no_image = cv2.morphologyEx(no_image.astype(np.uint8), cv2.MORPH_OPEN, _disk(2)).astype(bool)

    # 2. Tejido = más saturado que el fondo. El hueso teñido es naranja intenso y la resina, beige grisáceo.
    #    (El brillo no sirve: hay zonas de hueso tan claras como el fondo.)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    chroma = cv2.GaussianBlur(chroma, (0, 0), 1.5)
    vals = chroma[~no_image]
    lo, hi = np.percentile(vals, [0.5, 99.5])
    c8 = (np.clip((chroma - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    thr, _ = cv2.threshold(c8[~no_image].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tissue = (c8 > thr) & ~no_image

    if canal_xy is not None and len(canal_xy[0]) > 0:
        dens = canal_density(tissue.shape, scale, um_per_px, canal_xy[0], canal_xy[1])
        region = (dens > min_density_mm2).astype(np.uint8)
        region = cv2.dilate(region, _disk(r_um(250)))  # margen para la capa externa sin osteonas
        tissue &= region.astype(bool)

    # 3. Limpieza: quitar motas (burbujas, restos) y unir el tejido a través de canales y grietas finas
    t = tissue.astype(np.uint8)
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, _disk(r_um(40)))
    t = cv2.morphologyEx(t, cv2.MORPH_CLOSE, _disk(r_um(150)))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(t, connectivity=8)
    if n <= 1:
        raise ValueError("No se ha encontrado tejido en la imagen")
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    section = lab_cc == biggest

    # 4. Agujeros interiores: el mayor es la cavidad medular, el resto se integra en la corteza
    holes = (~section).astype(np.uint8)
    n, lab_h, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    border_labels = set(np.unique(np.concatenate([lab_h[0], lab_h[-1], lab_h[:, 0], lab_h[:, -1]])))
    inner = [i for i in range(1, n) if i not in border_labels]
    marrow = np.zeros_like(section)
    cortex = section.copy()
    if inner:
        areas = {i: stats[i, cv2.CC_STAT_AREA] for i in inner}
        big = max(areas, key=areas.get)
        # Solo es cavidad medular si es grande (>3 % de la sección); si no, es un poro
        if areas[big] > 0.03 * section.sum():
            marrow = lab_h == big
        for i in inner:
            if i != big or not marrow.any():
                cortex |= lab_h == i
    # Suavizar el borde endóstico ligeramente
    marrow = cv2.morphologyEx(marrow.astype(np.uint8), cv2.MORPH_OPEN, _disk(r_um(100))).astype(bool)
    cortex &= ~marrow & ~no_image

    # 5. Huecos por color dentro de la corteza (resina/fondo visible = poro o fuera del hueso)
    Lc = lab[..., 0]
    chroma_raw = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    c_med, L_med = np.median(chroma_raw[cortex]), np.median(Lc[cortex])
    pores = cortex & ((chroma_raw < 0.55 * c_med) | (Lc > L_med + 35))
    pores = cv2.morphologyEx(pores.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)).astype(bool)

    # 6. Recorte del borde periosteal: los huecos pegados al exterior en una franja de 400 µm son fondo
    #    que la limpieza morfológica había unido al hueso.
    outside = ~(cortex | marrow)
    d_out = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 5)
    rim = cortex & (d_out < 400 / um_small)
    cand = (pores & rim) | outside
    n, lab_c = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    out_labels = np.unique(lab_c[outside])
    bg = np.isin(lab_c, out_labels[out_labels > 0]) & cortex
    cortex &= ~bg
    # 7. Suavizado: quitar flecos finos del borde y quedarse con la pieza principal
    cortex = cv2.morphologyEx(cortex.astype(np.uint8), cv2.MORPH_OPEN, _disk(r_um(80)))
    n, lab_c, stats, _ = cv2.connectedComponentsWithStats(cortex, connectivity=8)
    if n > 1:
        keep = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
        big_area = stats[keep[0], cv2.CC_STAT_AREA]
        cortex = np.isin(lab_c, [k for k in keep if stats[k, cv2.CC_STAT_AREA] > 0.02 * big_area])
    cortex = cortex.astype(bool)
    pores &= cortex
    total = cortex | marrow
    return TissueMasks(scale, no_image, cortex, marrow, total, bool((marrow & no_image).any()), pores)


def overlay(image_small: np.ndarray, m: TissueMasks) -> np.ndarray:
    """Imagen de control: corteza en verde, médula en azul, sin imagen en rojo."""
    out = image_small.copy()
    for mask, color in [(m.cortex, (60, 200, 60)), (m.marrow, (220, 120, 40)), (m.no_image, (40, 40, 220))]:
        out[mask] = (0.55 * out[mask] + 0.45 * np.array(color)).astype(np.uint8)
    for mask in (m.cortex, m.marrow):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (255, 255, 255), 2)
    return out
