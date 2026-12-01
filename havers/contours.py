"""Contorno real de cada canal con SAM 2.1 (Segment Anything, Meta) usando la caja de YOLO como pista.

SAM es un modelo de segmentación de uso general ya entrenado: no se reentrena nada.
La 2.0 estimaba el área como la elipse inscrita en la caja (π·w·h/4). Aquí se mide el contorno y se
comprueba su calidad; si no es fiable, se vuelve a la elipse y se marca el canal (columna `method`).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd

from . import config

SAM_PATH = config.ROOT / "models" / "sam2.1_b.pt"


def load_sam(path=SAM_PATH):
    from ultralytics import SAM
    return SAM(str(path))


def _measure(mask: np.ndarray):
    """Medidas de la mayor región conexa de una máscara binaria pequeña."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 4 or len(c) < 5:
        return None
    hull = cv2.convexHull(c)
    solidity = area / max(cv2.contourArea(hull), 1e-6)
    perim = cv2.arcLength(c, True)
    (ex, ey), (d1, d2), ang = cv2.fitEllipse(c)
    major, minor = max(d1, d2), min(d1, d2)
    if d1 < d2:  # orientación del eje mayor en grados, 0 = horizontal
        ang = ang + 90
    return dict(area=area, perimeter=perim, solidity=solidity, major=major, minor=minor,
                orientation=ang % 180, contour=c[:, 0, :])


def segment_canals(image: np.ndarray, boxes: np.ndarray, sam, core: int = 512, margin: int = 96,
                   progress=None) -> pd.DataFrame:
    """Devuelve una fila por caja (mismo orden que `boxes`) con medidas en píxeles nativos."""
    h, w = image.shape[:2]
    n = len(boxes)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    win = (cy // core).astype(int) * 100000 + (cx // core).astype(int)
    rows: list[dict | None] = [None] * n
    keys = np.unique(win)
    for k_i, k in enumerate(keys):
        idx = np.where(win == k)[0]
        wy, wx = divmod(int(k), 100000)
        x0, y0 = max(wx * core - margin, 0), max(wy * core - margin, 0)
        x1, y1 = min((wx + 1) * core + margin, w), min((wy + 1) * core + margin, h)
        # Asegurar que todas las cajas caben en la ventana
        bx = boxes[idx]
        x0, y0 = int(min(x0, bx[:, 0].min())), int(min(y0, bx[:, 1].min()))
        x1, y1 = int(max(x1, bx[:, 2].max())), int(max(y1, bx[:, 3].max()))
        crop = image[y0:y1, x0:x1]
        local = bx - np.array([x0, y0, x0, y0], dtype=bx.dtype)
        res = sam.predict(crop, bboxes=local.tolist(), verbose=False)[0]
        masks = res.masks.data if res.masks is not None else None
        for j, i in enumerate(idx):
            bx1, by1, bx2, by2 = local[j]
            pad = 0.15 * max(bx2 - bx1, by2 - by1)
            ax1, ay1 = int(max(bx1 - pad, 0)), int(max(by1 - pad, 0))
            ax2, ay2 = int(min(bx2 + pad, crop.shape[1])), int(min(by2 + pad, crop.shape[0]))
            m = None
            if masks is not None and j < len(masks):
                sub = masks[j, ay1:ay2, ax1:ax2].cpu().numpy()
                m = _measure(sub)
            bw, bh = float(boxes[i, 2] - boxes[i, 0]), float(boxes[i, 3] - boxes[i, 1])
            ell_area = math.pi * bw * bh / 4
            ok = (m is not None and m["solidity"] >= 0.85 and 0.35 <= m["area"] / ell_area <= 1.3)
            if ok:
                cont = m["contour"] + np.array([x0 + ax1, y0 + ay1])
                rows[i] = dict(area_px=m["area"], perimeter_px=m["perimeter"], major_px=m["major"],
                               minor_px=m["minor"], orientation_deg=m["orientation"],
                               solidity=m["solidity"], method="sam",
                               contour=cv2.approxPolyDP(cont.reshape(-1, 1, 2).astype(np.int32), 1.0, True)[:, 0, :])
            else:
                rows[i] = dict(area_px=ell_area, perimeter_px=math.pi * (3 * (bw + bh) / 2 - math.sqrt((3 * bw + bh) * (bw + 3 * bh) / 4)),
                               major_px=max(bw, bh), minor_px=min(bw, bh),
                               orientation_deg=0.0 if bw >= bh else 90.0, solidity=np.nan,
                               method="ellipse", contour=None)
        if progress:
            progress(k_i + 1, len(keys))
    return pd.DataFrame(rows)
