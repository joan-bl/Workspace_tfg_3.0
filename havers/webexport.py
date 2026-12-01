"""Prepara una muestra analizada para el visor web: outputs/<muestra>/web/

  image.dzi + image_files/   pirámide Deep Zoom (teselas JPEG de 512 px) para OpenSeadragon
  thumb.jpg                  miniatura
  maps/<capa>.png            mapas escalares cuantizados a 8 bits (el rango va en meta.json)
  masks.png                  máscaras a escala 1/8 (R = corteza, G = médula, B = huecos experimentales)
  canals.json                canales en formato compacto (columnas) + contornos
  meta.json                  tamaño, escala, rangos de los mapas

Uso: .venv\\Scripts\\python.exe -m havers.webexport [AH1 ...] [--no-tiles]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config

# Rangos FIJOS para que los colores sean comparables entre muestras
MAP_RANGES = {
    "density": (0.0, 30.0, "canales/mm²"),
    "porosity": (0.0, 15.0, "%"),
    "rel_modulus": (0.0, 1.0, "E/E0"),
    "bending_strain": (0.0, 1.0, "relativo"),
    "radial": (0.0, 1.0, "0 endóstico – 1 periosteal"),
}
TILE = 512


def build_dzi(img: np.ndarray, out: Path, quality: int = 82, log=print):
    h, w = img.shape[:2]
    max_level = math.ceil(math.log2(max(w, h)))
    files = out / "image_files"
    level_img = img
    for level in range(max_level, -1, -1):
        lh, lw = level_img.shape[:2]
        d = files / str(level)
        d.mkdir(parents=True, exist_ok=True)
        for r in range(math.ceil(lh / TILE)):
            for c in range(math.ceil(lw / TILE)):
                tile = level_img[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
                cv2.imwrite(str(d / f"{c}_{r}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if level > 0:
            nw, nh = max(1, math.ceil(lw / 2)), max(1, math.ceil(lh / 2))
            level_img = cv2.resize(level_img, (nw, nh), interpolation=cv2.INTER_AREA)
        if level == max_level - 3:
            log(f"  pirámide: nivel {level} de {max_level}")
    (out / "image.dzi").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" Format="jpg" Overlap="0" TileSize="{TILE}">'
        f'<Size Width="{w}" Height="{h}"/></Image>')
    thumb_w = 480
    cv2.imwrite(str(out / "thumb.jpg"), cv2.resize(img, (thumb_w, int(h * thumb_w / w)), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])


def export_layers(sample: str):
    """Mapas, máscaras, canales y meta (rápido; se repite tras cada corrección de máscara)."""
    src = config.OUTPUTS_DIR / sample
    out = src / "web"
    (out / "maps").mkdir(parents=True, exist_ok=True)
    s = json.loads((src / "summary.json").read_text(encoding="utf-8"))
    mp = np.load(src / "maps.npz")
    w, h = s["image_px"]

    # Mapas escalares a escala 1/16 (los mapas están suavizados con σ = 500 µm: no se pierde nada)
    maps_meta = {}
    for k, (lo, hi, unit) in MAP_RANGES.items():
        a = mp[k].astype(np.float32)
        a = cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA) if k != "radial" else \
            cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(a)
        q = np.zeros(a.shape, np.uint8)
        q[valid] = (1 + np.clip((a[valid] - lo) / (hi - lo), 0, 1) * 254).astype(np.uint8)  # 0 = sin dato
        cv2.imwrite(str(out / "maps" / f"{k}.png"), q)
        maps_meta[k] = {"min": lo, "max": hi, "unit": unit,
                        "p50": float(np.nanmedian(a)) if valid.any() else None,
                        "p95": float(np.nanpercentile(a, 95)) if valid.any() else None}

    masks = np.zeros(mp["cortex"].shape + (3,), np.uint8)
    masks[..., 2] = mp["cortex"] * 255   # R (OpenCV guarda BGR)
    masks[..., 1] = mp["marrow"] * 255   # G
    masks[..., 0] = mp["pores"] * 255 if "pores" in mp else 0  # B
    cv2.imwrite(str(out / "masks.png"), masks)

    df = pd.read_csv(src / "canals.csv")
    cont = json.loads((src / "contours.json").read_text())
    zone_idx = {"endostica": 0, "media": 1, "periosteal": 2}
    poly = []
    for i, x, y in zip(df["id"], df["x_px"], df["y_px"]):
        c = cont.get(str(int(i)))
        if c:
            arr = (np.array(c) - [round(x), round(y)]).astype(int).ravel().tolist()
            poly.append(arr)
        else:
            poly.append(None)
    canals = {
        "x": df["x_px"].round(1).tolist(), "y": df["y_px"].round(1).tolist(),
        "d": df["diam_eq_um"].round(1).tolist(), "area": df["area_um2"].round(0).tolist(),
        "major": df["major_um"].round(1).tolist(), "minor": df["minor_um"].round(1).tolist(),
        "orient": df["orientation_deg"].round(0).tolist(), "circ": df["circularity"].round(3).tolist(),
        "conf": df["conf"].round(3).tolist(), "sam": (df["method"] == "sam").astype(int).tolist(),
        "inC": df["in_cortex"].astype(int).tolist(), "rad": df["radial_pos"].round(3).fillna(-1).tolist(),
        "zone": [zone_idx.get(z, -1) if isinstance(z, str) else -1 for z in df["zone"]],
        "poly": poly,
    }
    (out / "canals.json").write_text(json.dumps(canals, separators=(",", ":")))

    outlines = {}
    for k in ("cortex", "marrow"):
        cs, _ = cv2.findContours(mp[k].astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in cs:
            if cv2.contourArea(c) < 20:
                continue
            c = cv2.approxPolyDP(c, 1.2, True)[:, 0, :].astype(np.float32) / s["mask_scale"]
            polys.append(np.round(c).astype(int).ravel().tolist())
        outlines[k] = polys

    meta = {"sample": sample, "width": w, "height": h, "um_per_px": s["um_per_px"],
            "mask_scale": s["mask_scale"], "map_scale": s["mask_scale"] / 2, "maps": maps_meta,
            "outlines": outlines,
            "has_cortex_override": (src / "cortex_override.png").exists(),
            "scale_confirmed": sample != "AH6"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")


def export_sample(sample: str, tiles: bool = True, log=print):
    out = config.OUTPUTS_DIR / sample / "web"
    out.mkdir(parents=True, exist_ok=True)
    if tiles or not (out / "image.dzi").exists():
        log(f"[{sample}] generando pirámide de zoom")
        img = cv2.imread(str(config.MOSAICS_DIR / f"{sample}.jpg"), cv2.IMREAD_COLOR)
        build_dzi(img, out, log=log)
    log(f"[{sample}] exportando capas")
    export_layers(sample)


def write_index():
    """outputs/index.json: lista de muestras disponibles (también sirve para la demo estática)."""
    items = []
    for d in sorted(config.OUTPUTS_DIR.glob("*/web/meta.json")):
        items.append(d.parent.parent.name)
    (config.OUTPUTS_DIR / "index.json").write_text(json.dumps({"samples": items}))
    return items


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    names = args or sorted(p.name for p in config.OUTPUTS_DIR.glob("AH*"))
    for n in names:
        export_sample(n, tiles="--no-tiles" not in sys.argv)
    print("índice:", write_index())
