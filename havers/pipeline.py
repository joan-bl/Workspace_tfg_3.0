"""Proceso completo para una muestra: detección → tejido → contornos → medidas → archivos de salida.

Uso:  .venv\\Scripts\\python.exe -m havers.pipeline AH1 AH2 ...   (sin argumentos: todas)
Salida en outputs/<muestra>/:
  canals.csv      una fila por canal (posición, tamaño en µm, forma, zona, método de contorno)
  contours.json   contornos de cada canal (para el visor)
  summary.json    medidas de la muestra (globales, por zona radial y por sector)
  maps.npz        máscaras y mapas a escala 1/8 (corteza, médula, profundidad, densidad, porosidad)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import config, contours, detect, mechanics, morphometry, tissue


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


def _log(msg):
    print(msg, flush=True)


def analyze(image_path: Path, out_dir: Path, models: dict | None = None,
            conf: float = config.CONF_DEFAULT, um_per_px: float = config.UM_PER_PX, log=_log) -> dict:
    t0 = time.time()
    models = models or {}
    yolo = models.get("yolo") or detect.load_model()
    sam = models.get("sam") or contours.load_sam()
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"[{image_path.stem}] cargando imagen")
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(image_path)
    h, w = img.shape[:2]

    log(f"[{image_path.stem}] detectando canales (trozos solapados)")
    has_img = cv2.resize((img.max(axis=2) > 12).astype(np.uint8), (w // 16, h // 16)) > 0
    det = detect.detect_canals(img, yolo, valid_mask=has_img)
    det = det.filter(det.scores >= conf)

    log(f"[{image_path.stem}] contorno de {len(det)} canales con SAM")
    shapes = contours.segment_canals(img, det.boxes, sam)
    cont = {i: (c.tolist() if c is not None else None) for i, c in enumerate(shapes["contour"])}
    (out_dir / "contours.json").write_text(json.dumps(cont))

    # Tabla base (sin asignación de regiones todavía)
    blank = tissue.TissueMasks(1 / 8, *(np.zeros((h // 8 + 1, w // 8 + 1), bool) for _ in range(4)), False)
    zeros = np.zeros_like(blank.cortex, np.float32)
    df = morphometry.build_canal_table(det.boxes, det.scores, shapes, blank, um_per_px, zeros, zeros.astype(np.int8))
    summary = finalize(img, df, out_dir, image_path.stem, um_per_px, conf, log)
    summary["processing_s"] = round(time.time() - t0, 1)
    _write_summary(out_dir, summary)
    log(f"[{image_path.stem}] listo en {summary['processing_s']} s")
    return summary


def _write_summary(out_dir: Path, summary: dict):
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_jsonable),
                                          encoding="utf-8")


def finalize(img: np.ndarray, df, out_dir: Path, sample: str, um_per_px: float, conf: float, log=_log,
             cortex_override: np.ndarray | None = None) -> dict:
    """Máscaras de tejido + medidas + mapas + mecánica, a partir de la tabla de canales ya detectados."""
    h, w = img.shape[:2]
    log(f"[{sample}] segmentando hueso cortical y médula")
    m = tissue.segment_tissue(img, um_per_px=um_per_px, canal_xy=(df["x_px"].to_numpy(), df["y_px"].to_numpy()))
    if cortex_override is not None:  # corrección manual desde la app
        m.cortex = cortex_override & ~m.no_image
        m.marrow &= ~m.cortex
        m.total = m.cortex | m.marrow
    log(f"[{sample}] calculando medidas")
    rel = morphometry.radial_position(m)
    sect, center = morphometry.sector_index(m)
    df = morphometry.assign_regions(df, m, rel, sect)
    summary = morphometry.summarize(df, m, um_per_px, rel, sect)
    dens, poro = morphometry.density_maps(df, m, um_per_px)
    pores = m.pores if m.pores is not None else np.zeros_like(m.cortex)
    summary.update({
        "sample": sample, "image_px": [w, h], "um_per_px": um_per_px, "conf_threshold": conf,
        "center_px": list(center), "mask_scale": m.scale,
        "macroporosity_color_pct_EXPERIMENTAL": 100 * float(pores.sum()) / max(float(m.cortex.sum()), 1),
    })
    df.to_csv(out_dir / "canals.csv", index=False)
    _write_summary(out_dir, summary)
    np.savez_compressed(out_dir / "maps.npz", cortex=m.cortex, marrow=m.marrow, no_image=m.no_image,
                        pores=pores, radial=rel, sector=sect, density=dens, porosity=poro)
    add_mechanics(out_dir)
    return json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))


def recompute(sample: str, um_per_px: float = config.UM_PER_PX, cortex_override=None, log=_log) -> dict:
    """Rehace tejido, medidas y mecánica sin repetir detección ni SAM (usa canals.csv existente)."""
    import pandas as pd
    out_dir = config.OUTPUTS_DIR / sample
    img = cv2.imread(str(config.MOSAICS_DIR / f"{sample}.jpg"), cv2.IMREAD_COLOR)
    df = pd.read_csv(out_dir / "canals.csv")
    old = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    ov_path = out_dir / "cortex_override.png"
    if cortex_override is None and ov_path.exists():  # corrección manual guardada desde la app
        cortex_override = cv2.imread(str(ov_path), cv2.IMREAD_GRAYSCALE) > 127
    if um_per_px != old["um_per_px"]:  # reescalar medidas físicas
        k = um_per_px / old["um_per_px"]
        for c in ["x_um", "y_um", "major_um", "minor_um", "diam_eq_um"]:
            df[c] *= k
        df["area_um2"] *= k * k
    s = finalize(img, df, out_dir, sample, um_per_px, old["conf_threshold"], log, cortex_override)
    s["processing_s"] = old.get("processing_s")
    _write_summary(out_dir, s)
    return s


def add_mechanics(out_dir: Path) -> dict:
    """Análisis mecánico de la sección a partir de maps.npz; lo añade a summary.json y maps.npz."""
    maps = dict(np.load(out_dir / "maps.npz"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    um_small = summary["um_per_px"] / summary["mask_scale"]
    mech, e_map, strain = mechanics.section_analysis(maps["cortex"], maps["porosity"], um_small)
    summary["mechanics"] = mech
    maps.update(rel_modulus=e_map, bending_strain=strain)
    np.savez_compressed(out_dir / "maps.npz", **maps)
    _write_summary(out_dir, summary)
    return mech


def main(names: list[str]):
    names = names or sorted(p.stem for p in config.MOSAICS_DIR.glob("*.jpg"))
    models = {"yolo": detect.load_model(), "sam": contours.load_sam()}
    for n in names:
        analyze(config.MOSAICS_DIR / f"{n}.jpg", config.OUTPUTS_DIR / n, models)


if __name__ == "__main__":
    main(sys.argv[1:])
