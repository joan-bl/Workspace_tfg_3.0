"""Construye la demo estática (sin servidor) en demo/ para el portfolio.

Uso: .venv\\Scripts\\python.exe -m havers.demo [AH2 AH5 AH7]
- La interfaz es la misma que la app local (app/static), en modo demo: sin análisis nuevo ni corrección manual.
- Las teselas del visor van a media resolución (≈3 µm/px) para que cada muestra pese ~10 MB.
  Medidas, contornos y mapas se mantienen a resolución completa.
- La pestaña Comparar incluye todas las muestras analizadas.
Probar en local: .venv\\Scripts\\python.exe -m http.server 8766 --directory demo
"""
from __future__ import annotations

import json
import shutil
import sys

import cv2

from . import config, webexport

DEMO = config.ROOT / "demo"
DEFAULT = ["AH2", "AH5", "AH7"]


def build(samples: list[str], scale: float = 0.5, quality: int = 78):
    if DEMO.exists():
        shutil.rmtree(DEMO)
    static = config.ROOT / "app" / "static"
    shutil.copytree(static, DEMO / "static", ignore=shutil.ignore_patterns("index.html"))
    shutil.copy(static / "index.html", DEMO / "index.html")

    all_samples = sorted(p.parent.parent.name for p in config.OUTPUTS_DIR.glob("*/web/meta.json"))
    data = DEMO / "data"
    for s in all_samples:
        src = config.OUTPUTS_DIR / s / "web"
        dst = data / s / "web"
        dst.mkdir(parents=True)
        for f in ("summary.json", "meta.json", "thumb.jpg"):
            shutil.copy(src / f, dst / f)
        if s not in samples:
            continue
        for f in ("canals.json", "masks.png"):
            shutil.copy(src / f, dst / f)
        shutil.copytree(src / "maps", dst / "maps")
        img = cv2.imread(str(config.MOSAICS_DIR / f"{s}.jpg"), cv2.IMREAD_COLOR)
        small = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        del img
        webexport.build_dzi(small, dst, quality=quality, log=lambda *_: None)
        meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
        meta["dzi_scale"] = small.shape[1] / meta["width"]
        (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 1e6
        print(f"{s}: {size:.1f} MB")
    (data / "index.json").write_text(json.dumps({"samples": samples, "compare": all_samples}))
    total = sum(f.stat().st_size for f in DEMO.rglob("*") if f.is_file()) / 1e6
    n = sum(1 for f in DEMO.rglob("*") if f.is_file())
    print(f"demo/: {total:.1f} MB en {n} archivos")


if __name__ == "__main__":
    build(sys.argv[1:] or DEFAULT)
