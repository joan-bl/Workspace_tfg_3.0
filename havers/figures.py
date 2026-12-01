"""Figura resumen por muestra (PNG) en outputs/figures/.

Uso: .venv\\Scripts\\python.exe -m havers.figures [AH1 AH2 ...]
"""
from __future__ import annotations

import json
import sys

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config  # noqa: E402


def sample_figure(sample: str):
    out = config.OUTPUTS_DIR / sample
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    mp = np.load(out / "maps.npz")
    df = pd.read_csv(out / "canals.csv")
    cont = json.loads((out / "contours.json").read_text())
    img = cv2.imread(str(config.MOSAICS_DIR / f"{sample}.jpg"))
    hs, ws = mp["cortex"].shape
    small = cv2.cvtColor(cv2.resize(img, (ws, hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    # Recorte de detalle: zona de corteza media con más canales alrededor
    from scipy.spatial import cKDTree
    c = df[df.in_cortex]
    mid = c[(c.radial_pos > 0.4) & (c.radial_pos < 0.7)]
    mid = mid if len(mid) else c
    n_near = cKDTree(c[["x_px", "y_px"]].to_numpy()).query_ball_point(mid[["x_px", "y_px"]].to_numpy(), 600, return_length=True)
    pick = mid.iloc[int(np.argmax(n_near))]
    S = 1400
    x0 = int(np.clip(pick.x_px - S / 2, 0, img.shape[1] - S))
    y0 = int(np.clip(pick.y_px - S / 2, 0, img.shape[0] - S))
    crop = img[y0:y0 + S, x0:x0 + S].copy()
    for _, r in df[(df.x_px > x0) & (df.x_px < x0 + S) & (df.y_px > y0) & (df.y_px < y0 + S)].iterrows():
        pts = cont.get(str(int(r.id)))
        col = (255, 230, 0) if r.in_cortex else (0, 0, 255)
        if pts:
            cv2.polylines(crop, [np.array(pts, np.int32) - [x0, y0]], True, col, 3)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(2, 3, figsize=(18, 12), facecolor="white")
    ax = ax.ravel()
    ov = small.copy()
    ov[mp["cortex"]] = (0.6 * ov[mp["cortex"]] + 0.4 * np.array([70, 190, 90])).astype(np.uint8)
    ov[mp["marrow"]] = (0.6 * ov[mp["marrow"]] + 0.4 * np.array([70, 120, 220])).astype(np.uint8)
    ax[0].imshow(ov)
    ax[0].add_patch(plt.Rectangle((x0 * mp["cortex"].shape[1] / img.shape[1], y0 * hs / img.shape[0]),
                                  S * ws / img.shape[1], S * hs / img.shape[0], fill=False, ec="w", lw=2))
    ax[0].set_title(f"{sample} · corteza (verde) y médula (azul)")
    ax[1].imshow(crop)
    ax[1].set_title(f"Detalle {S * s['um_per_px'] / 1000:.1f} mm · contornos de canales")
    for i, (k, cm, t) in enumerate([("density", "viridis", "Densidad de canales (n/mm²)"),
                                    ("porosity", "magma", "Porosidad de canales (%)"),
                                    ("rel_modulus", "RdYlGn", "Rigidez relativa E/E0 (Schaffler & Burr)"),
                                    ("bending_strain", "inferno", "Deformación por flexión, peor dirección (0–1)")]):
        a = ax[2 + i]
        a.imshow(small)
        im = a.imshow(mp[k], cmap=cm, alpha=0.85)
        plt.colorbar(im, ax=a, fraction=0.04)
        a.set_title(t)
        if k == "bending_strain":
            px, py = s["mechanics"]["max_bending_strain_px_small"]
            a.plot(px, py, "c*", ms=18, mec="k")
    for a in ax:
        a.axis("off")
    m = s["mechanics"]
    txt = (f"Ct.Ar {s['Ct.Ar_mm2']:.0f} mm²   Ct.Ar/Tt.Ar {s['Ct.Ar/Tt.Ar_pct']:.0f}%   "
           f"N.Ca {s['N.Ca']}   densidad {s['N.Ca/Ct.Ar_per_mm2']:.1f}/mm²   "
           f"Ca.Dm {s['Ca.Dm_median_um']:.0f} µm (mediana)   porosidad canales {s['Ca.Ar/Ct.Ar_pct']:.1f}%   "
           f"Clark-Evans R {s['clark_evans_R']:.2f}   J {m['geometric']['J_mm4']:.0f} mm⁴   "
           f"pérdida de rigidez a torsión por porosidad {m['stiffness_loss_pct']['torsion_J']:.0f}%")
    fig.suptitle(txt, fontsize=11, y=0.02)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    dst = config.OUTPUTS_DIR / "figures"
    dst.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst / f"{sample}.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.name for p in config.OUTPUTS_DIR.glob("AH*"))
    for n in names:
        sample_figure(n)
        print(n, "ok")
