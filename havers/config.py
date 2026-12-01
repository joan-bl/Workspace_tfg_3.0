"""Rutas y constantes del proyecto Havers Analysis 3.0."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MOSAICS_DIR = DATA_DIR / "mosaics"          # mosaicos a resolución nativa (AH1.jpg ... AH7.jpg)
OUTPUTS_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "models" / "weights.pt"  # YOLO11s entrenado en Roboflow (no se reentrena)

# Calibración espacial.
# Fuente: metadatos ImageJ de "AH1 Mosaic.tif" (unit=micron, XResolution=0.660008 px/µm).
# Se asume la misma escala para todos los mosaicos AH (mismo equipo y aumento); ver CAMBIOS.md.
PX_PER_UM = 0.660008
UM_PER_PX = 1.0 / PX_PER_UM                  # ≈ 1.515 µm/px

# Parámetros de detección.
# El modelo se entrenó con trozos de ~990×1400 px nativos estirados a 640×640
# (≈1.55–2.2 px nativos por px de entrada). Un trozo de 1200 px a imgsz=640 (1.875) queda en medio.
TILE_PX = 1200
TILE_OVERLAP_PX = 256     # > tamaño del canal más grande esperado: todo canal cabe entero en algún trozo
IMGSZ = 640
CONF_MIN = 0.25           # umbral mínimo guardado (se puede filtrar después)
CONF_DEFAULT = 0.40       # umbral usado por la app 2.0, por defecto para el análisis
NMS_IOU = 0.5
