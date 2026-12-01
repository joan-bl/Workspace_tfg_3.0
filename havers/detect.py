"""Detección de canales de Havers en mosaicos completos con trozos solapados.

Diferencias con la 2.0:
- La 2.0 partía la imagen en 15×10 trozos SIN solape: un canal en un borde se perdía o se contaba dos veces,
  y los píxeles sobrantes de la división entera no se analizaban.
- Aquí los trozos se solapan TILE_OVERLAP_PX. Cada caja que toca un borde interior de su trozo se descarta,
  porque ese canal aparece entero en el trozo vecino. Después, un NMS global elimina los duplicados.
- No se redimensiona la imagen: se trabaja a resolución nativa, así la escala en µm es exacta.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torchvision

from . import config


@dataclass
class Detections:
    boxes: np.ndarray   # (N, 4) xyxy en píxeles de la imagen completa
    scores: np.ndarray  # (N,)

    def __len__(self):
        return len(self.scores)

    def filter(self, mask: np.ndarray) -> "Detections":
        return Detections(self.boxes[mask], self.scores[mask])


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    s = list(range(0, length - tile + 1, stride))
    if s[-1] + tile < length:
        s.append(length - tile)
    return s


def tile_grid(h: int, w: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    stride = tile - overlap
    return [(x, y) for y in _starts(h, tile, stride) for x in _starts(w, tile, stride)]


def load_model(path=config.MODEL_PATH):
    from ultralytics import YOLO
    model = YOLO(str(path))
    return model


def detect_canals(
    image: np.ndarray,
    model,
    tile: int = config.TILE_PX,
    overlap: int = config.TILE_OVERLAP_PX,
    imgsz: int = config.IMGSZ,
    conf: float = config.CONF_MIN,
    nms_iou: float = config.NMS_IOU,
    valid_mask: np.ndarray | None = None,
    batch: int = 16,
    progress=None,
) -> Detections:
    """Detecta canales en una imagen BGR completa.

    valid_mask: máscara booleana opcional (a cualquier escala) de zonas con tejido. Los trozos sin tejido se saltan.
    progress: callback opcional progress(hechos, total).
    """
    h, w = image.shape[:2]
    tiles = tile_grid(h, w, tile, overlap)

    if valid_mask is not None:
        sy, sx = valid_mask.shape[0] / h, valid_mask.shape[1] / w
        keep = []
        for x, y in tiles:
            sub = valid_mask[int(y * sy): int((y + tile) * sy) + 1, int(x * sx): int((x + tile) * sx) + 1]
            if sub.any():
                keep.append((x, y))
        tiles = keep

    edge = 4  # px: una caja a menos de esto de un borde interior se considera cortada
    all_boxes, all_scores = [], []
    for i in range(0, len(tiles), batch):
        chunk = tiles[i: i + batch]
        crops = [image[y: y + tile, x: x + tile] for x, y in chunk]
        results = model.predict(crops, imgsz=imgsz, conf=conf, iou=0.6, verbose=False)
        for (x, y), r in zip(chunk, results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            s = r.boxes.conf.cpu().numpy()
            th, tw = r.orig_shape
            m = np.ones(len(b), bool)
            if x > 0:
                m &= b[:, 0] > edge
            if y > 0:
                m &= b[:, 1] > edge
            if x + tw < w:
                m &= b[:, 2] < tw - edge
            if y + th < h:
                m &= b[:, 3] < th - edge
            b = b[m] + np.array([x, y, x, y], dtype=b.dtype)
            all_boxes.append(b)
            all_scores.append(s[m])
        if progress:
            progress(min(i + batch, len(tiles)), len(tiles))

    if not all_boxes:
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    boxes = np.concatenate(all_boxes).astype(np.float32)
    scores = np.concatenate(all_scores).astype(np.float32)
    keep = torchvision.ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), nms_iou).numpy()
    keep = keep[np.argsort(-scores[keep])]
    return Detections(boxes[keep], scores[keep])
