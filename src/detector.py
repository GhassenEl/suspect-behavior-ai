"""Détection personnes — YOLOv11 via Ultralytics (PyTorch)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

BBox = Tuple[int, int, int, int]


class YoloPersonDetector:
    def __init__(self, weights: str = "yolo11n.pt", conf: float = 0.35, iou: float = 0.45, person_id: int = 0):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise SystemExit(
                "Installez ultralytics + torch : pip install -r requirements.txt\n"
                "Ou lancez : python src/main.py demo --no-yolo"
            ) from e
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.person_id = person_id
        self.backend = "ultralytics-yolo11 + pytorch"

    def detect(self, frame_bgr: np.ndarray) -> List[dict]:
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            classes=[self.person_id],
            verbose=False,
        )
        out: List[dict] = []
        if not results:
            return out
        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return out
        boxes = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        for box, conf in zip(boxes, confs):
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            out.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "conf": float(conf),
                    "cx": cx,
                    "cy": cy,
                }
            )
        return out
