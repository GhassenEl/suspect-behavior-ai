"""Pipeline OpenCV + YOLO + comportements + anomalie TF/PT."""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from anomaly import AnomalyHead
from behavior import BehaviorTracker
from config import Config, DEFAULT


ALERT_COLORS = {
    "LOITERING": (0, 165, 255),
    "RUNNING": (0, 0, 255),
    "ZONE_INTRUSION": (0, 255, 255),
}


class SurveillancePipeline:
    def __init__(self, cfg: Config = DEFAULT, lazy_yolo: bool = False):
        self.cfg = cfg
        self.detector = None
        if not lazy_yolo:
            from detector import YoloPersonDetector

            self.detector = YoloPersonDetector(
                weights=cfg.yolo_weights,
                conf=cfg.conf_threshold,
                iou=cfg.iou_threshold,
                person_id=cfg.person_class_id,
            )
        self.tracker = BehaviorTracker(
            loiter_seconds=cfg.loiter_seconds,
            run_speed_px_s=cfg.run_speed_px_s,
            max_age=cfg.max_track_age,
            zone_xyxy=cfg.zone_xyxy,
        )
        self.anomaly = AnomalyHead(window=cfg.tf_window, use_tf=cfg.use_tf_anomaly)

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, dict]:
        if self.detector is None:
            raise RuntimeError("Detector non initialisé")
        now = time.time()
        dets = self.detector.detect(frame)
        tracks = self.tracker.update(dets, now=now)

        # Feed anomaly head with mean speed of tracks
        speeds = []
        in_zone = 0
        for tr in tracks:
            if len(tr.path) >= 2:
                (x0, y0, t0) = tr.path[-2]
                (x1, y1, t1) = tr.path[-1]
                dt = max(1e-3, t1 - t0)
                sp = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / dt
                speeds.append(sp)
                self.anomaly.update_speed(sp)
            if "ZONE_INTRUSION" in tr.alerts:
                in_zone += 1
        zone_ratio = in_zone / max(1, len(tracks))
        anomaly_score = self.anomaly.score(zone_ratio=zone_ratio)

        vis = frame.copy()
        if self.cfg.draw_zone:
            x1, y1, x2, y2 = self.cfg.zone_xyxy
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 180, 0), 2)
            cv2.putText(
                vis,
                "ZONE SENSIBLE",
                (x1 + 6, y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 180, 0),
                2,
            )

        for tr in tracks:
            x1, y1, x2, y2 = tr.bbox
            color = (80, 220, 100)
            if tr.alerts:
                color = ALERT_COLORS.get(tr.alerts[0], (0, 0, 255))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"ID{tr.track_id}"
            if tr.alerts:
                label += " | " + "+".join(tr.alerts)
            cv2.putText(vis, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            if self.cfg.draw_tracks and len(tr.path) > 1:
                pts = np.array([(p[0], p[1]) for p in tr.path[-30:]], dtype=np.int32)
                cv2.polylines(vis, [pts], False, color, 2)

        summary = self.tracker.summary()
        summary["anomaly_score"] = round(float(anomaly_score), 3)
        summary["anomaly_backend"] = self.anomaly.backend
        summary["detector_backend"] = self.detector.backend
        summary["persons"] = len(tracks)

        # HUD
        hud = (
            f"Persons={summary['persons']}  Suspect={summary['suspect_score']}/100  "
            f"Anomaly={summary['anomaly_score']:.2f} ({summary['anomaly_backend']})"
        )
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 36), (20, 20, 20), -1)
        cv2.putText(vis, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2)
        return vis, summary


def make_synthetic_frame(w: int = 640, h: int = 480, t: float = 0.0, mode: str = "loiter") -> np.ndarray:
    """Génère une scène synthétique (rectangles = 'personnes') pour démo sans caméra."""
    frame = np.full((h, w, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame, (0, int(h * 0.7)), (w, h), (55, 55, 55), -1)

    if mode == "loiter":
        # personne quasi immobile dans la zone
        cx = 320 + int(6 * np.sin(t * 0.5))
        cy = 240 + int(4 * np.cos(t * 0.4))
    elif mode == "run":
        cx = int((t * 180) % (w + 80)) - 40
        cy = 260
    else:  # intrusion
        cx = 200 + int(t * 15)
        cy = 200

    x1, y1 = cx - 25, cy - 55
    x2, y2 = cx + 25, cy + 55
    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 180, 160), -1)
    cv2.circle(frame, (cx, cy - 40), 14, (220, 200, 180), -1)
    return frame
