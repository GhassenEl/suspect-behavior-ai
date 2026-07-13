#!/usr/bin/env python3
"""
SuspectBehavior-AI — détection comportements suspects (vidéosurveillance).

Stack: OpenCV + YOLOv11 (Ultralytics/PyTorch) + TensorFlow/PyTorch anomaly head.

Usages:
  python src/main.py webcam
  python src/main.py video path/to/file.mp4
  python src/main.py demo              # scènes synthétiques (sans YOLO poids si --no-yolo)
  python src/main.py demo --no-yolo    # heuristiques seules (rapide CI)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import Config
from pipeline import SurveillancePipeline, make_synthetic_frame


class FakeDetector:
    """Détection par blob pour la démo synthétique sans YOLO."""

    backend = "synthetic-blob"

    def detect(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 800 or h < 40:
                continue
            out.append(
                {
                    "bbox": (x, y, x + w, y + h),
                    "conf": 0.9,
                    "cx": x + w // 2,
                    "cy": y + h // 2,
                }
            )
        return out


def run_capture(source, cfg: Config, use_yolo: bool = True, max_frames: int = 0):
    pipe = SurveillancePipeline(cfg, lazy_yolo=not use_yolo)
    if not use_yolo:
        pipe.detector = FakeDetector()  # type: ignore
    else:
        from detector import YoloPersonDetector

        pipe.detector = YoloPersonDetector(
            weights=cfg.yolo_weights,
            conf=cfg.conf_threshold,
            iou=cfg.iou_threshold,
            person_id=cfg.person_class_id,
        )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source: {source}")

    frame_i = 0
    print(f"[RUN] source={source} yolo={use_yolo}")
    print(f"      detector={pipe.detector.backend}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vis, summary = pipe.process(frame)
        print(
            f"  f={frame_i:04d} persons={summary['persons']} "
            f"suspect={summary['suspect_score']} anomaly={summary['anomaly_score']} "
            f"alerts={summary['alerts']}"
        )
        cv2.imshow(cfg.window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        frame_i += 1
        if max_frames and frame_i >= max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()


def run_demo(cfg: Config, use_yolo: bool = False, seconds: float = 12.0, mode: str = "loiter", headless: bool = False):
    pipe = SurveillancePipeline(cfg, lazy_yolo=True)
    if not use_yolo:
        pipe.detector = FakeDetector()  # type: ignore
        print("[DEMO] mode synthetique sans YOLO (blob OpenCV)")
    else:
        from detector import YoloPersonDetector

        pipe.detector = YoloPersonDetector(
            weights=cfg.yolo_weights,
            conf=cfg.conf_threshold,
            iou=cfg.iou_threshold,
            person_id=cfg.person_class_id,
        )
        print(f"[DEMO] YOLO backend={pipe.detector.backend}")

    t0 = time.time()
    print(f"[DEMO] mode={mode} duree={seconds}s")

    while time.time() - t0 < seconds:
        t = time.time() - t0
        frame = make_synthetic_frame(t=t, mode=mode)
        if use_yolo:
            noise = np.random.randint(0, 25, frame.shape, dtype=np.uint8)
            frame = cv2.add(frame, noise)

        vis, summary = pipe.process(frame)
        print(
            f"  t={t:5.1f}s persons={summary['persons']} "
            f"suspect={summary['suspect_score']} anomaly={summary['anomaly_score']} "
            f"alerts={summary['alerts']}"
        )
        if not headless:
            cv2.imshow(cfg.window_name, vis)
            if cv2.waitKey(30) & 0xFF in (27, ord("q")):
                break
        else:
            time.sleep(0.02)

    if not headless:
        cv2.destroyAllWindows()
    print("[DEMO] Termine.")


def main():
    ap = argparse.ArgumentParser(description="SuspectBehavior-AI")
    ap.add_argument("command", choices=["webcam", "video", "demo", "info"])
    ap.add_argument("path", nargs="?", help="Chemin video pour 'video'")
    ap.add_argument("--no-yolo", action="store_true", help="Sans YOLOv11 (demo rapide)")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--mode", choices=["loiter", "run", "intrusion"], default="loiter")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--headless", action="store_true", help="Sans fenetre OpenCV")
    args = ap.parse_args()

    cfg = Config()

    if args.command == "info":
        print("SuspectBehavior-AI")
        print("  OpenCV          : vision / I/O")
        print("  YOLOv11         : ultralytics (PyTorch)")
        print("  TensorFlow/PT   : tete d'anomalie (autoencoder leger)")
        print("  Comportements   : LOITERING, RUNNING, ZONE_INTRUSION")
        return

    if args.command == "demo":
        run_demo(
            cfg,
            use_yolo=not args.no_yolo,
            seconds=args.seconds,
            mode=args.mode,
            headless=args.headless,
        )
        return

    if args.command == "webcam":
        run_capture(args.camera, cfg, use_yolo=not args.no_yolo)
        return

    if args.command == "video":
        if not args.path:
            raise SystemExit("Usage: python src/main.py video fichier.mp4")
        run_capture(args.path, cfg, use_yolo=not args.no_yolo)
        return


if __name__ == "__main__":
    main()
