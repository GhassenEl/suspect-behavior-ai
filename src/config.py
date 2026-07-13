"""Configuration vidéosurveillance — détection comportements suspects."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    # YOLOv11 (Ultralytics, backend PyTorch)
    yolo_weights: str = "yolo11n.pt"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    person_class_id: int = 0  # COCO person

    # Comportements
    loiter_seconds: float = 8.0
    run_speed_px_s: float = 120.0
    max_track_age: int = 30
    zone_xyxy: Tuple[int, int, int, int] = (80, 80, 560, 400)  # zone sensible

    # Affichage
    draw_tracks: bool = True
    draw_zone: bool = True
    window_name: str = "SuspectBehavior-AI"

    # TensorFlow anomaly head (optionnel)
    use_tf_anomaly: bool = True
    tf_window: int = 16


DEFAULT = Config()
