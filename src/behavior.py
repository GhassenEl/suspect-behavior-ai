"""Suivi simple + heuristiques comportements suspects."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    return inter / max(1e-6, area_a + area_b - inter)


def _center_in_zone(cx: int, cy: int, zone: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = zone
    return x1 <= cx <= x2 and y1 <= cy <= y2


@dataclass
class Track:
    track_id: int
    bbox: Tuple[int, int, int, int]
    cx: int
    cy: int
    hits: int = 1
    age: int = 0
    first_seen: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    path: List[Tuple[int, int, float]] = field(default_factory=list)
    alerts: List[str] = field(default_factory=list)


class BehaviorTracker:
    def __init__(
        self,
        loiter_seconds: float = 8.0,
        run_speed_px_s: float = 120.0,
        max_age: int = 30,
        zone_xyxy: Tuple[int, int, int, int] = (80, 80, 560, 400),
    ):
        self.loiter_seconds = loiter_seconds
        self.run_speed_px_s = run_speed_px_s
        self.max_age = max_age
        self.zone = zone_xyxy
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: List[dict], now: Optional[float] = None) -> List[Track]:
        now = now or time.time()
        for t in self.tracks.values():
            t.age += 1

        assigned = set()
        used_det = set()

        # Match IoU greedily
        pairs = []
        for tid, tr in self.tracks.items():
            for di, det in enumerate(detections):
                pairs.append((_iou(tr.bbox, det["bbox"]), tid, di))
        pairs.sort(reverse=True)

        for score, tid, di in pairs:
            if score < 0.25:
                break
            if tid in assigned or di in used_det:
                continue
            det = detections[di]
            tr = self.tracks[tid]
            tr.bbox = det["bbox"]
            tr.cx, tr.cy = det["cx"], det["cy"]
            tr.hits += 1
            tr.age = 0
            tr.last_seen = now
            tr.path.append((tr.cx, tr.cy, now))
            if len(tr.path) > 60:
                tr.path = tr.path[-60:]
            assigned.add(tid)
            used_det.add(di)

        # New tracks
        for di, det in enumerate(detections):
            if di in used_det:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = Track(
                track_id=tid,
                bbox=det["bbox"],
                cx=det["cx"],
                cy=det["cy"],
                first_seen=now,
                last_seen=now,
                path=[(det["cx"], det["cy"], now)],
            )
            self.tracks[tid] = tr

        # Drop stale
        dead = [tid for tid, tr in self.tracks.items() if tr.age > self.max_age]
        for tid in dead:
            del self.tracks[tid]

        # Evaluate behaviors
        for tr in self.tracks.values():
            tr.alerts = self._evaluate(tr, now)

        return list(self.tracks.values())

    def _evaluate(self, tr: Track, now: float) -> List[str]:
        alerts: List[str] = []
        dwell = now - tr.first_seen
        if dwell >= self.loiter_seconds and tr.hits >= 8:
            # faible déplacement = flânage
            if len(tr.path) >= 5:
                xs = [p[0] for p in tr.path]
                ys = [p[1] for p in tr.path]
                spread = (max(xs) - min(xs)) + (max(ys) - min(ys))
                if spread < 80:
                    alerts.append("LOITERING")

        if len(tr.path) >= 3:
            (x0, y0, t0) = tr.path[-3]
            (x1, y1, t1) = tr.path[-1]
            dt = max(1e-3, t1 - t0)
            speed = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / dt
            if speed >= self.run_speed_px_s:
                alerts.append("RUNNING")

        if _center_in_zone(tr.cx, tr.cy, self.zone):
            alerts.append("ZONE_INTRUSION")

        return alerts

    def summary(self) -> dict:
        counts = {"LOITERING": 0, "RUNNING": 0, "ZONE_INTRUSION": 0}
        for tr in self.tracks.values():
            for a in tr.alerts:
                if a in counts:
                    counts[a] += 1
        return {
            "active_tracks": len(self.tracks),
            "alerts": counts,
            "suspect_score": min(
                100,
                counts["LOITERING"] * 25
                + counts["RUNNING"] * 20
                + counts["ZONE_INTRUSION"] * 30,
            ),
        }
