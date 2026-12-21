"""วาด overlay: zone, bbox, skeleton, สถานะ track/เตียง (ใช้กับ preview, snapshot, replay)."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import Zones
from .types import SKELETON, Detection

ZONE_COLORS = {"bed": (255, 160, 0), "floor": (0, 160, 0), "door": (0, 200, 255), "rest": (200, 120, 200), "ignore": (150, 150, 150)}


def _poly_px(poly: Sequence[Tuple[float, float]], w: int, h: int) -> np.ndarray:
    return np.array([[int(x * w), int(y * h)] for x, y in poly], dtype=np.int32)


def draw_zones(img: np.ndarray, zones: Optional[Zones], bed_status: Optional[Dict[str, str]] = None) -> None:
    if zones is None:
        return
    h, w = img.shape[:2]
    for p in zones.floor:
        cv2.polylines(img, [_poly_px(p, w, h)], True, ZONE_COLORS["floor"], 1)
    for p in zones.ignore:
        cv2.polylines(img, [_poly_px(p, w, h)], True, ZONE_COLORS["ignore"], 1)
    for p in zones.rest:
        cv2.polylines(img, [_poly_px(p, w, h)], True, ZONE_COLORS["rest"], 1)
    for p in zones.door:
        cv2.polylines(img, [_poly_px(p, w, h)], True, ZONE_COLORS["door"], 1)
    for b in zones.beds:
        pts = _poly_px(b.polygon, w, h)
        cv2.polylines(img, [pts], True, ZONE_COLORS["bed"], 2)
        status = (bed_status or {}).get(b.bed_id, "")
        cv2.putText(img, "bed %s %s" % (b.bed_id, status), tuple(pts[0] + [4, 16]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, ZONE_COLORS["bed"], 1, cv2.LINE_AA)


def draw_detections(
    img: np.ndarray,
    dets: List[Detection],
    flags: Optional[Dict[int, str]] = None,
    kp_conf: float = 0.3,
    highlight: Optional[int] = None,
) -> None:
    for d in dets:
        f = (flags or {}).get(d.track_id, "")
        alert = "FALL" in f or "ON_FLOOR" in f or d.track_id == highlight
        color = (0, 0, 255) if alert else ((0, 200, 255) if "SUSPECT" in f else (0, 255, 0))
        x1, y1, x2, y2 = map(int, d.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, "#%d %.2f %s" % (d.track_id, d.conf, f), (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        kps = d.keypoints
        for a, b in SKELETON:
            if (a < len(kps) and b < len(kps) and kps[a][2] >= kp_conf and kps[b][2] >= kp_conf
                    and min(kps[a][0], kps[a][1], kps[b][0], kps[b][1]) >= 1):   # (0,0) = จุดที่หาไม่เจอ
                cv2.line(img, (int(kps[a][0]), int(kps[a][1])), (int(kps[b][0]), int(kps[b][1])), (255, 255, 0), 2)
        for x, y, c in kps:
            if c >= kp_conf and x >= 1 and y >= 1:
                cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)


def draw_header(img: np.ndarray, text: str, ts: Optional[float] = None) -> None:
    stamp = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else ""
    line = ("%s  %s" % (stamp, text)).strip()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, line, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def annotate(
    frame: np.ndarray,
    dets: List[Detection],
    zones: Optional[Zones] = None,
    bed_status: Optional[Dict[str, str]] = None,
    flags: Optional[Dict[int, str]] = None,
    header: str = "",
    ts: Optional[float] = None,
    kp_conf: float = 0.3,
    highlight: Optional[int] = None,
) -> np.ndarray:
    img = frame.copy()
    draw_zones(img, zones, bed_status)
    draw_detections(img, dets, flags, kp_conf, highlight)
    draw_header(img, header, ts)
    return img
