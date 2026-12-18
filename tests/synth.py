"""ตัวช่วยสร้างคน (Detection) สังเคราะห์ในท่าต่างๆ สำหรับทดสอบ rules engine."""
from __future__ import annotations

from typing import List, Optional, Tuple

from yamratri.types import Detection

W, H = 640, 480
BODY = 200.0  # ความสูงคนยืน (pixel)


def _kps(points: dict, conf: float) -> List[Tuple[float, float, float]]:
    out = []
    for i in range(17):
        if i in points:
            out.append((points[i][0], points[i][1], conf))
        else:
            out.append((0.0, 0.0, 0.0))
    return out


def person(
    tid: int,
    hip_n: Tuple[float, float],
    pose: str = "standing",
    kp_conf: float = 0.9,
    conf: float = 0.85,
    body: float = BODY,
) -> Detection:
    """สร้าง Detection โดยกำหนดตำแหน่งสะโพก (normalized) และท่า.

    pose: standing | lying | sitting_floor | bending | sitting_bed | crouch(t)
    """
    hx, hy = hip_n[0] * W, hip_n[1] * H
    B = body
    if pose == "standing":
        pts = {0: (hx, hy - 0.45 * B), 5: (hx - 15, hy - 0.3 * B), 6: (hx + 15, hy - 0.3 * B),
               11: (hx - 10, hy), 12: (hx + 10, hy), 13: (hx - 10, hy + 0.25 * B), 14: (hx + 10, hy + 0.25 * B),
               15: (hx - 10, hy + 0.5 * B), 16: (hx + 10, hy + 0.5 * B)}
        bbox = (hx - 25, hy - 0.5 * B, hx + 25, hy + 0.5 * B)
    elif pose == "lying":
        pts = {0: (hx - 0.45 * B, hy), 5: (hx - 0.3 * B, hy - 8), 6: (hx - 0.3 * B, hy + 8),
               11: (hx, hy - 6), 12: (hx, hy + 6), 13: (hx + 0.25 * B, hy), 14: (hx + 0.25 * B, hy + 4),
               15: (hx + 0.5 * B, hy), 16: (hx + 0.5 * B, hy + 4)}
        bbox = (hx - 0.5 * B, hy - 20, hx + 0.5 * B, hy + 20)
    elif pose == "sitting_floor":
        # นั่งพื้นหลังตรง ขาเหยียด → bbox ค่อนข้างกว้าง แต่ลำตัวตั้ง
        pts = {0: (hx, hy - 0.45 * B), 5: (hx - 15, hy - 0.3 * B), 6: (hx + 15, hy - 0.3 * B),
               11: (hx - 10, hy), 12: (hx + 10, hy), 13: (hx + 0.25 * B, hy), 14: (hx + 0.25 * B, hy + 4),
               15: (hx + 0.5 * B, hy), 16: (hx + 0.5 * B, hy + 4)}
        bbox = (hx - 20, hy - 0.5 * B, hx + 0.6 * B, hy + 10)
    elif pose == "bending":
        # ก้มเก็บของ: ลำตัวเกือบขนานพื้น แต่ขายังตั้ง → bbox ไม่กว้าง
        pts = {0: (hx + 0.4 * B, hy + 0.05 * B), 5: (hx + 0.3 * B, hy - 0.03 * B), 6: (hx + 0.3 * B, hy - 0.01 * B),
               11: (hx - 5, hy), 12: (hx + 5, hy), 13: (hx, hy + 0.25 * B), 14: (hx + 5, hy + 0.25 * B),
               15: (hx, hy + 0.5 * B), 16: (hx + 5, hy + 0.5 * B)}
        bbox = (hx - 20, hy - 0.1 * B, hx + 0.45 * B, hy + 0.5 * B)
    elif pose == "legs_hanging":
        # นอน/เอนตัวบนเตียง แต่ขาห้อยลงข้างเตียง (เข่า-ข้อเท้าอยู่ต่ำกว่าสะโพก)
        pts = {0: (hx - 0.45 * B, hy), 5: (hx - 0.3 * B, hy - 8), 6: (hx - 0.3 * B, hy + 8),
               11: (hx, hy - 6), 12: (hx, hy + 6), 13: (hx - 4, hy + 0.25 * B), 14: (hx + 4, hy + 0.25 * B),
               15: (hx - 4, hy + 0.5 * B), 16: (hx + 4, hy + 0.5 * B)}
        bbox = (hx - 0.5 * B, hy - 20, hx + 10, hy + 0.5 * B)
    elif pose == "sitting_bed":
        pts = {0: (hx, hy - 0.45 * B), 5: (hx - 15, hy - 0.3 * B), 6: (hx + 15, hy - 0.3 * B),
               11: (hx - 10, hy), 12: (hx + 10, hy), 13: (hx - 10, hy + 0.05 * B), 14: (hx + 10, hy + 0.05 * B),
               15: (hx - 10, hy + 0.3 * B), 16: (hx + 10, hy + 0.3 * B)}
        bbox = (hx - 25, hy - 0.5 * B, hx + 25, hy + 0.3 * B)
    else:
        raise ValueError(pose)
    return Detection(track_id=tid, bbox=bbox, conf=conf, keypoints=_kps(pts, kp_conf), frame_w=W, frame_h=H)


def lerp(a: Tuple[float, float], b: Tuple[float, float], t: float) -> Tuple[float, float]:
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


class Sim:
    """เดินเวลาทีละเฟรม (fps) แล้วป้อน detections เข้า engine เก็บ event ทั้งหมด."""

    def __init__(self, engine, start_ts: float, fps: float = 8.0) -> None:
        self.engine = engine
        self.ts = start_ts
        self.dt = 1.0 / fps
        self.events = []

    def run(self, seconds: float, frame_fn) -> None:
        """frame_fn(t_rel) → list[Detection] · t_rel = เวลาตั้งแต่เริ่มช่วงนี้"""
        n = int(round(seconds / self.dt))
        for i in range(n):
            dets = frame_fn(i * self.dt)
            self.events.extend(self.engine.process(self.ts, dets))
            self.ts += self.dt

    def types(self) -> List[str]:
        return [e.type for e in self.events]

    def first(self, etype: str) -> Optional[object]:
        for e in self.events:
            if e.type == etype:
                return e
        return None
