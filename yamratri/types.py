"""โครงสร้างข้อมูลที่ส่งระหว่างโมดูล (inference → rules → recorder/alerter/db)."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

from .geometry import midpoint

# COCO-17 keypoint index
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_HIP, KP_R_HIP = 11, 12
KP_L_KNEE, KP_R_KNEE, KP_L_ANKLE, KP_R_ANKLE = 13, 14, 15, 16

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),
]

Point = Tuple[float, float]


@dataclass
class Detection:
    """คน 1 คนใน 1 เฟรม · พิกัดเป็น pixel · keypoints = 17 × (x, y, conf)."""

    track_id: int
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 (pixel)
    conf: float
    keypoints: Sequence[Tuple[float, float, float]]
    frame_w: int
    frame_h: int

    # ---- helpers (pixel) ----
    @property
    def bbox_w(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def bbox_h(self) -> float:
        return max(1e-6, self.bbox[3] - self.bbox[1])

    @property
    def aspect(self) -> float:
        return self.bbox_w / self.bbox_h

    def kp(self, idx: int, min_conf: float) -> Optional[Point]:
        if not self.keypoints or idx >= len(self.keypoints):
            return None
        x, y, c = self.keypoints[idx]
        # Ultralytics คืนจุดที่ conf < 0.5 เป็นพิกัด (0,0) แต่คง conf เดิมไว้ → ค่า 0.3–0.5 ผ่านเกณฑ์ทั้งที่ไม่มีตำแหน่ง
        # ถ้านับเป็นจุดจริง สะโพก/ไหล่จะถูกเฉลี่ยกับมุมซ้ายบนของภาพ (คนนั่งกลายเป็น "ล้ม")
        if c < min_conf or (x < 1.0 and y < 1.0):
            return None
        return float(x), float(y)

    def _pair_mid(self, a: int, b: int, min_conf: float) -> Optional[Point]:
        pa, pb = self.kp(a, min_conf), self.kp(b, min_conf)
        if pa and pb:
            return midpoint(pa, pb)
        return pa or pb

    def hip_px(self, min_conf: float) -> Tuple[Point, bool]:
        """จุดกึ่งกลางสะโพก (pixel) · ถ้า keypoint ไม่มั่นใจ → กึ่งกลางขอบล่าง bbox.

        คืน (point, from_keypoints)
        """
        p = self._pair_mid(KP_L_HIP, KP_R_HIP, min_conf)
        if p is not None:
            return p, True
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2), False

    def shoulder_px(self, min_conf: float) -> Optional[Point]:
        return self._pair_mid(KP_L_SHOULDER, KP_R_SHOULDER, min_conf)

    def torso_px(self, min_conf: float) -> Optional[Tuple[Point, Point]]:
        """(ไหล่, สะโพก) จาก keypoint จริงเท่านั้น — ไม่ใช้ fallback."""
        s = self.shoulder_px(min_conf)
        h = self._pair_mid(KP_L_HIP, KP_R_HIP, min_conf)
        if s is None or h is None:
            return None
        return s, h

    def norm(self, p: Point) -> Point:
        return (p[0] / float(self.frame_w), p[1] / float(self.frame_h))


# ---------------------------------------------------------------- events

SEVERITY = {
    "BED_EXIT": "WARNING",
    "BED_EDGE_RISK": "WARNING",
    "COVERED_EDGE": "WARNING",
    "NOT_RETURNED": "WARNING",
    "FALL": "CRITICAL",
    "ON_FLOOR": "CRITICAL",
    "CAMERA_OFFLINE": "SYSTEM",
    "CAMERA_ONLINE": "SYSTEM",
}

TYPE_TH = {
    "BED_EXIT": "ลุกจากเตียง",
    "BED_EDGE_RISK": "เสี่ยงตกเตียง",
    "COVERED_EDGE": "มีสิ่งพ้นขอบเตียง",
    "NOT_RETURNED": "ลุกแล้วไม่กลับเตียง",
    "FALL": "ล้ม",
    "ON_FLOOR": "นอนอยู่บนพื้น",
    "CAMERA_OFFLINE": "กล้องออฟไลน์",
    "CAMERA_ONLINE": "กล้องกลับมาออนไลน์",
}


TAG_TH = {
    "from_bed": "ผู้ป่วยจากเตียง",
    "from_door": "คนเดินเข้ามาทางประตู (เจ้าหน้าที่/ญาติ?)",
    "unknown_person": "ระบุตัวไม่ได้",
    "others_present": "มีคนอื่นอยู่ในห้อง (อาจกำลังช่วย)",
    "assisted": "มีผู้ช่วยอยู่ด้วย",
    "repeat": "แจ้งซ้ำ",
    "unsure": "ไม่มั่นใจ · หายเองก่อนตรวจซ้ำครบ (ไม่ส่งเสียง)",
    "brief": "เห็นท่าล้มแค่ชั่วครู่",
    "lying_model": "โมเดลเห็นว่ามีคนนอนนิ่งนอกเตียง · ให้คนตรวจ",
    "rechecked": "ตรวจซ้ำแล้วยังอยู่ในท่าล้ม",
    "lost_view": "สงสัยว่าล้มแล้วมองไม่เห็นตัว",
    "torso_angle": "ลำตัวเอียง",
    "hip_drop": "ตกลงเร็ว",
    "aspect": "นอนราบ",
    "caregiver": "ผู้ดูแล/เจ้าหน้าที่",
    "legs_over_edge": "ขาพ้นขอบเตียง",
    "torso_over_edge": "ลำตัวเอียงออกนอกเตียง",
    "restless": "ขยับขาถี่",
    "over_moving": "ส่วนที่พ้นขอบยังขยับ อาจเป็นขาใต้ผ้าห่ม",
    "over_still": "ส่วนที่พ้นขอบนิ่ง อาจเป็นชายผ้าห่ม",
}


def new_event_id(ts: float, camera_id: str) -> str:
    return "%s-%s-%s" % (datetime.fromtimestamp(ts).strftime("%Y%m%d-%H%M%S"), camera_id, uuid.uuid4().hex[:6])


@dataclass
class Event:
    type: str
    ts: float
    camera_id: str
    room_name: str = ""
    bed_id: Optional[str] = None
    confidence: float = 0.0
    tags: List[str] = field(default_factory=list)
    track_id: Optional[int] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    suppress_alert: bool = False   # บันทึกแต่ไม่ส่ง (เช่น assisted)
    repeat: bool = False           # ส่งซ้ำ "ยังอยู่บนพื้น"
    id: str = ""
    mode: str = "shadow"

    def __post_init__(self) -> None:
        if not self.id:
            self.id = new_event_id(self.ts or time.time(), self.camera_id)

    @property
    def severity(self) -> str:
        return SEVERITY.get(self.type, "WARNING")

    @property
    def type_th(self) -> str:
        return TYPE_TH.get(self.type, self.type)
