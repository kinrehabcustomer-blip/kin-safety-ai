"""บอกว่า "ตอนนี้เกิดอะไรที่เตียง" เป็นสถานการณ์ 8 แบบ ตามฟอร์มทดสอบ (ให้คะแนนรายสถานการณ์):

  ขาเปล่า · ขาใต้ผ้าห่ม · นั่งขอบเตียง · พลิกตัว · ผ้าห่มหล่น · คนเดินผ่าน · เอื้อมแขนหยิบของ · ญาติจัดผ้าห่ม

ป้ายนี้ใช้ดูและให้คะแนนเท่านั้น ไม่สร้าง event ไม่ส่ง LINE ไม่กระทบกฎแจ้งเหตุเดิม
ใช้ข้อมูลที่ระบบมีอยู่แล้ว: ท่าทางจาก YOLO-pose (ขา แขน ลำตัว) และสถานะผ้าบนเตียงจาก bed_motion

ข้อจำกัดที่ต้องรู้:
- "พลิกตัว" แยกจากการขยับตัวแบบอื่นไม่ได้ → ใช้ป้าย "พลิกตัว / ขยับตัว"
- "ผ้าห่มหล่น" แยกจากชายผ้าห่มหรือของวางข้างเตียงที่นิ่งไม่ได้ → ใช้ป้าย "ผ้าห่มหล่น / ชายผ้าพ้นขอบ"
- "ญาติจัดผ้าห่ม" แยกจากผู้ดูแลทำอย่างอื่นที่เตียงไม่ได้ → ใช้ป้าย "มีคนดูแลอยู่ที่เตียง"
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from .config import Section, Zones
from .geometry import distance_to_polygon_edge, signed_distance, torso_angle_from_vertical
from .types import KP_L_ANKLE, KP_L_KNEE, KP_R_ANKLE, KP_R_KNEE, Detection

log = logging.getLogger(__name__)

KP_L_WRIST, KP_R_WRIST = 9, 10

# ลำดับในรายการนี้ = ลำดับความสำคัญ (ตัวบนชนะ) · ใช้ตรงกับฟอร์มทดสอบ
SCENES = (
    ("legs_covered", "ขาใต้ผ้าห่มพ้นขอบ"),
    ("legs_bare", "ขาเปล่าพ้นขอบเตียง"),
    ("sit_edge", "นั่งที่ขอบเตียง"),
    ("reach", "เอื้อมแขนออกนอกเตียง"),
    ("caregiver", "มีคนดูแลอยู่ที่เตียง"),
    ("passing", "มีคนเดินผ่านข้างเตียง"),
    ("blanket", "ผ้าห่มหล่น / ชายผ้าพ้นขอบ"),
    ("turning", "พลิกตัว / ขยับตัว"),
    ("sit_bed", "นั่งบนเตียง"),
)
SCENE_TH = dict(SCENES)
_ORDER = [c for c, _ in SCENES]


class _Bed:
    def __init__(self) -> None:
        self.since: Dict[str, Optional[float]] = {}
        self.last: Dict[str, float] = {}
        self.near_since: Optional[float] = None
        self.near_last = -1e9
        self.shown = ""


class BedScenes:
    """จัดประเภทสถานการณ์ต่อเตียง · เรียก ``update`` ต่อจาก bed_motion ทุกเฟรม."""

    def __init__(self, camera_id: str, zones: Zones, rules: Section) -> None:
        self.camera_id = camera_id
        self.r = rules
        self.c: Dict[str, Any] = rules.get("bed_scene") or {}
        self.enabled = bool(self.c.get("enabled", True)) and bool(zones.beds)
        self.beds = {b.bed_id: b for b in zones.beds}
        self._s: Dict[str, _Bed] = {bid: _Bed() for bid in self.beds}
        self._out: Dict[str, Dict[str, str]] = {}

    def _f(self, key: str, default: float) -> float:
        return float(self.c.get(key, default))

    def summary(self) -> Dict[str, Dict[str, str]]:
        return self._out

    # ---- เงื่อนไขต้องคงอยู่ต่อเนื่อง min_s จึงนับ และคงไว้ hold_s หลังหาย (กันป้ายกะพริบ)
    def _hold(self, st: _Bed, code: str, cond: bool, ts: float, min_s: float, hold_s: float) -> bool:
        if cond:
            if st.since.get(code) is None or ts - st.last.get(code, -1e9) > hold_s:
                st.since[code] = ts
            st.last[code] = ts
        return st.since.get(code) is not None and ts - st.last.get(code, -1e9) <= hold_s \
            and st.last[code] - st.since[code] >= min_s - 1e-9

    def update(self, ts: float, dets: Sequence[Detection], engine: Any, motion: Dict[str, Dict[str, Any]]) -> None:
        if not self.enabled:
            return
        kconf = float(self.r.tracking.keypoint_conf)
        min_s, hold_s = self._f("min_seconds", 1.0), self._f("hold_seconds", 2.0)
        out: Dict[str, Dict[str, str]] = {}
        for bid, bed in self.beds.items():
            st, m = self._s[bid], motion.get(bid) or {}
            poly = bed.polygon
            flags = {c: False for c in _ORDER}
            assisted = False
            for t in engine.tracks.values():
                d = t.det
                if t.occupant_of != bid or t.exited or d is None or ts - t.last_seen > 1.0 or t.role == "caregiver":
                    continue
                assisted = assisted or t.assisted(ts)
                self._posture(flags, d, t.hip, poly, kconf)
            # ผ้าห่ม/ขา ที่ bed_motion เห็นพ้นขอบ (ตอนที่ YOLO ไม่เห็นขา)
            if m.get("over") and not flags["legs_bare"]:
                if m.get("over_kind") == "over_moving":
                    flags["legs_covered"] = True
                else:
                    flags["blanket"] = True
            if m.get("state") == "moving" and not m.get("others"):
                flags["turning"] = True
            # คนอื่นอยู่ติดเตียง: อยู่นานกว่า care_seconds หรือกำลังพยุง = ดูแล, สั้นกว่า = เดินผ่าน
            near = bool(m.get("others"))
            if near:
                if st.near_since is None or ts - st.near_last > 3.0:
                    st.near_since = ts
                st.near_last = ts
            elif ts - st.near_last > 3.0:
                st.near_since = None
            if near and st.near_since is not None:
                long_stay = ts - st.near_since >= self._f("care_seconds", 8.0)
                flags["caregiver"] = long_stay or assisted
                flags["passing"] = not flags["caregiver"]

            active = [c for c in _ORDER if self._hold(st, c, flags[c], ts, 0.0 if c in ("passing", "caregiver") else min_s, hold_s)]
            code = active[0] if active else ""
            if code != st.shown:
                log.info("[%s] bed %s scene: %s", self.camera_id, bid, SCENE_TH.get(code, "ปกติ"))
                st.shown = code
            if code:
                out[bid] = {"code": code, "label": SCENE_TH[code]}
        self._out = out

    def _posture(self, flags: Dict[str, bool], d: Detection, hip: Any, poly: Any, kconf: float) -> None:
        ec = self.r.get("edge_risk") or {}
        edge_m = float(self.r.bed_exit.bed_edge_margin)
        if signed_distance(hip, poly) > edge_m:                 # สะโพกพ้นเตียงแล้ว = เรื่องของกฎลุกจากเตียง ไม่ใช่ป้ายนี้
            return
        legs = [d.kp(i, kconf) for i in (KP_L_KNEE, KP_R_KNEE, KP_L_ANKLE, KP_R_ANKLE)]
        lm = float(ec.get("leg_margin", 0.02))
        legs_out = any(p is not None and signed_distance(d.norm(p), poly) > lm for p in legs)
        sh, hp = d.shoulder_px(kconf), d.hip_px(kconf)
        upright = False
        if sh is not None and hp[1]:
            ang = torso_angle_from_vertical(sh, hp[0])
            rc = self.r.get("role") or {}
            upright = ang is not None and ang <= float(rc.get("upright_torso_deg", 35)) and \
                d.aspect <= float(rc.get("upright_max_aspect", 0.8))
        if upright and distance_to_polygon_edge(hip, poly) <= self._f("sit_edge_zone", 0.06):
            flags["sit_edge"] = True                            # คนนั่งที่ขอบเตียงขาห้อยอยู่แล้ว ไม่นับเป็น "ขาพ้นขอบ"
            return
        if legs_out:
            flags["legs_bare"] = True
            return
        if upright:
            flags["sit_bed"] = True
            return
        wrists = [d.kp(i, kconf) for i in (KP_L_WRIST, KP_R_WRIST)]
        am = self._f("arm_margin", 0.03)
        if any(p is not None and signed_distance(d.norm(p), poly) > am for p in wrists):
            flags["reach"] = True
