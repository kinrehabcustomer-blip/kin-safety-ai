"""Rules engine — state machine ต่อเตียง / ต่อคน (track) ตาม REQUIREMENTS ข้อ 4.4.

ไม่พึ่ง GPU/โมเดล: รับ ``Detection`` (pixel + keypoints + track_id) และเวลา ``ts`` (epoch วินาที)
จึงทดสอบด้วย keypoint สังเคราะห์ได้ทั้งหมด

การตีความสเปกที่ใช้ (ปรับได้ใน config/rules.yaml):
- "ออกนอกเตียง" = สะโพกออกห่างขอบเตียงเกิน ``bed_edge_margin`` (hysteresis กันสะโพกสั่นที่ขอบ /
  นั่งขอบเตียง)
- track ใหม่ที่เกิดติดขอบเตียง (≤ margin) ขณะเตียง OCCUPIED และไม่ได้มาจาก door และขณะนั้น
  ไม่มีใครอยู่บนเตียงนั้นให้เห็น → ถือเป็น "คนจากเตียง" แล้วใช้เกณฑ์ออกนอกเตียง ≥ bed_exit_seconds
  เหมือน track เดิม (กันกรณีนั่งขอบเตียงแล้วนอนกลับ)
- track ที่หายไประหว่างกำลังออกจากเตียง ยังนับเวลาต่อจากตำแหน่งสุดท้าย (คนเดินออกนอกกล้อง)
  เว้นแต่มีคนกลับเข้าไปอยู่ในเตียงนั้น
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .config import CONFIG_DIR, Bed, Section, Zones, parse_hhmm
from .geometry import point_in_polygon, signed_distance, torso_angle_from_vertical
from .lying_model import features, load_model
from .types import (
    KP_L_ANKLE, KP_L_KNEE, KP_R_ANKLE, KP_R_KNEE, Detection, Event,
)

log = logging.getLogger(__name__)

Point = Tuple[float, float]


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def in_time_window(ts: float, start: str, end: str) -> bool:
    """ts (local time) อยู่ในช่วง start–end หรือไม่ · รองรับข้ามเที่ยงคืน (20:00–06:00)."""
    t = datetime.fromtimestamp(ts).time()
    s, e = dtime(*parse_hhmm(start)), dtime(*parse_hhmm(end))
    if s == e:
        return True
    if s < e:
        return s <= t < e
    return t >= s or t < e


# ---------------------------------------------------------------- state

@dataclass
class TrackState:
    track_id: int
    first_seen: float
    last_seen: float
    born_hip: Point
    from_door: bool = False
    occupant_of: Optional[str] = None          # bed_id ที่ track นี้ "เคยอยู่"
    patient_of: Optional[str] = None           # เตียงที่ track นี้เคยครอง (ไม่ล้างตอนลุก — ใช้บอกว่า "ผู้ป่วยเตียงไหน" ตอนล้ม)
    in_bed_since: Dict[str, float] = field(default_factory=dict)
    out_since: Optional[float] = None
    exited: bool = False
    hip: Point = (0.0, 0.0)                    # normalized ล่าสุด
    det: Optional[Detection] = None
    conf_sum: float = 0.0
    n: int = 0
    history: Deque[Tuple[float, float, float, bool]] = field(default_factory=deque)  # ts, hip_y_px, bbox_h, kp
    center_hist: Deque[Tuple[float, float, float]] = field(default_factory=deque)    # ts, cx_px, cy_px (ดูว่าตัวนิ่งอยู่ที่เดิมไหม)
    # fall
    drop_ts: Optional[float] = None
    suspect_since: Optional[float] = None
    suspect_last: Optional[float] = None
    lying_since: Optional[float] = None
    lying_last: Optional[float] = None
    not_lying_since: Optional[float] = None
    fall_check_since: Optional[float] = None   # สงสัยว่าล้มแต่หลักฐานอ่อน → กำลังตรวจซ้ำ
    brief: Optional[tuple] = None              # (เริ่ม, det, criteria) เห็นท่าล้มแต่ไม่เข้าเกณฑ์แจ้ง → รอบันทึกเงียบ
    brief_since: Optional[float] = None
    brief_last: Optional[float] = None
    brief_done: bool = False                   # ช่วงนี้บันทึก/แจ้งไปแล้ว
    fallen: Optional[str] = None               # "FALL" / "ON_FLOOR" ขณะยังอยู่บนพื้น
    last_alert: float = 0.0
    criteria: Tuple[bool, bool, bool] = (False, False, False)
    # บทบาท: patient (เคยครองเตียง) / caregiver (ตัวตรงเดินนอกเตียง ไม่เคยครองเตียง) / unknown
    role: str = "unknown"
    upright_since: Optional[float] = None
    upright_last: Optional[float] = None
    upright_now: bool = False
    # assist: มีผู้ดูแลอยู่ใกล้ผู้ป่วย
    assist_since: Optional[float] = None
    assist_last: Optional[float] = None
    assisted_until: float = 0.0
    # เสี่ยงตกเตียง
    risk_since: Optional[float] = None
    risk_last: Optional[float] = None
    risk_kind: Optional[str] = None
    risk_fired: bool = False
    risk_clear_since: Optional[float] = None
    limb_prev: Optional[List[Point]] = None
    limb_motion: Deque[Tuple[float, float]] = field(default_factory=deque)  # ts, ระยะขยับ/ขนาดตัว
    # นอนนิ่งนอกเตียง (โมเดลแยกนอน/ยืน)
    down_hist: Deque[tuple] = field(default_factory=deque)        # ts, cx, cy, คะแนนนอน (None = เห็นตัวไม่พอ)
    down_done: bool = False

    def assisted(self, ts: float) -> bool:
        return ts <= self.assisted_until

    @property
    def mean_conf(self) -> float:
        return self.conf_sum / self.n if self.n else 0.0


@dataclass
class BedState:
    bed: Bed
    occupied: bool = False
    in_since: Optional[float] = None
    last_presence: Optional[float] = None
    # ลุกออกไปแล้วยังไม่กลับ (None = ไม่ได้รอใคร)
    away_since: Optional[float] = None
    away_assisted: bool = False
    back_s: float = 0.0                        # เวลาสะสมที่เห็นคนกลับมาอยู่บนเตียง

    @property
    def status(self) -> str:
        return "OCCUPIED" if self.occupied else "VACANT"


# ---------------------------------------------------------------- engine

class RulesEngine:
    """ประมวลกฎของกล้อง 1 ตัว · เรียก ``process(ts, detections)`` ทุกเฟรม → list ของ Event."""

    def __init__(
        self,
        camera_id: str,
        room_name: str,
        zones: Zones,
        rules: Section,
        time_window_fn: Callable[[float, str, str], bool] = in_time_window,
    ) -> None:
        self.camera_id = camera_id
        self.room_name = room_name
        self.zones = zones
        self.r = rules
        self.time_window_fn = time_window_fn
        self.tracks: Dict[int, TrackState] = {}
        self.beds: Dict[str, BedState] = {b.bed_id: BedState(b) for b in zones.beds}
        self._last_emit: Dict[str, float] = {}
        self._now: float = 0.0
        self._prev_ts: Optional[float] = None
        lm = rules.get("lying_model") or {}
        self.lying_model = load_model(str(CONFIG_DIR / str(lm.get("file", "lying_model.json")))) if lm.get("enabled") else None
        self._steady_since: Optional[float] = None   # เห็นภาพต่อเนื่องตั้งแต่เมื่อไร (กล้องหลุดแล้วกลับมา = เริ่มใหม่)

    # ---------------- public
    def bed_status(self) -> Dict[str, str]:
        return {bid: st.status for bid, st in self.beds.items()}

    def track_flags(self) -> Dict[int, str]:
        """สถานะสั้นๆ ต่อ track สำหรับวาด overlay."""
        out = {}
        for tid, t in self.tracks.items():
            flags = []
            if t.patient_of:
                flags.append("PATIENT-bed%s" % t.patient_of)
            elif t.role == "caregiver" or t.from_door:
                flags.append("CAREGIVER")
            if t.assisted(self._now):
                flags.append("ASSIST")
            if t.risk_fired and t.risk_kind:
                flags.append("EDGE-RISK")
            if t.suspect_since is not None:
                flags.append("SUSPECT")
            if t.fallen:
                flags.append(t.fallen)
            out[tid] = " ".join(flags)
        return out

    def risk_summary(self) -> list:
        """รายการคนที่กำลังเสี่ยงตกเตียง (ไว้โชว์กล่องเตือนบน dashboard — แสดงผลอย่างเดียว)."""
        out = []
        for tid, t in self.tracks.items():
            if t.risk_fired and t.risk_kind:
                since = t.risk_since if t.risk_since is not None else self._now
                out.append({"track": tid, "kind": t.risk_kind, "bed": t.occupant_of or t.patient_of or "",
                            "seconds": int(max(0.0, self._now - since))})
            if t.fall_check_since is not None:
                out.append({"track": tid, "kind": "fall_check", "bed": t.patient_of or "",
                            "seconds": int(max(0.0, self._now - t.fall_check_since))})
        return out

    def track_levels(self, ts: float) -> Dict[int, str]:
        """ระดับสีสำหรับ "โหมดเส้นแกน" (แสดงผลอย่างเดียว — ไม่ใช่ตัวตัดสินการเตือน และไม่แก้กฎ).

        normal=นอน/อยู่ในโซนเตียงปกติ · watch=ผู้ป่วยนั่ง/ลุกตัวตรงในโซนเตียง · warn=ขา/ลำตัวพ้นขอบเตียง
        urgent=ล้ม/นอนพื้น หรือผู้ป่วยออกนอกโซนเตียงโดยไม่มีผู้ช่วย · outside=คนนอกโซนเตียง (ผู้ดูแล ฯลฯ)
        """
        out: Dict[int, str] = {}
        for tid, t in self.tracks.items():
            if ts - t.last_seen > 1.5:
                continue
            in_zone = any(point_in_polygon(t.hip, b.bed.polygon) for b in self.beds.values())
            if t.fallen:
                out[tid] = "urgent"
            elif t.role == "patient":
                if in_zone:
                    out[tid] = "warn" if t.risk_fired else ("watch" if t.upright_now else "normal")
                elif t.assisted(ts):
                    out[tid] = "outside"
                else:
                    out[tid] = "urgent"
            else:
                out[tid] = "normal" if in_zone else "outside"
        return out

    def drop_ignored(self, detections: List[Detection]) -> List[Detection]:
        """ตัดสิ่งที่ทั้งกรอบอยู่ในโซน "ไม่ใช่คน" (เช่นตุ๊กตา) · คนจริงที่เดินผ่านกรอบจะล้นออกนอกโซน จึงยังถูกนับ."""
        if not self.zones.ignore:
            return detections
        keep = []
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            corners = [d.norm(p) for p in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
            if not any(all(point_in_polygon(c, poly) for c in corners) for poly in self.zones.ignore):
                keep.append(d)
        return keep

    def process(self, ts: float, detections: List[Detection]) -> List[Event]:
        events: List[Event] = []
        detections = self.drop_ignored(detections)
        kconf = float(self.r.tracking.keypoint_conf)
        seen_ids = set()

        for det in detections:
            hip_px, _ = det.hip_px(kconf)
            hip = det.norm(hip_px)
            t = self.tracks.get(det.track_id)
            if t is None:
                t = self._new_track(det.track_id, ts, hip, detections)
                self.tracks[det.track_id] = t
            t.last_seen = ts
            t.hip = hip
            t.det = det
            t.conf_sum += det.conf
            t.n += 1
            seen_ids.add(det.track_id)

        self._now = ts
        visible = [self.tracks[i] for i in seen_ids]
        self._update_beds(ts, visible)
        self._update_roles(ts, visible)
        self._update_assist(ts, visible)

        for t in list(self.tracks.values()):
            is_visible = t.track_id in seen_ids
            ev = self._check_bed_exit(ts, t, is_visible, visible)
            if ev:
                events.append(ev)
            if is_visible:
                falls = self._check_fall(ts, t, visible)
                events.extend(falls or self._check_lying_model(ts, t, visible))
                ev = self._check_edge_risk(ts, t)
                if ev:
                    events.append(ev)

        events.extend(self._lost_while_checking(ts, visible))
        events.extend(self._check_not_returned(ts, visible))
        self._expire_tracks(ts)
        return [e for e in events if self._pass_cooldown(e)]

    # ---------------- tracks
    def _new_track(self, tid: int, ts: float, hip: Point, dets: List[Detection]) -> TrackState:
        t = TrackState(track_id=tid, first_seen=ts, last_seen=ts, born_hip=hip, hip=hip)
        t.from_door = any(point_in_polygon(hip, p) for p in self.zones.door)
        if t.from_door:
            return t
        margin = float(self.r.bed_exit.bed_edge_margin)
        kconf = float(self.r.tracking.keypoint_conf)
        for bs in self.beds.values():
            if not bs.occupied:
                continue
            if signed_distance(hip, bs.bed.polygon) > margin:
                continue
            # มีคนอื่น (track เดิม) อยู่บนเตียงนี้ให้เห็นอยู่ → คนใหม่นี้ไม่ใช่ผู้ป่วยจากเตียง
            someone_in_bed = any(
                d.track_id != tid and point_in_polygon(d.norm(d.hip_px(kconf)[0]), bs.bed.polygon)
                for d in dets
            )
            if not someone_in_bed:
                t.occupant_of = t.patient_of = bs.bed.bed_id
                log.debug("[%s] track %s born at edge of occupied bed %s", self.camera_id, tid, bs.bed.bed_id)
                break
        return t

    def _expire_tracks(self, ts: float) -> None:
        lost_s = float(self.r.tracking.track_lost_seconds)
        for tid in list(self.tracks):
            t = self.tracks[tid]
            if ts - t.last_seen <= lost_s:
                continue
            pending_exit = t.occupant_of is not None and t.out_since is not None and not t.exited
            if pending_exit:
                continue
            del self.tracks[tid]

    # ---------------- A. bed occupancy
    def _update_beds(self, ts: float, visible: List[TrackState]) -> None:
        occ_s = float(self.r.bed.occupy_seconds)
        hold_s = float(self.r.bed.occupancy_hold_minutes) * 60.0
        for bid, bs in self.beds.items():
            poly = bs.bed.polygon
            inside_tracks = [t for t in visible if point_in_polygon(t.hip, poly)]
            if inside_tracks:
                bs.last_presence = ts
                if bs.in_since is None:
                    bs.in_since = ts
                if not bs.occupied and ts - bs.in_since >= occ_s:
                    bs.occupied = True
                    log.info("[%s] bed %s OCCUPIED", self.camera_id, bid)
            else:
                bs.in_since = None
                if bs.occupied and bs.last_presence is not None and ts - bs.last_presence > hold_s:
                    bs.occupied = False
                    log.info("[%s] bed %s VACANT (hold %.0f min expired)", self.camera_id, bid, hold_s / 60)
            # track-level: ใครอยู่ในเตียงต่อเนื่อง ≥ occupy_seconds = ผู้ครองเตียง
            for t in visible:
                if point_in_polygon(t.hip, poly):
                    since = t.in_bed_since.setdefault(bid, ts)
                    if ts - since >= occ_s and t.occupant_of != bid:
                        t.occupant_of = t.patient_of = bid
                        t.exited = False
                        t.out_since = None
                else:
                    t.in_bed_since.pop(bid, None)

    # ---------------- B. bed exit
    def _check_bed_exit(
        self, ts: float, t: TrackState, is_visible: bool, visible: List[TrackState]
    ) -> Optional[Event]:
        bid = t.occupant_of
        if bid is None or t.exited or bid not in self.beds:
            return None
        bs = self.beds[bid]
        poly = bs.bed.polygon
        margin = float(self.r.bed_exit.bed_edge_margin)

        if not is_visible:
            # track หายไปขณะกำลังออก: ถ้ามีคนกลับไปอยู่บนเตียง → ยกเลิก
            if t.out_since is not None and any(point_in_polygon(o.hip, poly) for o in visible):
                t.out_since = None
                t.exited = True
            if t.out_since is None:
                return None
        else:
            if signed_distance(t.hip, poly) > margin:
                if t.out_since is None:
                    t.out_since = ts
            else:
                t.out_since = None
                return None

        if ts - t.out_since < float(self.r.bed_exit.bed_exit_seconds):
            return None

        # ---- ยืนยันลุกจากเตียง
        t.exited = True
        t.occupant_of = None
        t.out_since = None
        bs.occupied = False
        bs.in_since = None
        bs.away_since, bs.away_assisted, bs.back_s = ts, t.assisted(ts), 0.0
        log.info("[%s] bed %s exit by track %s", self.camera_id, bid, t.track_id)
        if not self.time_window_fn(ts,self.r.bed_exit.window_start, self.r.bed_exit.window_end):
            log.info("[%s] bed exit outside alert window — not reported", self.camera_id)
            return None

        tags = []
        if t.assisted(ts):
            tags.append("assisted")
        elif self._others_present(t, visible):
            tags.append("others_present")
        suppress = "assisted" in tags and bool(self.r.bed_exit.suppress_assisted)
        return Event(
            type="BED_EXIT", ts=ts, camera_id=self.camera_id, room_name=self.room_name, bed_id=bid,
            confidence=round(t.mean_conf, 3), tags=tags, track_id=t.track_id,
            bbox=t.det.bbox if t.det else None, suppress_alert=suppress,
        )

    # ---------------- B2. ลุกแล้วไม่กลับเตียง (อาจล้มในห้องน้ำ/นอกภาพ)
    def _check_not_returned(self, ts: float, visible: List[TrackState]) -> List[Event]:
        dt = 0.0 if self._prev_ts is None else ts - self._prev_ts
        self._prev_ts = ts
        if self._steady_since is None or dt > 10.0 or dt < 0:
            self._steady_since, dt = ts, 0.0
        cfg = self.r.get("not_returned") or {}
        if not cfg.get("enabled"):
            return []
        settle = float(self.r.bed.occupy_seconds)
        events: List[Event] = []
        for bid, bs in self.beds.items():
            if bs.away_since is None:
                continue
            if any(point_in_polygon(t.hip, bs.bed.polygon) for t in visible):
                bs.back_s += dt
            if bs.back_s >= settle:
                bs.away_since = None                 # กลับมาแล้ว
                continue
            if not self.time_window_fn(bs.away_since, cfg.get("window_start", "20:00"), cfg.get("window_end", "06:00")):
                bs.away_since = None                 # ลุกนอกช่วงเวลาเฝ้า (เช่นไปทำกายภาพตอนกลางวัน) → ไม่ติดตาม
                continue
            if ts - bs.away_since < float(cfg.get("minutes", 15)) * 60.0:
                continue
            if ts - self._steady_since < 3 * settle:
                continue                             # กล้องเพิ่งกลับมา รอดูก่อนว่าคนกลับเตียงแล้วหรือยัง
            if any(t.patient_of == bid for t in visible):
                continue                             # ผู้ป่วยยังอยู่ในภาพ
            assisted = bs.away_assisted
            bs.away_since = None                     # แจ้งครั้งเดียวต่อการลุก 1 ครั้ง
            log.info("[%s] bed %s NOT_RETURNED", self.camera_id, bid)
            events.append(Event(
                type="NOT_RETURNED", ts=ts, camera_id=self.camera_id, room_name=self.room_name, bed_id=bid,
                tags=["assisted"] if assisted else [],
                suppress_alert=assisted and bool(self.r.bed_exit.suppress_assisted)))
        return events

    def _others_present(self, t: TrackState, visible: List[TrackState]) -> bool:
        """มีคนอื่น (ไม่ใช่ track ซ้ำของคนเดียวกัน) อยู่ในภาพตอนนี้ไหม."""
        for o in visible:
            if o.track_id == t.track_id or o.det is None:
                continue
            if t.det is not None and iou(o.det.bbox, t.det.bbox) > 0.5:
                continue
            return True
        return False

    # ---------------- E. role (ผู้ป่วย / ผู้ดูแล)
    def _update_roles(self, ts: float, visible: List[TrackState]) -> None:
        rc = self.r.get("role") or {}
        up_s = float(rc.get("caregiver_upright_seconds", 4))
        up_deg = float(rc.get("upright_torso_deg", 35))
        up_asp = float(rc.get("upright_max_aspect", 0.8))
        kconf = float(self.r.tracking.keypoint_conf)
        gap = float(self.r.fall.suspect_gap_tolerance_s)
        for t in visible:
            det = t.det
            if det is None:
                continue
            torso = det.torso_px(kconf)
            ang = torso_angle_from_vertical(torso[0], torso[1]) if torso else None
            upright = det.aspect <= up_asp and (ang is None or ang <= up_deg)
            t.upright_now = upright
            t.upright_since, t.upright_last = self._latch(ts, upright, t.upright_since, t.upright_last, gap)
            if t.patient_of:
                t.role = "patient"
            elif t.from_door:
                t.role = "caregiver"
            elif t.upright_since is not None and ts - t.upright_since >= up_s:
                t.role = "caregiver"
            elif t.role != "caregiver":
                t.role = "unknown"

    # ---------------- F. assist (ผู้ดูแลอยู่ใกล้ผู้ป่วย)
    def _update_assist(self, ts: float, visible: List[TrackState]) -> None:
        ac = self.r.get("assist") or {}
        prox = float(ac.get("proximity", 0.5))
        min_s = float(ac.get("min_seconds", 2))
        hold_s = float(ac.get("hold_seconds", 10))
        gap = float(self.r.fall.suspect_gap_tolerance_s)
        for p in visible:
            if p.role != "patient" or p.det is None:
                continue
            x1, y1, x2, y2 = p.det.bbox
            size = max(x2 - x1, y2 - y1)
            m = prox * size
            near = False
            for c in visible:
                if c is p or c.det is None or c.role == "patient":
                    continue
                if not (c.role == "caregiver" or c.upright_now):
                    continue
                if iou(c.det.bbox, p.det.bbox) > 0.7:      # track ซ้ำของคนเดียวกัน
                    continue
                cx1, cy1, cx2, cy2 = c.det.bbox
                if cx2 >= x1 - m and cx1 <= x2 + m and cy2 >= y1 - m and cy1 <= y2 + m:
                    near = True
                    break
            p.assist_since, p.assist_last = self._latch(ts, near, p.assist_since, p.assist_last, gap)
            if p.assist_since is not None and ts - p.assist_since >= min_s:
                p.assisted_until = ts + hold_s

    # ---------------- G. เสี่ยงตกเตียง (ขา/ลำตัวพ้นขอบเตียงขณะผู้ป่วยยังอยู่บนเตียง)
    def _limb_motion(self, ts: float, t: TrackState) -> float:
        det = t.det
        kconf = float(self.r.tracking.keypoint_conf)
        pts = [det.kp(i, kconf) for i in (KP_L_KNEE, KP_R_KNEE, KP_L_ANKLE, KP_R_ANKLE)]
        size = max(det.bbox_w, det.bbox_h)
        if t.limb_prev is not None and all(pts) and all(t.limb_prev):
            d = sum(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 for a, b in zip(pts, t.limb_prev))
            t.limb_motion.append((ts, d / size))
        t.limb_prev = pts if all(pts) else None
        while t.limb_motion and ts - t.limb_motion[0][0] > 1.0:
            t.limb_motion.popleft()
        return sum(m for _, m in t.limb_motion)

    def _check_edge_risk(self, ts: float, t: TrackState) -> Optional[Event]:
        ec = self.r.get("edge_risk") or {}
        if not ec.get("enabled", False) or t.det is None:
            return None
        bid = t.occupant_of
        if bid is None or t.exited or bid not in self.beds:
            return None
        det = t.det
        kconf = float(self.r.tracking.keypoint_conf)
        motion = self._limb_motion(ts, t)
        poly = self.beds[bid].bed.polygon
        edge_m = float(self.r.bed_exit.bed_edge_margin)
        hip_ok = signed_distance(t.hip, poly) <= edge_m          # สะโพกยังอยู่ในเตียง/ติดขอบ

        kind = None
        if hip_ok and not t.assisted(ts):
            lm = float(ec.get("leg_margin", 0.02))
            legs = [det.kp(i, kconf) for i in (KP_L_KNEE, KP_R_KNEE, KP_L_ANKLE, KP_R_ANKLE)]
            if any(p is not None and signed_distance(det.norm(p), poly) > lm for p in legs):
                kind = "legs_over_edge"
            else:
                sh = det.shoulder_px(kconf)
                if sh is not None and signed_distance(det.norm(sh), poly) > float(ec.get("torso_margin", 0.03)):
                    kind = "torso_over_edge"

        gap = float(self.r.fall.suspect_gap_tolerance_s)
        t.risk_since, t.risk_last = self._latch(ts, kind is not None, t.risk_since, t.risk_last, gap)
        if kind is not None:
            t.risk_kind = kind
            t.risk_clear_since = None
        else:
            if t.risk_clear_since is None:
                t.risk_clear_since = ts
            if t.risk_fired and ts - t.risk_clear_since >= float(ec.get("clear_seconds", 5)):
                t.risk_fired = False
                t.risk_kind = None
        if kind is None or t.risk_fired or t.risk_since is None:
            return None
        if ts - t.risk_since < float(ec.get("risk_seconds", 5)):
            return None
        if not self.time_window_fn(ts, ec.get("window_start", "20:00"), ec.get("window_end", "06:00")):
            return None
        t.risk_fired = True
        tags = [kind]
        if motion >= float(ec.get("restless_motion", 0.35)):
            tags.append("restless")
        tags.append("from_bed")
        log.info("[%s] BED_EDGE_RISK bed %s track %s %s motion=%.2f", self.camera_id, bid, t.track_id, kind, motion)
        return Event(
            type="BED_EDGE_RISK", ts=ts, camera_id=self.camera_id, room_name=self.room_name, bed_id=bid,
            confidence=round(t.mean_conf, 3), tags=tags, track_id=t.track_id, bbox=det.bbox,
        )

    # ---------------- C. fall / on-floor
    def _check_fall(self, ts: float, t: TrackState, visible: List[TrackState]) -> List[Event]:
        f = self.r.fall
        det = t.det
        assert det is not None
        kconf = float(self.r.tracking.keypoint_conf)
        hip_px, has_kp = det.hip_px(kconf)

        # history · ใช้ "ขนาดตัว" = ด้านยาวของ bbox เป็นฐานของ drop_ratio
        # (คนยืน = ความสูง bbox ตามสเปก · คนนอนบนเตียง bbox เตี้ย จะไม่ทำให้ขยับนิดเดียวกลายเป็น "ตก")
        cx, cy = (det.bbox[0] + det.bbox[2]) / 2.0, (det.bbox[1] + det.bbox[3]) / 2.0
        t.center_hist.append((ts, cx, cy))
        win = float(f.get("still_seconds", 30))
        while t.center_hist and ts - t.center_hist[0][0] > win:
            t.center_hist.popleft()
        t.history.append((ts, hip_px[1], max(det.bbox_h, det.bbox_w), has_kp))
        hist_s = max(float(self.r.tracking.history_seconds), float(f.drop_window_s))
        while t.history and ts - t.history[0][0] > hist_s:
            t.history.popleft()

        # 1) มุมลำตัว
        angle = None
        torso = det.torso_px(kconf)
        if torso is not None:
            angle = torso_angle_from_vertical(torso[0], torso[1])
        c_angle = angle is not None and angle > float(f.torso_angle_deg)

        # 2) สะโพกตกเร็ว (เทียบเฉพาะ sample ชนิดเดียวกัน kp/fallback)
        for (hts, hy, hh, hkp) in t.history:
            if hts >= ts or ts - hts > float(f.drop_window_s) or hkp != has_kp:
                continue
            if hip_px[1] - hy > float(f.drop_ratio) * hh:
                t.drop_ts = ts
                break
        c_drop = t.drop_ts is not None and ts - t.drop_ts <= float(f.drop_latch_s)

        # 3) bbox กว้าง/สูง
        c_aspect = det.aspect > float(f.aspect_ratio)
        # คนที่ตัวถูกขอบภาพตัด (ยืนไกล ๆ เดินออกนอกภาพ) กรอบจะเตี้ยผิดรูป → นับว่า "นอน" ก็ต่อเมื่อลำตัวเอียงจริงด้วย
        # (เฉพาะกรอบแคบ: คนที่นอนจริงแม้ถูกขอบตัดก็ยังกว้าง)
        if c_aspect and not c_angle and self._at_edge(det) and det.bbox_w < float(f.get("edge_max_width", 0.2)) * det.frame_w:
            c_aspect = False

        t.criteria = (c_angle, c_drop, c_aspect)
        n_crit = int(c_angle) + int(c_drop) + int(c_aspect)
        suspect = n_crit >= int(f.min_criteria)
        lying = suspect or (c_angle and c_aspect) or (angle is None and c_aspect)

        in_bed = hip_in_bed = any(point_in_polygon(t.hip, b.bed.polygon) for b in self.beds.values())
        # ผู้ป่วยของเตียงที่ตัวยังทับเตียงตัวเองเกินครึ่ง = ยังอยู่บนเตียง (ขยับ/พลิกตัว/จุดสะโพกคลาดชั่วขณะ)
        # ถ้าตกเตียงจริง กรอบตัวจะหลุดออกจากเตียง → กลับมาตรวจล้มตามปกติ
        own = self.beds.get(t.patient_of or "")
        if not in_bed and own is not None and self._bed_overlap(det, own.bed.polygon) >= float(f.get("own_bed_overlap", 0.5)):
            in_bed = True
        # ผู้ป่วยที่ตัวยังทับเตียงตัวเองบางส่วน และตลอด ~30 วินาทีที่ผ่านมาไม่ได้ย้ายที่ (กรอบเตียงวาดไม่ครอบ/พลิกตัวอยู่เดิม)
        # = นอนอยู่ที่เดิม ไม่ใช่เพิ่งล้ม · คนที่ล้มจริงจะเคลื่อนที่ออกจากเตียงในช่วงนี้
        if not in_bed and own is not None and self._still_on_bed(ts, t, own.bed.polygon):
            in_bed = True
        if self.zones.floor:
            on_floor_zone = any(point_in_polygon(t.hip, p) for p in self.zones.floor)
        else:
            on_floor_zone = True
        on_rest = any(point_in_polygon(t.hip, p) for p in self.zones.rest)     # เอนบนโซฟา/เก้าอี้ ไม่ใช่ล้ม
        floor_ok = on_floor_zone and not in_bed and not on_rest

        # กรอบใหญ่เกือบเท่าทั้งภาพแต่ไม่เห็นไหล่/สะโพก = มีอะไรบังกล้องหรือโมเดลจับผิด ไม่ใช่คนนอนบนพื้น
        if angle is None and min(det.bbox_w / float(det.frame_w), det.bbox_h / float(det.frame_h)) >= 0.9:
            suspect = lying = False

        # นับเวลาค้างเฉพาะตอนอยู่นอกเตียง/ในพื้นที่ floor (นอนบนเตียงนานๆ ต้องไม่สะสมเวลา)
        gap = float(f.suspect_gap_tolerance_s)
        t.suspect_since, t.suspect_last = self._latch(
            ts, suspect and floor_ok, t.suspect_since, t.suspect_last, gap)
        t.lying_since, t.lying_last = self._latch(
            ts, lying and floor_ok, t.lying_since, t.lying_last, gap)

        events: List[Event] = []
        others = self._others_present(t, visible)
        # ผู้ดูแลกำลังพยุงอยู่และไม่ได้ตกเร็ว (ค่อยๆ ลง/นั่งพื้น) → บันทึกแต่ไม่แจ้งเตือน
        calm_assist = t.assisted(ts) and not c_drop

        if t.fallen is None:
            etype = None
            lying_s = ts - t.lying_since if t.lying_since is not None else 0.0
            if t.suspect_since is not None and ts - t.suspect_since >= float(f.fall_confirm_seconds) and floor_ok:
                # มั่นใจ = เห็นไหล่และสะโพกจริง + โมเดลมั่นใจว่าเป็นคน → แจ้งทันที
                # ไม่มั่นใจ → ตรวจซ้ำจนครบ on_floor_seconds ถ้ายังอยู่ในท่านั้นก็แจ้ง (ไม่มีทางเงียบไปเฉย ๆ)
                sure = angle is not None and det.conf >= float(f.get("sure_conf", 0.0))
                if sure or lying_s >= float(f.on_floor_seconds):
                    etype = "FALL"
                elif t.fall_check_since is None:
                    t.fall_check_since = ts
                    log.info("[%s] track %s maybe fallen — rechecking (conf=%.2f)", self.camera_id, t.track_id, det.conf)
            elif lying_s >= float(f.on_floor_seconds) and floor_ok:
                etype = "ON_FLOOR"
            # ท่าล้มที่สะโพกอยู่นอกเตียง แต่ไม่ถึงเกณฑ์แจ้ง (สั้นเกินไป หรือกรอบตัวยังซ้อนเตียง) → บันทึกเงียบ เดิมทิ้งไปเฉย ๆ
            brief_s = float(f.get("brief_seconds", 0.0))
            # กรอบตัวยังซ้อนเตียง (floor_ok=False) บันทึกเฉพาะตัวที่เพิ่งโผล่มาในท่านี้ · ตัวที่นอนอยู่เดิมไม่บันทึก
            newborn = (t.brief_since or ts) - t.first_seen < 3.0
            beside = (brief_s > 0 and suspect and on_floor_zone and not on_rest and not hip_in_bed
                      and (floor_ok or newborn))
            t.brief_since, t.brief_last = self._latch(ts, beside, t.brief_since, t.brief_last, gap)
            if etype or t.fall_check_since is not None:
                t.brief, t.brief_done = None, True          # มีบันทึกจากทาง FALL/ตรวจซ้ำอยู่แล้ว
            elif t.brief_since is None:
                if t.brief is not None:
                    events.append(self._brief_event(t, visible))
                t.brief_done = False
            elif not t.brief_done:
                if t.brief_last == ts and ts - t.brief_since >= brief_s:
                    t.brief = (t.brief_since, det, t.criteria)
                # ถูกนับว่ายังอยู่บนเตียงแต่ค้างท่านี้นาน → บันทึกเลย ไม่ต้องรอลุก
                if t.brief is not None and not floor_ok and ts - t.brief_since >= float(f.on_floor_seconds):
                    events.append(self._brief_event(t, visible))
                    t.brief_done = True
            checked = t.fall_check_since is not None
            if etype:
                t.fall_check_since = None
            elif checked and t.suspect_since is None and t.lying_since is None:
                t.fall_check_since = None            # ลุก/เปลี่ยนท่าเองก่อนตรวจซ้ำครบ → บันทึกไว้ให้ตรวจ ไม่ส่งเสียง
                events.append(self._fall_event("FALL", ts, t, n_crit, others, repeat=False, extra="unsure"))
            if etype:
                t.fallen = etype
                t.last_alert = ts
                t.not_lying_since = None
                log.info("[%s] %s track %s criteria=%s angle=%s", self.camera_id, etype, t.track_id, t.criteria, angle)
                events.append(self._fall_event(etype, ts, t, n_crit, others, repeat=False, calm_assist=calm_assist,
                                               extra="rechecked" if checked else ""))
        else:
            # ยังอยู่บนพื้นหรือลุกแล้ว
            if lying:
                t.not_lying_since = None
            else:
                if t.not_lying_since is None:
                    t.not_lying_since = ts
                if ts - t.not_lying_since >= float(f.recover_seconds):
                    log.info("[%s] track %s recovered from %s", self.camera_id, t.track_id, t.fallen)
                    t.fallen = None
                    t.suspect_since = t.lying_since = t.drop_ts = None
                    t.not_lying_since = None
                    return events
            if ts - t.last_alert >= float(self.r.alert.repeat_minutes) * 60.0:
                t.last_alert = ts
                events.append(self._fall_event(t.fallen, ts, t, n_crit, others, repeat=True, calm_assist=calm_assist))
        return events

    # ---------------- C2. นอนนิ่งนอกเตียงแต่ตัวตั้งในภาพ (กฎมุมลำตัวแยกจากคนยืนไม่ออก)
    def _check_lying_model(self, ts: float, t: TrackState, visible: List[TrackState]) -> List[Event]:
        c = self.r.get("lying_model") or {}
        det = t.det
        if self.lying_model is None or det is None or not self.beds:
            return []
        own = min(self.beds.values(), key=lambda b: signed_distance(t.hip, b.bed.polygon)).bed.polygon
        if (signed_distance(t.hip, own) <= 0 or self._bed_overlap(det, own) >= 0.5
                or any(point_in_polygon(t.hip, p) for p in self.zones.rest)):
            t.down_hist.clear()
            t.down_done = False
            return []
        if t.down_done or t.fallen is not None or t.fall_check_since is not None:
            return []
        hold = float(c.get("hold_seconds", 8))
        f = features(det, float(self.r.tracking.keypoint_conf))
        t.down_hist.append((ts, (det.bbox[0] + det.bbox[2]) / 2.0, (det.bbox[1] + det.bbox[3]) / 2.0,
                            self.lying_model.score(f) if f else None))
        while t.down_hist and ts - t.down_hist[0][0] > hold + 0.6:
            t.down_hist.popleft()
        h = t.down_hist
        got = [x[3] for x in h if x[3] is not None]
        if len(h) < 4 or ts - h[0][0] < hold * 0.85 or len(got) < 0.7 * len(h):
            return []
        move = max(max(x[1] for x in h) - min(x[1] for x in h), max(x[2] for x in h) - min(x[2] for x in h))
        score = sum(got) / len(got)
        if move > float(c.get("max_move", 0.15)) * max(det.bbox_w, det.bbox_h) or score < float(c.get("min_score", 0.9)):
            return []
        t.down_done = True
        log.info("[%s] track %s lying outside bed? score=%.2f — recorded without alert", self.camera_id, t.track_id, score)
        e = self._fall_event("FALL", ts, t, sum(t.criteria), self._others_present(t, visible), repeat=False, extra="unsure")
        e.tags.insert(1, "lying_model")
        e.confidence = round(score, 3)
        return [e]

    def _lost_while_checking(self, ts: float, visible: List[TrackState]) -> List[Event]:
        """กำลังตรวจซ้ำแล้วตัวหายจากภาพ: คนที่เห็นมาก่อนหรือเพิ่งตกเร็ว → แจ้ง · กรอบที่โผล่แวบเดียว → บันทึกอย่างเดียว."""
        events: List[Event] = []
        for t in self.tracks.values():
            if t.brief is not None and ts - t.last_seen > float(self.r.tracking.track_lost_seconds):
                events.append(self._brief_event(t, visible))      # ท่าล้มสั้น ๆ แล้วหายจากภาพ
            if t.fall_check_since is None or ts - t.last_seen <= float(self.r.tracking.track_lost_seconds):
                continue
            real = t.drop_ts is not None or t.patient_of is not None or t.last_seen - t.first_seen >= 10.0
            t.fall_check_since = None
            events.append(self._fall_event("FALL", ts, t, sum(t.criteria), self._others_present(t, visible),
                                           repeat=False, extra="lost_view" if real else "unsure"))
        return events

    def _brief_event(self, t: TrackState, visible: List[TrackState]) -> Event:
        start, det, criteria = t.brief  # type: ignore[misc]
        t.brief = None
        now_det, now_criteria = t.det, t.criteria
        t.det, t.criteria = det, criteria                          # ใช้กรอบตอนอยู่ในท่าล้ม ไม่ใช่ตอนลุกแล้ว
        e = self._fall_event("FALL", start, t, sum(criteria), self._others_present(t, visible),
                             repeat=False, extra="unsure")
        t.det, t.criteria = now_det, now_criteria
        e.tags.insert(1, "brief")
        log.info("[%s] track %s brief fall posture — recorded without alert", self.camera_id, t.track_id)
        return e

    @staticmethod
    def _at_edge(det: Detection, margin: float = 0.01) -> bool:
        x1, y1, x2, _ = det.bbox
        w, h = float(det.frame_w), float(det.frame_h)
        return x1 <= margin * w or y1 <= margin * h or x2 >= (1.0 - margin) * w

    def _still_on_bed(self, ts: float, t: TrackState, poly) -> bool:
        f = self.r.fall
        win = float(f.get("still_seconds", 30))
        if win <= 0 or t.det is None:
            return False
        x1, y1, x2, y2 = t.det.bbox
        if ts - t.first_seen < win * 0.9 or not t.center_hist or ts - t.center_hist[0][0] < win * 0.8:
            return False                                  # ยังดูไม่นานพอจะบอกว่านิ่ง
        xs = [c[1] for c in t.center_hist]
        ys = [c[2] for c in t.center_hist]
        size = max(x2 - x1, y2 - y1, 1.0)
        moved = max(max(xs) - min(xs), max(ys) - min(ys)) / size
        if moved > float(f.get("still_max_move", 0.25)):
            return False
        return self._bed_overlap(t.det, poly) >= float(f.get("still_min_bed_overlap", 0.25))

    @staticmethod
    def _bed_overlap(det: Detection, poly) -> float:
        """สัดส่วนพื้นที่กรอบตัวที่อยู่ในกรอบเตียง (ประมาณด้วยจุด 8x8)."""
        x1, y1, x2, y2 = det.bbox
        n, hit = 8, 0
        for i in range(n):
            for j in range(n):
                p = det.norm((x1 + (x2 - x1) * (i + 0.5) / n, y1 + (y2 - y1) * (j + 0.5) / n))
                hit += point_in_polygon(p, poly)
        return hit / float(n * n)

    @staticmethod
    def _latch(ts: float, cond: bool, since: Optional[float], last: Optional[float], gap: float):
        if cond:
            return (since if since is not None else ts), ts
        if since is not None and last is not None and ts - last <= gap:
            return since, last
        return None, None

    def _fall_event(
        self, etype: str, ts: float, t: TrackState, n_crit: int, others: bool, repeat: bool, calm_assist: bool = False,
        extra: str = "",
    ) -> Event:
        tags = [extra] if extra else []
        if repeat:
            tags.append("repeat")
        if calm_assist:
            tags.append("assisted")
        elif others:
            tags.append("others_present")
        if t.role == "caregiver":
            tags.append("caregiver")
        # ใครล้ม: AI แยกหน้า/ชุดไม่ได้ → ใช้ "ที่มาของ track" แทน
        #   from_bed  = track เกิดที่ขอบเตียงที่มีคนนอน (= ผู้ป่วยเตียงนั้น)
        #   from_door = เดินเข้ามาทางประตู (น่าจะเป็นเจ้าหน้าที่/ญาติ) · ต้องวาด door zone
        #   unknown_person = track ขาดช่วง/เกิดกลางห้อง ระบุไม่ได้
        if t.patient_of:
            tags.append("from_bed")
        elif t.from_door:
            tags.append("from_door")
        else:
            tags.append("unknown_person")
        crit_names = [n for n, c in zip(("torso_angle", "hip_drop", "aspect"), t.criteria) if c]
        tags.extend(crit_names)
        conf = (t.det.conf if t.det else 0.0) * max(n_crit, 1) / 3.0
        return Event(
            type=etype, ts=ts, camera_id=self.camera_id, room_name=self.room_name,
            bed_id=t.patient_of or self._nearest_bed(t.hip), confidence=round(conf, 3), tags=tags,
            track_id=t.track_id, bbox=t.det.bbox if t.det else None, repeat=repeat,
            suppress_alert=calm_assist or extra == "unsure",
        )

    def _nearest_bed(self, p: Point) -> Optional[str]:
        best, best_d = None, 1e9
        for bid, bs in self.beds.items():
            d = signed_distance(p, bs.bed.polygon)
            if d < best_d:
                best, best_d = bid, d
        return best

    # ---------------- D. cooldown
    def _pass_cooldown(self, e: Event) -> bool:
        if e.repeat:
            return True
        # ไม่กลับเตียง: นับแยกเตียง — แจ้งครั้งเดียวต่อการลุก ถ้าถูกกลืนเพราะเตียงข้าง ๆ จะไม่แจ้งอีกเลย
        key = "%s:%s" % (e.type, e.bed_id) if e.type == "NOT_RETURNED" else e.type
        if "unsure" in e.tags:
            key += ":unsure"                 # เหตุที่ไม่ส่งเสียงต้องไม่ไปกลืนการล้มจริงที่ตามมา
        wait = float(self.r.alert.cooldown_seconds)
        if "lying_model" in e.tags:
            key += ":lying"
            wait = max(wait, 300.0)
        if "brief" in e.tags:
            key += ":brief"                  # บันทึกท่าชั่วครู่: กล้องละไม่เกิน 1 รายการต่อ 5 นาที กันรายการท่วมหน้าเว็บ
            wait = max(wait, 300.0)
        last = self._last_emit.get(key)
        if last is not None and e.ts - last < wait:
            log.info("[%s] %s suppressed by cooldown", self.camera_id, e.type)
            return False
        self._last_emit[key] = e.ts
        return True
