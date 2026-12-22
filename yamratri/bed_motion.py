"""จับการขยับบนเตียงจากภาพ (OpenCV) — ใช้ตอนที่ YOLO มองไม่เห็นตัวเพราะผ้าห่มคลุม.

กล้องมองทะลุผ้าห่มไม่ได้ โมดูลนี้จึงดูสองอย่างที่เห็นได้จริงจากผิวผ้า:

1. ผ้าบนเตียงขยับแบบไหน
   - ขยับสะสมหลายวินาทีในช่วงสั้น ๆ  → "moving" น่าจะมีร่างกายขยับอยู่ข้างใต้
   - ขยับแวบเดียวแล้วนิ่ง            → "shift"  ผ้าเลื่อนหรือยุบตัวเอง
2. ข้างเตียงมีอะไรเพิ่มจากตอนปกติไหม (เทียบกับภาพที่จำไว้) ติดขอบเตียงและค้างครบเวลา → COVERED_EDGE
   - ส่วนที่พ้นขอบยังขยับอยู่        → tag "over_moving" อาจเป็นขาใต้ผ้าห่ม
   - ส่วนที่พ้นขอบนิ่ง               → tag "over_still"  อาจเป็นชายผ้าห่มหรือของวางข้างเตียง (นับแยก)

สิ่งที่แยกไม่ได้: ขาที่พาดออกมาแล้วนิ่งสนิทกับชายผ้าห่ม · พัดลมเป่าผ้าห่มกับคนขยับ · การหายใจ (เล็กเกินไป)
"still" จึงแปลว่า "ไม่เห็นการขยับ" เท่านั้น ห้ามแปลว่าผู้ป่วยปลอดภัย

ภาพใช้คำนวณในหน่วยความจำเท่านั้น ผลลัพธ์มีแค่ตัวเลข ข้อความ และช่องสี่เหลี่ยมหยาบ ๆ
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import Bed, Section, Zones
from .geometry import point_in_polygon
from .rules import RulesEngine, in_time_window
from .types import Detection, Event

log = logging.getLogger(__name__)

GRID_COLS, GRID_ROWS = 32, 24          # ช่องแสดงผลทั้งภาพ — หยาบพอที่จะไม่เห็นว่าเป็นใคร

STATE_TH = {
    "light": "แสงเปลี่ยน รอภาพนิ่ง",
    "blocked": "มีคนบังเตียง",
    "moving": "ขยับตัว",
    "moving_covered": "ขยับใต้ผ้าห่ม",
    "shift": "ขยับสั้น ๆ",
    "still": "ไม่เห็นการขยับ",
}


@dataclass
class _BedView:
    """สิ่งที่จำไว้ต่อเตียง."""

    bed: Bed
    inside: np.ndarray                              # พื้นที่เตียง
    band: np.ndarray                                # แถบรอบเตียงด้านนอก
    rim: np.ndarray                                 # ส่วนของแถบที่ชิดเตียง — สิ่งที่พ้นออกมาจากเตียงต้องแตะตรงนี้
    active: Deque[Tuple[float, float]] = field(default_factory=deque)          # (ts, วินาทีที่ขยับ)
    minutes: Deque[List[float]] = field(default_factory=lambda: deque(maxlen=60))  # [นาทีที่, วินาทีที่ขยับ]
    last_motion: Optional[float] = None
    first_seen: Optional[float] = None
    present_until: float = 0.0                      # เห็นร่างกายขยับ → ถือว่ามีคนบนเตียงจนถึงเวลานี้
    others_last: float = -1e9
    over_since: Optional[float] = None
    over_last: Optional[float] = None
    over_moved: Optional[float] = None
    over_motion_s: float = 0.0
    over_fired: bool = False
    last_emit: float = -1e9


class BedMotionMonitor:
    """ดูการขยับของทุกเตียงในกล้อง 1 ตัว · เรียก ``process`` ต่อจาก ``RulesEngine.process`` ทุกเฟรม."""

    def __init__(self, camera_id: str, room_name: str, zones: Zones, rules: Section,
                 time_window_fn=in_time_window) -> None:
        self.camera_id = camera_id
        self.room_name = room_name
        self.zones = zones
        self.r = rules
        self.c: Dict[str, Any] = rules.get("bed_motion") or {}
        self.enabled = bool(self.c.get("enabled", False)) and bool(zones.beds)
        self.time_window_fn = time_window_fn
        self._views: Dict[str, _BedView] = {}
        self._shape: Tuple[int, int] = (0, 0)       # (h, w) ของภาพย่อ
        self._scale = 1.0                           # ภาพย่อ / ภาพจริง
        self._skip = np.zeros((0, 0), bool)         # โซน "ไม่ใช่คน"
        self._frames: Deque[Tuple[float, np.ndarray, np.ndarray, Dict[str, np.ndarray]]] = deque()
        self._bg: Optional[np.ndarray] = None       # ภาพข้างเตียงตอนปกติ
        self._bg_ok = np.zeros((0, 0), bool)
        self._samples: List[np.ndarray] = []
        self._learn_from: Optional[float] = None
        self._settle_until = -1e9
        self._prev_ts: Optional[float] = None
        self._summary: Dict[str, Dict[str, Any]] = {}

    def _f(self, key: str, default: float) -> float:
        return float(self.c.get(key, default))

    def summary(self) -> Dict[str, Dict[str, Any]]:
        """สถานะล่าสุดต่อเตียง (สร้าง dict ใหม่ทุกเฟรม — thread อื่นอ่านได้)."""
        return self._summary

    def risk_summary(self) -> List[Dict[str, Any]]:
        """เตียงที่มีสิ่งพ้นขอบค้างครบเวลาแล้ว (รูปแบบเดียวกับ RulesEngine.risk_summary)."""
        return [{"track": -1, "kind": m["over_kind"], "bed": bid, "seconds": m["over_seconds"]}
                for bid, m in self._summary.items() if m["over_fired"]]

    # ---------------------------------------------------------------- main
    def process(self, ts: float, frame: np.ndarray, dets: Sequence[Detection], engine: RulesEngine) -> List[Event]:
        if not self.enabled:
            return []
        gray = self._shrink(frame)
        if self._shape != gray.shape:
            self._setup(gray.shape)
        dt = 0.0 if self._prev_ts is None else ts - self._prev_ts
        self._prev_ts = ts
        if dt < 0 or dt > self._f("max_gap_seconds", 5):    # กล้องหลุดแล้วกลับมา: อย่าเทียบกับภาพก่อนหลุด
            self._frames.clear()
            dt = 0.0

        people = self._mask(d.bbox for d in dets)
        split = {bid: self._split(v, dets, engine) for bid, v in self._views.items()}
        hides = {bid: self._mask(d.bbox for d in others) for bid, (_, others) in split.items()}

        ref = self._reference(ts)
        moved = self._moved(gray, people, ref)
        if moved is None:
            log.info("[%s] bed motion: light changed, learning the bedside again", self.camera_id)
            self._forget(ts)
            moved, ref = np.zeros(gray.shape, bool), None
        self._frames.append((ts, gray, people, hides))
        changed, level_gray = self._changed(ts, gray, people)

        events: List[Event] = []
        out: Dict[str, Dict[str, Any]] = {}
        keep = people.copy()                                # ห้ามกลืนสิ่งที่กำลังพ้นขอบ/คน เข้าไปในภาพปกติ
        for bid, v in self._views.items():
            patient, others = split[bid]
            hide = hides[bid]
            mv = moved & ~hide & ~ref[3][bid] if ref is not None else moved
            ev, info, over = self._bed(ts, dt, v, mv, changed & ~hide, hide, patient, others, level_gray, engine)
            keep |= over
            out[bid] = info
            if ev is not None:
                events.append(ev)
        self._adapt(dt, level_gray, keep)
        self._summary = out
        return events

    # ---------------------------------------------------------------- one bed
    def _bed(self, ts: float, dt: float, v: _BedView, moved: np.ndarray, changed: np.ndarray, hide: np.ndarray,
             patient: List[Detection], others: List[Detection], gray: np.ndarray, engine: RulesEngine):
        bid = v.bed.bed_id
        bs = engine.beds.get(bid)
        area = max(1, int(v.inside.sum()))
        if v.first_seen is None:
            v.first_seen = ts
        near = bool((hide & (v.inside | v.band)).any())     # มีคนอื่นอยู่ข้างเตียง
        if near:
            v.others_last = ts
        alone = ts - v.others_last > self._f("others_hold_seconds", 10)

        # ---- 1) ผ้าบนเตียงขยับแบบไหน
        ratio = float((moved & v.inside).sum()) / area
        settling = ts < self._settle_until
        blocked = float((hide & v.inside).sum()) / area > self._f("blocked_ratio", 0.5)
        now_moving = ratio >= self._f("motion_min_ratio", 0.01) and not settling and not blocked
        if now_moving:
            v.last_motion = ts
            v.active.append((ts, dt))
            self._count_minute(ts, dt, v)
        while v.active and ts - v.active[0][0] > self._f("window_seconds", 20):
            v.active.popleft()
        active_s = sum(a for _, a in v.active)
        body = active_s >= self._f("body_seconds", 5)
        seen = any(d.torso_px(float(self.r.tracking.keypoint_conf)) is not None for d in patient)
        if body and alone:
            v.present_until = ts + float(self.r.bed.occupancy_hold_minutes) * 60.0
            if bs is not None and bs.occupied and bs.away_since is None:
                bs.last_presence = ts                       # ยังมีคนขยับอยู่บนเตียง แม้ YOLO ไม่เห็นตัว
        present = bool(bs is not None and bs.occupied) or ts < v.present_until

        if settling:
            state = "light"
        elif blocked:
            state = "blocked"
        elif body:
            state = "moving"
        elif v.active and (now_moving or ts - v.active[-1][0] < 3):
            state = "shift"
        else:
            state = "still"
        label = STATE_TH["moving_covered" if state == "moving" and present and not seen else state]

        # ---- 2) มีอะไรพ้นขอบเตียงค้างอยู่ไหม
        ev, over = self._edge(ts, dt, v, moved, changed, area, present, near, gray, engine)
        over_s = int(ts - v.over_since) if v.over_since is not None else 0
        info = {
            "state": state, "label": label, "seen": seen, "present": present, "others": near,
            "level": round(min(1.0, ratio / self._f("full_scale_ratio", 0.15)), 2),
            "active_seconds": round(active_s, 1),
            "still_seconds": int(ts - (v.last_motion if v.last_motion is not None else v.first_seen)),
            "edge_ready": self._bg is not None,
            "over": v.over_since is not None, "over_seconds": over_s, "over_fired": v.over_fired,
            "over_kind": self._over_kind(v) if v.over_since is not None else "",
            "minutes": self._minutes(ts, v),
            "cells": self._cells(moved & v.inside, "move") + self._cells(over, "over"),
        }
        return ev, info, over

    def _over_kind(self, v: _BedView) -> str:
        return "over_moving" if v.over_motion_s >= self._f("over_motion_seconds", 2) else "over_still"

    def _edge(self, ts: float, dt: float, v: _BedView, moved: np.ndarray, changed: np.ndarray, area: int,
              present: bool, near: bool, gray: np.ndarray, engine: RulesEngine):
        none = np.zeros(changed.shape, bool)
        over, box = none, None
        if self._bg is not None and present:
            n, lab, stats, _ = cv2.connectedComponentsWithStats((changed & v.band).astype(np.uint8), connectivity=8)
            for i in range(1, n):
                comp = lab == i
                if stats[i, cv2.CC_STAT_AREA] >= self._f("over_min_ratio", 0.02) * area and bool((comp & v.rim).any()):
                    over = over | comp
        found = bool(over.any())
        if found:
            ys, xs = np.nonzero(over)
            box = tuple(float(a) / self._scale for a in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
            if v.over_since is None:
                v.over_since, v.over_motion_s, v.over_moved, v.over_fired = ts, 0.0, None, False
            v.over_last = ts
            # ช่วงแรกคือจังหวะที่ผ้าหรือขากำลังเลื่อนออกมา ยังบอกอะไรไม่ได้ → เริ่มนับการขยับหลังจากนั้น
            if ts - v.over_since > self._f("over_settle_seconds", 4) and \
                    float((moved & over).sum()) >= self._f("over_motion_ratio", 0.1) * float(over.sum()):
                v.over_motion_s += dt
                v.over_moved = ts
        elif v.over_since is not None and v.over_last is not None:
            if ts - v.over_last <= self._f("over_gap_seconds", 2):      # หายไปแวบเดียว ยังนับเวลาต่อ
                return None, over
            v.over_since = v.over_last = None
            v.over_fired = False
        if not found or v.over_since is None:
            return None, over

        # ของที่ค้างนิ่งอยู่นานมาก = ฉากเปลี่ยนไปแล้ว (เช่นย้ายเก้าอี้) → จำเป็นภาพปกติใหม่
        if ts - max(v.over_since, v.over_moved or 0.0) >= self._f("absorb_minutes", 10) * 60.0:
            assert self._bg is not None
            self._bg[over] = gray[over]
            v.over_since = v.over_last = None
            v.over_fired = False
            return None, none

        if v.over_fired or ts - v.over_since < self._f("over_seconds", 20):
            return None, over
        if not self.time_window_fn(ts, self.c.get("window_start", "20:00"), self.c.get("window_end", "06:00")):
            return None, over
        v.over_fired = True
        bid = v.bed.bed_id
        if any(t.risk_fired and t.occupant_of == bid for t in engine.tracks.values()):
            return None, over                                # YOLO เห็นขา/ลำตัวและแจ้ง BED_EDGE_RISK ไปแล้ว
        if ts - v.last_emit < float(self.r.alert.cooldown_seconds):
            return None, over
        v.last_emit = ts
        tags = [self._over_kind(v)] + (["others_present"] if near else [])
        log.info("[%s] COVERED_EDGE bed %s %s", self.camera_id, bid, tags)
        return Event(type="COVERED_EDGE", ts=ts, camera_id=self.camera_id, room_name=self.room_name, bed_id=bid,
                     tags=tags, bbox=box), over

    # ---------------------------------------------------------------- who is who
    def _split(self, v: _BedView, dets: Sequence[Detection], engine: RulesEngine):
        """แยกคนในภาพเป็น (คนบนเตียงนี้, คนอื่น)."""
        kconf = float(self.r.tracking.keypoint_conf)
        patient, others = [], []
        for d in dets:
            t = engine.tracks.get(d.track_id)
            on_bed = point_in_polygon(d.norm(d.hip_px(kconf)[0]), v.bed.polygon)
            if t is not None and (t.role == "caregiver" or t.from_door):
                on_bed = False
            elif t is not None and t.occupant_of == v.bed.bed_id and not t.exited:
                on_bed = True
            (patient if on_bed else others).append(d)
        return patient, others

    # ---------------------------------------------------------------- pictures
    def _shrink(self, frame: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        w = int(self._f("work_width", 320))
        self._scale = w / float(g.shape[1])
        g = cv2.resize(g, (w, max(1, int(round(g.shape[0] * self._scale)))), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)

    def _setup(self, shape: Tuple[int, int]) -> None:
        h, w = self._shape = shape

        def fill(poly) -> np.ndarray:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.array([[int(x * w), int(y * h)] for x, y in poly], np.int32)], 1)
            return m

        def grow(m: np.ndarray, px: int) -> np.ndarray:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
            return cv2.dilate(m, k).astype(bool)

        self._skip = np.zeros((h, w), bool)
        for p in self.zones.ignore:
            self._skip |= fill(p).astype(bool)
        beds = {b.bed_id: fill(b.polygon) for b in self.zones.beds}
        gap = max(1, int(round(self._f("edge_gap", 0.01) * w)))      # กรอบที่วาดไม่ตรงขอบเตียงเป๊ะ เว้นไว้นิดหนึ่ง
        reach = gap + max(4, int(round(self._f("edge_band", 0.08) * w)))
        self._views = {}
        for b in self.zones.beds:
            m = beds[b.bed_id]
            band = grow(m, reach) & ~grow(m, gap) & ~self._skip
            for other, om in beds.items():
                if other != b.bed_id:
                    band &= ~om.astype(bool)
            self._views[b.bed_id] = _BedView(b, m.astype(bool) & ~self._skip, band, grow(m, gap + 3) & band)
        self._forget(None)

    def _forget(self, ts: Optional[float]) -> None:
        """ล้างภาพที่จำไว้ แล้วเริ่มจำใหม่ (ตอนเริ่ม / เปิดปิดไฟ / กล้องสลับโหมดกลางคืน)."""
        self._frames.clear()
        self._bg, self._samples, self._learn_from = None, [], None
        self._bg_ok = np.zeros(self._shape, bool)
        if ts is not None:
            self._settle_until = ts + self._f("settle_seconds", 5)
        for v in self._views.values():
            v.active.clear()
            v.over_since = v.over_last = None
            v.over_fired = False

    def _mask(self, boxes: Iterable[Tuple[float, float, float, float]]) -> np.ndarray:
        """พื้นที่ที่คนบังอยู่ (ขยายนิดหนึ่งเผื่อเงาและแขน)."""
        m = np.zeros(self._shape, bool)
        pad = int(round(self._f("person_pad", 0.02) * self._shape[1]))
        for box in boxes:
            x1, y1, x2, y2 = (int(a * self._scale) for a in box)
            m[max(0, y1 - pad):max(0, y2 + pad + 1), max(0, x1 - pad):max(0, x2 + pad + 1)] = True
        return m

    def _reference(self, ts: float):
        """เฟรมเมื่อราว compare_seconds ก่อน — เทียบไกลกว่าเฟรมติดกัน จะได้เห็นการขยับช้า ๆ ด้วย."""
        keep = self._f("compare_seconds", 1.0) + 0.05
        while len(self._frames) > 1 and ts - self._frames[0][0] > keep:
            self._frames.popleft()
        return self._frames[0] if self._frames else None

    def _moved(self, gray: np.ndarray, people: np.ndarray, ref) -> Optional[np.ndarray]:
        """pixel ที่เปลี่ยนจากเฟรมอ้างอิง · None = เปลี่ยนเกือบทั้งภาพ (เปิดปิดไฟ / กล้องขยับ)."""
        if ref is None:
            return np.zeros(gray.shape, bool)
        free = ~(people | ref[2] | self._skip)
        diff = gray - ref[1]
        if free.sum() < 0.1 * free.size:
            free = np.ones(gray.shape, bool)
        shift = float(np.median(diff[free]))
        m = np.abs(diff - shift) > self._f("motion_pixel_diff", 10)
        if abs(shift) > self._f("light_shift", 20) or float(m[free].mean()) > self._f("light_ratio", 0.35):
            return None
        return self._clean(m & ~self._skip)

    @staticmethod
    def _clean(m: np.ndarray) -> np.ndarray:
        return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

    def _changed(self, ts: float, gray: np.ndarray, people: np.ndarray):
        """(pixel ที่ต่างจากภาพปกติข้างเตียง, ภาพที่ปรับความสว่างให้เท่าภาพปกติแล้ว)."""
        nothing = np.zeros(gray.shape, bool)
        if self._bg is None:
            if ts < self._settle_until:
                return nothing, gray
            if self._learn_from is None:
                self._learn_from = ts
            self._samples.append(np.where(people, np.nan, gray).astype(np.float32))
            limit = int(self._f("learn_frames", 30))
            if len(self._samples) > limit:                   # เฉลี่ยทั้งช่วง ไม่ใช่เฉพาะท้ายช่วง
                self._samples = self._samples[::2]
            if ts - self._learn_from < self._f("learn_seconds", 10):
                return nothing, gray
            stack = np.stack(self._samples)
            self._bg_ok = ~np.isnan(stack).all(axis=0)
            stack[:, ~self._bg_ok] = 0.0
            self._bg = np.nanmedian(stack, axis=0).astype(np.float32)
            self._samples = []
        free = self._bg_ok & ~people
        if free.sum() > 0.1 * free.size:
            gray = gray - float(np.median((gray - self._bg)[free]))
        m = (np.abs(gray - self._bg) > self._f("edge_pixel_diff", 18)) & self._bg_ok
        return self._clean(m), gray

    def _adapt(self, dt: float, gray: np.ndarray, keep: np.ndarray) -> None:
        """ปรับภาพปกติช้า ๆ ตามแสงที่ค่อย ๆ เปลี่ยน (เว้นคนและสิ่งที่กำลังพ้นขอบเตียง)."""
        if self._bg is None:
            return
        fresh = ~self._bg_ok & ~keep                         # จุดที่เพิ่งเห็นครั้งแรก (ตอนเริ่มมีคนบัง)
        self._bg[fresh] = gray[fresh]
        self._bg_ok |= fresh
        a = min(1.0, dt / max(1.0, self._f("adapt_seconds", 120)))
        free = ~keep
        self._bg[free] += a * (gray[free] - self._bg[free])

    # ---------------------------------------------------------------- for the dashboard
    @staticmethod
    def _count_minute(ts: float, dt: float, v: _BedView) -> None:
        m = int(ts // 60)
        if not v.minutes or v.minutes[-1][0] != m:
            v.minutes.append([m, 0.0])
        v.minutes[-1][1] += dt

    @staticmethod
    def _minutes(ts: float, v: _BedView, n: int = 30) -> List[int]:
        """วินาทีที่ขยับในแต่ละนาที ย้อนหลัง n นาที (ช่องสุดท้าย = นาทีนี้)."""
        now = int(ts // 60)
        by = {int(m): s for m, s in v.minutes}
        return [int(round(min(60.0, by.get(now - i, 0.0)))) for i in range(n - 1, -1, -1)]

    def _cells(self, m: np.ndarray, kind: str) -> List[Tuple[float, float, float, float, str]]:
        """ย่อ mask เป็นช่องหยาบ (x, y, กว้าง, สูง แบบ 0–1) สำหรับวาดบนโหมดเส้นแกน — ไม่มี pixel จริง."""
        if not m.any():
            return []
        grid = cv2.resize(m.astype(np.float32), (GRID_COLS, GRID_ROWS), interpolation=cv2.INTER_AREA)
        w, h = 1.0 / GRID_COLS, 1.0 / GRID_ROWS
        return [(float(x) * w, float(y) * h, w, h, kind) for y, x in zip(*np.nonzero(grid > 0.2))]
