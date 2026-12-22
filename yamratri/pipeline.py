"""CameraPipeline — inference → rules → recorder / DB / alerter ของกล้อง 1 ตัว.

ใช้ร่วมกันทั้ง live (RTSP) และ replay (ไฟล์วิดีโอ) เพื่อให้ทดสอบด้วยเส้นทางโค้ดเดียวกัน
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional, Protocol

import cv2
import numpy as np

from .alerter import AlertDispatcher
from .bed_motion import BedMotionMonitor
from .bed_scene import BedScenes
from .capture import FramePacket
from .config import Section, Zones
from .db import EventDB
from .overlay import annotate
from .recorder import Recorder
from .rules import RulesEngine
from .skeleton_view import encode_jpeg, fit_width, render_message, render_skeleton
from .types import Detection, Event

log = logging.getLogger(__name__)


class Estimator(Protocol):
    backend: str

    def infer(self, frame: np.ndarray) -> List[Detection]: ...


class CameraPipeline:
    def __init__(
        self,
        camera_id: str,
        room_name: str,
        zones: Zones,
        rules: Section,
        estimator: Estimator,
        recorder: Optional[Recorder] = None,
        db: Optional[EventDB] = None,
        dispatcher: Optional[AlertDispatcher] = None,
        mode: str = "shadow",
        keep_preview: bool = True,
        collector: Optional[Any] = None,
    ) -> None:
        self.camera_id = camera_id
        self.room_name = room_name
        self.zones = zones
        self.rules = rules
        self.estimator = estimator
        self.engine = RulesEngine(camera_id, room_name, zones, rules)
        self.bed_motion = BedMotionMonitor(camera_id, room_name, zones, rules)
        self.bed_scenes = BedScenes(camera_id, zones, rules)
        self.recorder = recorder
        self.db = db
        self.dispatcher = dispatcher
        self.mode = mode
        self.keep_preview = keep_preview
        self.collector = collector
        self.last_seq = -1
        self.fps = 0.0
        self.infer_ms = 0.0
        self.frames = 0
        self.last_ts: Optional[float] = None
        self.last_events: List[Event] = []
        self.last_dets: List[Detection] = []
        self._preview_lock = threading.Lock()
        self._preview: Optional[np.ndarray] = None          # ภาพจริง + overlay (ดูได้เมื่อปลดล็อกเท่านั้น)
        self._preview_skel: Optional[np.ndarray] = None     # โหมดเส้นแกน (ค่าเริ่มต้นของ dashboard)
        self._preview_seq = 0                                # นับเฟรมที่เก็บไว้ดู · เฟรมเดิม = ใช้ JPEG เดิม ไม่วาด/บีบซ้ำ
        self._preview_cond = threading.Condition(self._preview_lock)
        self._jpeg_cache: Dict[tuple, Any] = {}              # key → (เลขเฟรมของภาพ, jpeg)
        self._watch = {"skel": 0.0, "bare": 0.0}             # มีคนเปิดดูโหมดนี้ถึงเวลาไหน — ไม่มีคนดู = ไม่วาดภาพทุกเฟรม (ประหยัด CPU ให้ AI)
        self._skel_seq = -1
        self._bare_seq = -1
        self._preview_bare: Optional[np.ndarray] = None     # เส้นแกนที่ไม่มีตัวหนังสือ (หน้าภาพรวม/เรียลไทม์แสดงสถานะข้างภาพ)
        self._prev_step_t: Optional[float] = None

    # ---------------------------------------------------------- frames
    def step(self, pkt: FramePacket) -> List[Event]:
        """ประมวลผล 1 เฟรม · คืน event ที่เกิดขึ้น."""
        self.last_seq = pkt.seq
        t0 = time.perf_counter()
        dets = self.engine.drop_ignored(self.estimator.infer(pkt.frame))   # ไม่นับ ไม่วาด ไม่เก็บ
        self.infer_ms = 0.9 * self.infer_ms + 0.1 * (time.perf_counter() - t0) * 1000 if self.frames else \
            (time.perf_counter() - t0) * 1000
        events = self.engine.process(pkt.ts, dets)
        try:
            events = events + self.bed_motion.process(pkt.ts, pkt.frame, dets, self.engine)
        except Exception:  # noqa: BLE001 — ส่วนเสริมพังต้องไม่ทำให้การแจ้งเตือนล้มหยุด
            log.exception("[%s] bed motion failed", self.camera_id)
        try:
            self.bed_scenes.update(pkt.ts, dets, self.engine, self.bed_motion.summary())
        except Exception:  # noqa: BLE001 — ป้ายสถานการณ์เป็นส่วนเสริม ห้ามกระทบการเฝ้า
            log.exception("[%s] bed scenes failed", self.camera_id)
        self.last_dets = dets
        self.last_ts = pkt.ts
        self.frames += 1

        # fps ที่ประมวลผลได้จริง (เทียบกับเวลาของเฟรม)
        if self._prev_step_t is not None and pkt.ts > self._prev_step_t:
            inst = 1.0 / (pkt.ts - self._prev_step_t)
            self.fps = inst if self.fps == 0 else 0.9 * self.fps + 0.1 * inst
        self._prev_step_t = pkt.ts

        if self.recorder is not None:
            self.recorder.add_frame(self.camera_id, pkt.ts, pkt.frame)
        if self.collector is not None:
            self.collector.add(self.camera_id, pkt.ts, pkt.frame, dets, self.engine,
                               float(self.rules.tracking.keypoint_conf))

        if self.keep_preview:
            h, w = pkt.frame.shape[:2]
            now = time.time()
            # วาดภาพเส้นแกนเฉพาะโหมดที่มีคนเปิดดูอยู่ (เว็บขอภาพทุกไม่กี่ร้อยมิลลิวินาที ค้างไว้ ~15 วินาทีหลังคนสุดท้ายปิด)
            skel = self.skeleton(w, h, dets, pkt.ts) if now < self._watch["skel"] else None
            bare = self.skeleton(w, h, dets, pkt.ts, captions=False) if now < self._watch["bare"] else None
            with self._preview_cond:
                seq = self._preview_seq + 1
                self._preview = pkt.frame        # อ้างอิงเฟรมล่าสุด — วาด overlay เมื่อมีคนปลดล็อกขอดูเท่านั้น
                if skel is not None:
                    self._preview_skel, self._skel_seq = skel, seq
                if bare is not None:
                    self._preview_bare, self._bare_seq = bare, seq
                self._preview_seq = seq
                self._preview_cond.notify_all()
        for e in events:
            snap = self.annotate(pkt.frame, dets, pkt.ts, highlight=e.track_id, header_extra=e.type)
            skel_snap = self.skeleton(pkt.frame.shape[1], pkt.frame.shape[0], dets, pkt.ts,
                                      highlight=e.track_id, event_label=e.type_th)
            self.handle_event(e, snap, skel_snap)
        self.last_events = events
        return events

    def annotate(self, frame: np.ndarray, dets: List[Detection], ts: float,
                 highlight: Optional[int] = None, header_extra: str = "") -> np.ndarray:
        room = "room %s  " % self.room_name if self.room_name.isascii() else ""   # cv2 วาดตัวอักษรไทยไม่ได้
        header = "%s %s %.1f fps  %s" % (self.camera_id, room, self.fps, header_extra)
        return annotate(frame, dets, self.zones, self.engine.bed_status(), self.engine.track_flags(),
                        header=header, ts=ts, kp_conf=float(self.rules.tracking.keypoint_conf), highlight=highlight)

    def skeleton(self, w: int, h: int, dets: List[Detection], ts: float, highlight: Optional[int] = None,
                 event_label: str = "", captions: bool = True) -> np.ndarray:
        """ภาพโหมดเส้นแกน (พื้นดำ) — ขัดข้อง → จอดำพร้อมข้อความ ไม่สลับไปภาพจริงเอง."""
        try:
            return render_skeleton(w, h, dets, self.zones, self.engine.bed_status(), self.engine.track_levels(ts),
                                   ts=ts, room=self.room_name, kp_conf=float(self.rules.tracking.keypoint_conf),
                                   highlight=highlight, event_label=event_label,
                                   bed_motion=self.bed_motion.summary(), captions=captions)
        except Exception:  # noqa: BLE001
            log.exception("[%s] skeleton view failed", self.camera_id)
            return render_message(w, h, "โหมดเส้นแกนขัดข้อง — ไม่แสดงภาพ", ts)

    def set_room_name(self, name: str) -> None:
        """เปลี่ยนชื่อห้องระหว่างรัน (ไม่รีเซ็ตสถานะเตียง/คน)."""
        self.room_name = self.engine.room_name = self.bed_motion.room_name = name

    def set_zones(self, zones: Zones) -> None:
        """โหลดโซนเตียงใหม่ระหว่างรัน (สร้าง RulesEngine ใหม่ — สถานะ track เริ่มใหม่)."""
        self.engine = RulesEngine(self.camera_id, self.room_name, zones, self.rules)
        self.bed_motion = BedMotionMonitor(self.camera_id, self.room_name, zones, self.rules)
        self.bed_scenes = BedScenes(self.camera_id, zones, self.rules)
        self.zones = zones

    def raw_jpeg(self, quality: int = 80) -> Optional[bytes]:
        """เฟรมจริงล่าสุดไม่มี overlay — ใช้กับหน้าวาดกรอบเตียงเท่านั้น (ต้องปลดล็อกภาพจริง)."""
        with self._preview_lock:
            frame = self._preview
        return encode_jpeg(frame, quality) if frame is not None else None

    def preview_jpeg(self, quality: int = 70, real: bool = False, width: int = 0, plain: bool = False,
                     bare: bool = False) -> Optional[bytes]:
        """ค่าเริ่มต้น = โหมดเส้นแกน · ``real=True`` (ต้องผ่านการปลดล็อกที่ dashboard) = ภาพจริง + overlay.

        ``bare`` = เส้นแกนที่ไม่มีตัวหนังสือในภาพ (มีผลเฉพาะโหมดเส้นแกน) ·
        ``width`` > 0 → ย่อภาพให้กว้างไม่เกินค่านี้ (หน้าเรียลไทม์ใช้ภาพเล็ก เปิดดูผ่านเน็ตช้าได้)."""
        key = (bool(real), bool(plain), bool(bare), int(width), int(quality))
        kind = "bare" if bare else "skel"
        with self._preview_cond:
            if not real:
                # โหมดเส้นแกน: บอกให้ pipeline เริ่มวาดโหมดนี้ · ถ้ายังไม่มีภาพสด (เพิ่งเปิดดู) รอเฟรมถัดไปไม่เกิน 1 วินาที
                self._watch[kind] = time.time() + 15.0
                have = lambda: (self._bare_seq if bare else self._skel_seq) >= self._preview_seq - 2  # noqa: E731
                if not have() and self._preview is not None:
                    self._preview_cond.wait_for(have, timeout=1.0)
                img = self._preview_bare if bare else self._preview_skel
                seq = self._bare_seq if bare else self._skel_seq
            else:
                img, seq = self._preview, self._preview_seq
            hit = self._jpeg_cache.get(key)
            if hit is not None and hit[0] == seq:
                return hit[1]
        if img is None:
            if real or self._preview is None:
                return None
            # กล้องไม่ส่งเฟรมใหม่ภายใน 1 วินาที (ภาพค้าง/กล้องหลุด) → วาดจากเฟรมล่าสุดตรงนี้เลย ไม่ใส่แคช
            h, w = self._preview.shape[:2]
            img, seq = self.skeleton(w, h, self.last_dets, self.last_ts or 0.0, captions=not bare), -1
        if real and not plain:
            img = self.annotate(img, self.last_dets, self.last_ts or 0.0)
        jpg = encode_jpeg(fit_width(img, width), quality)
        if jpg is not None and seq >= 0:
            with self._preview_lock:
                if len(self._jpeg_cache) > 24:
                    self._jpeg_cache.clear()
                self._jpeg_cache[key] = (seq, jpg)
        return jpg

    def frame_seq(self) -> int:
        """เลขเฟรมล่าสุดที่เก็บไว้ดู — หน้าเว็บส่งกลับมาเพื่อขอเฉพาะภาพที่ใหม่กว่านี้."""
        with self._preview_lock:
            return self._preview_seq

    # ---------------------------------------------------------- events
    def handle_event(self, e: Event, snapshot: Optional[np.ndarray], skel_snapshot: Optional[np.ndarray] = None) -> None:
        e.mode = self.mode
        snap_rel = None
        if self.recorder is not None:
            snap_rel, _ = self.recorder.trigger(e, snapshot)
            if snap_rel and skel_snapshot is not None:
                self.recorder.save_skeleton(snap_rel, skel_snapshot)
        if self.db is not None:
            self.db.insert_event(e, snapshot_path=snap_rel)
        log.info("EVENT %s %s cam=%s room=%s bed=%s conf=%.2f tags=%s suppress=%s",
                 e.id, e.type, e.camera_id, e.room_name, e.bed_id, e.confidence, e.tags, e.suppress_alert)
        if self.dispatcher is not None:
            self.dispatcher.submit(e)

    def system_event(self, etype: str, ts: Optional[float] = None) -> Event:
        """event ระดับระบบ (กล้องออฟไลน์/กลับมา) — ไม่มีคลิป."""
        e = Event(type=etype, ts=ts or time.time(), camera_id=self.camera_id, room_name=self.room_name)
        e.mode = self.mode
        if self.db is not None:
            self.db.insert_event(e)
        log.warning("SYSTEM EVENT %s cam=%s room=%s", etype, self.camera_id, self.room_name)
        if self.dispatcher is not None:
            self.dispatcher.submit(e)
        return e

    def status(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "room_name": self.room_name,
            "fps": round(self.fps, 2),
            "infer_ms": round(self.infer_ms, 1),
            "backend": getattr(self.estimator, "backend", "?"),
            "beds": self.engine.bed_status(),
            "people": len(self.last_dets),
            "last_frame_ts": self.last_ts,
            "risks": self.engine.risk_summary() + self.bed_motion.risk_summary(),
            "bed_motion": {bid: {k: x for k, x in m.items() if k != "cells"}
                           for bid, m in self.bed_motion.summary().items()},
            "scenes": self.bed_scenes.summary(),
        }
