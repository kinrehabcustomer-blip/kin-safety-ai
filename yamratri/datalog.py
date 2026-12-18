"""DataCollector — เก็บชุดข้อมูลสำหรับปรับปรุง/เทรนโมเดลภายหลัง (เก็บในเครื่องเท่านั้น).

เก็บ 2 อย่างต่อกล้อง ใน ``data/dataset/<วันที่>/``:
- ``poses_<cam>.jsonl``  โครงกระดูก (keypoints พิกัด normalized) + บทบาท/สถานะที่ rules engine ตัดสิน
  ไม่มีภาพ → ใช้ฝึกตัวแยกท่า/บทบาทได้ และเบากว่ามาก
- ``<cam>/HHMMSS_mmm.jpg``  ภาพดิบ (ไม่มีกรอบ) สุ่มเก็บ: ถี่ขึ้นเมื่อมีคน / มี assist / เสี่ยงตกเตียง
มีเพดานขนาดรวม (max_gb) — เต็มแล้วหยุดเก็บภาพ (แต่ยังเก็บ poses) และจะไม่ส่งออกนอก LAN ใดๆ
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import Section
from .types import Detection

log = logging.getLogger(__name__)


def _dir_bytes(root: Path) -> int:
    total = 0
    if root.exists():
        for p in root.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                pass
    return total


class DataCollector:
    def __init__(self, base: Path, cfg: Section) -> None:
        self.base = Path(base)
        self.pose_period = 1.0 / max(0.1, float(cfg.get("pose_hz", 1.0)))
        self.people_every = float(cfg.get("image_every_people_s", 10))
        self.idle_every = float(cfg.get("image_every_idle_s", 120))
        self.flag_every = float(cfg.get("image_every_flag_s", 3))
        self.max_bytes = int(float(cfg.get("max_gb", 4)) * 1024 ** 3)
        self.quality = int(cfg.get("jpeg_quality", 85))
        self.used = _dir_bytes(self.base)
        self._full_warned = False
        self._pose_t: Dict[str, float] = {}
        self._img_t: Dict[str, float] = {}
        self._fh: Dict[str, object] = {}
        self._fh_day: Dict[str, str] = {}
        self._last_flush = time.time()
        self.n_pose = 0
        self.n_img = 0

    # ------------------------------------------------------------ public
    def add(self, camera_id: str, ts: float, frame: np.ndarray, dets: List[Detection],
            engine, kp_conf: float = 0.3) -> None:
        try:
            self._add(camera_id, ts, frame, dets, engine, kp_conf)
        except Exception:  # noqa: BLE001 — เก็บข้อมูลพังต้องไม่ล้มระบบเตือน
            log.exception("[%s] datalog failed", camera_id)

    def close(self) -> None:
        for fh in self._fh.values():
            try:
                fh.close()  # type: ignore[attr-defined]
            except OSError:
                pass
        self._fh.clear()

    # ------------------------------------------------------------ internal
    def _add(self, cid, ts, frame, dets, engine, kp_conf) -> None:
        flags = engine.track_flags()
        special = any(("ASSIST" in f or "EDGE-RISK" in f) for f in flags.values())
        # ---- poses
        period = self.pose_period if dets else max(self.pose_period, 10.0)
        if ts - self._pose_t.get(cid, 0.0) >= period:
            self._pose_t[cid] = ts
            self._write_pose(cid, ts, dets, engine, flags, frame.shape[1], frame.shape[0])
        # ---- images
        every = self.flag_every if special else (self.people_every if dets else self.idle_every)
        if ts - self._img_t.get(cid, 0.0) >= every:
            self._img_t[cid] = ts
            self._write_image(cid, ts, frame)
        if time.time() - self._last_flush > 30:
            for fh in self._fh.values():
                fh.flush()  # type: ignore[attr-defined]
            self._last_flush = time.time()

    def _day_dir(self, ts: float) -> Path:
        d = self.base / datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _write_pose(self, cid, ts, dets, engine, flags, w, h) -> None:
        day = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        if self._fh_day.get(cid) != day:
            old = self._fh.pop(cid, None)
            if old:
                old.close()  # type: ignore[attr-defined]
            self._fh[cid] = open(self._day_dir(ts) / ("poses_%s.jsonl" % cid), "a", encoding="utf-8")
            self._fh_day[cid] = day
        tracks = []
        for d in dets:
            t = engine.tracks.get(d.track_id)
            tracks.append({
                "id": d.track_id,
                "role": t.role if t else "unknown",
                "flags": flags.get(d.track_id, ""),
                "bed": t.occupant_of if t else None,
                "conf": round(d.conf, 3),
                "bbox": [round(d.bbox[0] / w, 4), round(d.bbox[1] / h, 4), round(d.bbox[2] / w, 4), round(d.bbox[3] / h, 4)],
                "kp": [[round(x / w, 4), round(y / h, 4), round(c, 2)] for x, y, c in d.keypoints],
            })
        line = json.dumps({"t": round(ts, 2), "cam": cid, "beds": engine.bed_status(), "tracks": tracks},
                          separators=(",", ":"))
        self._fh[cid].write(line + "\n")  # type: ignore[attr-defined]
        self.used += len(line) + 1
        self.n_pose += 1

    def _write_image(self, cid, ts, frame) -> None:
        if self.used >= self.max_bytes:
            if not self._full_warned:
                log.warning("datalog: reached max size (%.1f GB) — image collection stopped", self.max_bytes / 1024 ** 3)
                self._full_warned = True
            return
        d = self._day_dir(ts) / cid
        d.mkdir(parents=True, exist_ok=True)
        name = datetime.fromtimestamp(ts).strftime("%H%M%S") + "_%03d.jpg" % int((ts % 1) * 1000)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if ok:
            (d / name).write_bytes(buf.tobytes())
            self.used += len(buf)
            self.n_img += 1
