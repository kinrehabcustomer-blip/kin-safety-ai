"""Recorder — ring buffer ต่อกล้อง + คลิป ±10s + snapshot + retention (REQUIREMENTS ข้อ 4.6).

- เก็บเฟรมใน RAM แบบ JPEG (ประหยัดหน่วยความจำบน Orin Nano: ~50KB/เฟรม แทน ~1MB)
- คลิปเขียนใน thread แยก ไม่บล็อก main loop
- path ใน DB เป็น path สัมพัทธ์จาก data/ (เช่น events/2026-12-14/<id>.mp4)
"""
from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .db import EventDB
from .types import Event

log = logging.getLogger(__name__)

_FOURCC_CACHE: Optional[str] = None


def pick_fourcc(tmp_dir: Path) -> str:
    """เลือก codec MP4 ที่ใช้ได้จริง: H.264 (avc1) เล่นในเบราว์เซอร์ได้ → fallback mp4v."""
    global _FOURCC_CACHE
    if _FOURCC_CACHE:
        return _FOURCC_CACHE
    tmp_dir.mkdir(parents=True, exist_ok=True)
    frame = np.zeros((64, 64, 3), np.uint8)
    for code in ("avc1", "H264", "mp4v"):
        p = tmp_dir / ("_codec_test_%s.mp4" % code)
        try:
            w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*code), 5.0, (64, 64))
            ok = w.isOpened()
            if ok:
                for _ in range(3):
                    w.write(frame)
            w.release()
            ok = ok and p.exists() and p.stat().st_size > 0
            if ok:  # อ่านกลับได้จริงหรือไม่
                c = cv2.VideoCapture(str(p))
                ok = bool(c.read()[0])
                c.release()
        except Exception:  # noqa: BLE001
            ok = False
        finally:
            try:
                p.unlink()
            except OSError:
                pass
        if ok:
            _FOURCC_CACHE = code
            if code == "mp4v":
                log.warning("H.264 encoder not available in OpenCV — clips use mp4v (ดาวน์โหลดดูได้ แต่บางเบราว์เซอร์เล่นในหน้าไม่ได้)")
            else:
                log.info("Clip codec: %s", code)
            return code
    _FOURCC_CACHE = "mp4v"
    return _FOURCC_CACHE


def transcode_h264(path: Path) -> bool:
    """แปลง mp4v → H.264 ด้วย ffmpeg CLI (ถ้ามี) ให้เล่นในเบราว์เซอร์ได้ · ไม่มี ffmpeg = คงไฟล์เดิม."""
    exe = shutil.which("ffmpeg")
    if not exe:
        return False
    tmp = path.with_suffix(".h264.mp4")
    try:
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120)
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(str(tmp), str(path))
            return True
        log.warning("ffmpeg transcode failed: %s", (r.stderr or b"")[:200])
    except (OSError, subprocess.TimeoutExpired) as ex:
        log.warning("ffmpeg transcode error: %s", ex)
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


@dataclass
class _Pending:
    event: Event
    until: float
    frames: List[Tuple[float, bytes]] = field(default_factory=list)


class Recorder:
    def __init__(
        self,
        data_dir: Path,
        db: Optional[EventDB],
        pre_seconds: float = 10.0,
        post_seconds: float = 10.0,
        jpeg_quality: int = 80,
        retention_days: float = 30.0,
        min_free_gb: float = 5.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.db = db
        self.pre = float(pre_seconds)
        self.post = float(post_seconds)
        self.jpeg_quality = int(jpeg_quality)
        self.retention_days = float(retention_days)
        self.min_free_gb = float(min_free_gb)
        self._rings: Dict[str, Deque[Tuple[float, bytes]]] = {}
        self._pending: Dict[str, List[_Pending]] = {}
        self._q: "queue.Queue[Optional[_Pending]]" = queue.Queue()
        self._writer = threading.Thread(target=self._writer_loop, name="clip-writer", daemon=True)
        self._writer.start()
        self.fourcc = pick_fourcc(self.data_dir / "tmp")

    # ---------------- paths
    def event_paths(self, e: Event) -> Tuple[str, str]:
        day = datetime.fromtimestamp(e.ts).strftime("%Y-%m-%d")
        return "events/%s/%s.jpg" % (day, e.id), "events/%s/%s.mp4" % (day, e.id)

    def abs_path(self, rel: str) -> Path:
        return self.data_dir / rel

    # ---------------- frames
    def add_frame(self, camera_id: str, ts: float, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        jpg = buf.tobytes()
        ring = self._rings.setdefault(camera_id, deque())
        ring.append((ts, jpg))
        while ring and ts - ring[0][0] > self.pre:
            ring.popleft()
        pend = self._pending.get(camera_id)
        if pend:
            keep = []
            for p in pend:
                p.frames.append((ts, jpg))
                if ts >= p.until:
                    self._q.put(p)
                else:
                    keep.append(p)
            self._pending[camera_id] = keep

    def flush_stale(self, now: Optional[float] = None, grace: float = 5.0) -> None:
        """กล้องหยุดส่งเฟรม → ปิดคลิปที่ค้างเท่าที่มี."""
        now = now if now is not None else time.time()
        for cam, pend in self._pending.items():
            keep = []
            for p in pend:
                if now >= p.until + grace:
                    self._q.put(p)
                else:
                    keep.append(p)
            self._pending[cam] = keep

    def flush_all(self) -> None:
        for cam, pend in self._pending.items():
            for p in pend:
                self._q.put(p)
            self._pending[cam] = []

    # ---------------- event
    def trigger(self, e: Event, snapshot: Optional[np.ndarray]) -> Tuple[Optional[str], str]:
        """บันทึก snapshot ทันที + เริ่มเก็บคลิป (ก่อน pre วินาที + หลัง post วินาที)."""
        snap_rel, clip_rel = self.event_paths(e)
        snap_out: Optional[str] = None
        if snapshot is not None:
            p = self.abs_path(snap_rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(p), snapshot, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
                snap_out = snap_rel
        pre_frames = [f for f in self._rings.get(e.camera_id, ()) if f[0] >= e.ts - self.pre]
        self._pending.setdefault(e.camera_id, []).append(_Pending(e, e.ts + self.post, list(pre_frames)))
        return snap_out, clip_rel

    @staticmethod
    def skel_rel(snap_rel: str) -> str:
        """path ของภาพโหมดเส้นแกนที่คู่กับ snapshot จริง."""
        return snap_rel[:-4] + ".skel.jpg" if snap_rel.endswith(".jpg") else snap_rel + ".skel.jpg"

    def save_skeleton(self, snap_rel: str, img: np.ndarray) -> None:
        p = self.abs_path(self.skel_rel(snap_rel))
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    def close(self, timeout: float = 30.0) -> None:
        self.flush_all()
        self._q.put(None)
        self._writer.join(timeout)

    def _writer_loop(self) -> None:
        while True:
            p = self._q.get()
            if p is None:
                return
            try:
                self._write_clip(p)
            except Exception:  # noqa: BLE001
                log.exception("clip write failed for %s", p.event.id)

    def _write_clip(self, p: _Pending) -> None:
        if not p.frames:
            log.warning("no frames for clip %s", p.event.id)
            return
        _, clip_rel = self.event_paths(p.event)
        out = self.abs_path(clip_rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        first = cv2.imdecode(np.frombuffer(p.frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        h, w = first.shape[:2]
        dur = p.frames[-1][0] - p.frames[0][0]
        fps = (len(p.frames) - 1) / dur if dur > 0 and len(p.frames) > 1 else 8.0
        fps = max(1.0, min(30.0, fps))
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*self.fourcc), fps, (w, h))
        for _, jpg in p.frames:
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
            writer.write(img)
        writer.release()
        if self.fourcc == "mp4v":
            transcode_h264(out)
        if self.db is not None:
            self.db.update_paths(p.event.id, clip_path=clip_rel)
        log.info("clip saved %s (%d frames, %.1fs)", clip_rel, len(p.frames), dur)

    # ---------------- retention
    def free_gb(self) -> float:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(str(self.data_dir)).free / 1e9

    def cleanup(self, now: Optional[float] = None) -> int:
        """ลบไฟล์ event ที่เกิน retention_days หรือเมื่อดิสก์เหลือน้อย (เก่าสุดก่อน) — ยกเว้น event ที่ติด label."""
        if self.db is None:
            return 0
        now = now if now is not None else time.time()
        cutoff = now - self.retention_days * 86400
        removed = 0
        rows = self.db.events_with_files()  # เรียงเก่า → ใหม่
        candidates = [r for r in rows if r["label"] is None]
        for r in candidates:
            if r["ts"] < cutoff:
                self._delete_files(r)
                removed += 1
        if self.free_gb() < self.min_free_gb:
            for r in candidates:
                if r["ts"] >= cutoff:
                    self._delete_files(r)
                    removed += 1
                    if self.free_gb() >= self.min_free_gb:
                        break
            if self.free_gb() < self.min_free_gb:
                log.error("Disk free %.1f GB < min_free_gb %.1f even after cleanup (labeled clips are kept)",
                          self.free_gb(), self.min_free_gb)
        self._remove_empty_dirs()
        if removed:
            log.info("retention cleanup removed files of %d events", removed)
        return removed

    def _delete_files(self, r: Dict) -> None:
        for key in ("snapshot_path", "clip_path"):
            rel = r.get(key)
            if rel:
                for victim in ((rel, self.skel_rel(rel)) if key == "snapshot_path" else (rel,)):
                    try:
                        self.abs_path(victim).unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as ex:
                        log.warning("cannot delete %s: %s", victim, ex)
        if self.db is not None:
            self.db.clear_paths(r["id"])

    def _remove_empty_dirs(self) -> None:
        root = self.data_dir / "events"
        if not root.exists():
            return
        for d in root.iterdir():
            if d.is_dir() and not any(d.iterdir()):
                try:
                    d.rmdir()
                except OSError:
                    pass
