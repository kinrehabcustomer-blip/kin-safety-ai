"""Capture — 1 thread ต่อกล้อง เก็บเฉพาะเฟรมล่าสุด (REQUIREMENTS ข้อ 4.2).

ลำดับการถอดรหัส: GStreamer nvv4l2decoder (H.264 → H.265) → OpenCV FFmpeg
ห้าม log URL ที่มีรหัสผ่าน — ใช้ mask_url() ทุกครั้ง
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from .config import mask_url

log = logging.getLogger(__name__)

_GST_AVAILABLE: Optional[bool] = None
_WARNED_NO_GST = False


def gstreamer_available() -> bool:
    """OpenCV ถูก build มาพร้อม GStreamer หรือไม่."""
    global _GST_AVAILABLE
    if _GST_AVAILABLE is None:
        _GST_AVAILABLE = False
        for line in cv2.getBuildInformation().splitlines():
            if "GStreamer" in line and ":" in line:
                _GST_AVAILABLE = "YES" in line.split(":", 1)[1]
                break
    return _GST_AVAILABLE


def gst_pipeline(url: str, codec: str = "h264", timeout_s: int = 10) -> str:
    """GStreamer pipeline สำหรับ Jetson: decode ด้วย nvv4l2decoder (hardware)."""
    depay = "rtph264depay ! h264parse" if codec == "h264" else "rtph265depay ! h265parse"
    return (
        "rtspsrc location=\"%s\" latency=200 protocols=tcp timeout=%d drop-on-latency=true ! "
        "%s ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    ) % (url, timeout_s * 1_000_000, depay)


def to_bgr(frame: np.ndarray) -> np.ndarray:
    """รองรับภาพ IR ขาวดำ (1 channel) → BGR 3 channel โดยไม่ปรับสีใดๆ."""
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def open_stream(url: str, timeout_s: int = 10, prefer_gst: bool = True) -> Tuple[Optional[cv2.VideoCapture], str]:
    """เปิดสตรีม RTSP ตามลำดับ fallback · คืน (cap, ชื่อ backend)."""
    if prefer_gst and gstreamer_available():
        for codec in ("h264", "h265"):
            cap = cv2.VideoCapture(gst_pipeline(url, codec, timeout_s), cv2.CAP_GSTREAMER)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap, "gstreamer-nvv4l2decoder-%s" % codec
            cap.release()
        log.warning("GStreamer HW decode failed for %s — falling back to FFmpeg", mask_url(url))
    elif prefer_gst:
        global _WARNED_NO_GST
        if not _WARNED_NO_GST:
            log.warning("OpenCV built without GStreamer — using FFmpeg (CPU decode)")
            _WARNED_NO_GST = True

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    params = []
    for name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
        if hasattr(cv2, name):
            params += [getattr(cv2, name), timeout_s * 1000]
    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params) if params else cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    except TypeError:  # OpenCV เก่าไม่รับ params
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, "opencv-ffmpeg"
    cap.release()
    return None, "none"


@dataclass
class FramePacket:
    frame: np.ndarray
    ts: float
    seq: int


class CameraCapture(threading.Thread):
    """อ่านสตรีมต่อเนื่อง เก็บเฉพาะเฟรมล่าสุด · reconnect อัตโนมัติแบบ backoff."""

    def __init__(
        self,
        camera_id: str,
        url: Optional[str],
        fps_target: float = 8.0,
        reconnect_min_s: float = 2.0,
        reconnect_max_s: float = 60.0,
        read_timeout_s: float = 10.0,
    ) -> None:
        super().__init__(name="capture-%s" % camera_id, daemon=True)
        self.camera_id = camera_id
        self._url = url
        self.fps_target = max(0.5, float(fps_target))
        self.reconnect_min_s = reconnect_min_s
        self.reconnect_max_s = reconnect_max_s
        self.read_timeout_s = read_timeout_s
        self.backend = "none"
        self._lock = threading.Lock()
        self._latest: Optional[FramePacket] = None
        self._seq = 0
        self._stop = threading.Event()
        self.last_frame_ts: Optional[float] = None
        self.started_ts = time.time()
        self.fps_measured = 0.0
        self.frame_size: Optional[Tuple[int, int]] = None

    # ---- public
    def stop(self) -> None:
        self._stop.set()

    def latest(self, after_seq: int = -1) -> Optional[FramePacket]:
        """เฟรมล่าสุดที่ใหม่กว่า after_seq (None ถ้ายังไม่มีเฟรมใหม่)."""
        with self._lock:
            pkt = self._latest
        if pkt is None or pkt.seq <= after_seq:
            return None
        return pkt

    @property
    def online(self) -> bool:
        return self.last_frame_ts is not None and time.time() - self.last_frame_ts < self.read_timeout_s

    def offline_seconds(self) -> float:
        ref = self.last_frame_ts if self.last_frame_ts is not None else self.started_ts
        return max(0.0, time.time() - ref)

    # ---- thread
    def run(self) -> None:
        if not self._url:
            log.error("[%s] RTSP URL is empty — set it in .env", self.camera_id)
            return
        backoff = self.reconnect_min_s
        while not self._stop.is_set():
            cap, backend = open_stream(self._url, int(self.read_timeout_s))
            if cap is None:
                log.warning("[%s] cannot open stream %s — retry in %.0fs", self.camera_id, mask_url(self._url), backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, self.reconnect_max_s)
                continue
            if backend != self.backend:
                log.info("[%s] stream opened with backend=%s", self.camera_id, backend)
            self.backend = backend
            got_any = self._read_loop(cap)
            cap.release()
            if self._stop.is_set():
                break
            if got_any:
                backoff = self.reconnect_min_s
            log.warning("[%s] stream lost — reconnect in %.0fs", self.camera_id, backoff)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, self.reconnect_max_s)

    def _read_loop(self, cap: cv2.VideoCapture) -> bool:
        interval = 1.0 / self.fps_target
        next_due = 0.0
        got_any = False
        fails = 0
        last_ok = time.time()
        t_prev = None
        while not self._stop.is_set():
            ok = cap.grab()  # ดึงทุกเฟรมทิ้ง buffer ไม่ให้ latency สะสม
            now = time.time()
            if not ok:
                fails += 1
                if now - last_ok > self.read_timeout_s or fails > 50:
                    return got_any
                time.sleep(0.05)
                continue
            fails = 0
            last_ok = now
            if now < next_due:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            next_due = now + interval * 0.9
            frame = to_bgr(frame)
            with self._lock:
                self._seq += 1
                self._latest = FramePacket(frame, now, self._seq)
            self.last_frame_ts = now
            self.frame_size = (frame.shape[1], frame.shape[0])
            got_any = True
            if t_prev is not None:
                inst = 1.0 / max(1e-3, now - t_prev)
                self.fps_measured = inst if self.fps_measured == 0 else 0.9 * self.fps_measured + 0.1 * inst
            t_prev = now
        return got_any


class FileSource:
    """อ่านไฟล์วิดีโอสำหรับ replay mode · ข้ามเฟรมให้ได้ fps_target · timestamp อิงเวลาในคลิป."""

    def __init__(self, path: str, fps_target: float = 8.0, start_ts: Optional[float] = None) -> None:
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError("cannot open video: %s" % path)
        self.src_fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if self.src_fps <= 0 or self.src_fps > 240:
            self.src_fps = 25.0
        self.fps_target = min(float(fps_target), self.src_fps)
        self.start_ts = start_ts if start_ts is not None else time.time()
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def __iter__(self) -> Iterator[FramePacket]:
        step = self.src_fps / self.fps_target
        next_idx = 0.0
        idx = 0
        seq = 0
        while True:
            ok = self.cap.grab()
            if not ok:
                break
            if idx + 1e-6 >= next_idx:
                ok, frame = self.cap.retrieve()
                if ok and frame is not None:
                    seq += 1
                    yield FramePacket(to_bgr(frame), self.start_ts + idx / self.src_fps, seq)
                next_idx += step
            idx += 1
        self.cap.release()


def grab_single_frame(url_or_path: str, timeout_s: int = 10) -> Optional[np.ndarray]:
    """ดึง 1 เฟรม (ใช้กับเครื่องมือวาด zone)."""
    if "://" in url_or_path:
        cap, backend = open_stream(url_or_path, timeout_s)
        if cap is None:
            return None
    else:
        cap = cv2.VideoCapture(url_or_path)
    frame = None
    for _ in range(30):  # ข้ามเฟรมแรกๆ ที่อาจยังเป็นภาพเสีย
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            if "://" not in url_or_path:
                break
    cap.release()
    return to_bgr(frame) if frame is not None else None
