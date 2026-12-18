"""Health: logging แบบ rotate, heartbeat, watchdog (systemd + ภายใน), tegrastats (REQUIREMENTS ข้อ 4.11)."""
from __future__ import annotations

import logging
import logging.handlers
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .config import SecretMaskFilter

log = logging.getLogger(__name__)


def setup_logging(log_dir: Path, max_mb: float = 10, backups: int = 5, level: int = logging.INFO) -> None:
    """log ลงไฟล์แบบ rotate + stdout (journald) · mask URL ที่มีรหัสผ่านทุกบรรทัด."""
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    mask = SecretMaskFilter()
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    fh = logging.handlers.RotatingFileHandler(
        str(log_dir / "yamratri.log"), maxBytes=int(max_mb * 1024 * 1024), backupCount=int(backups), encoding="utf-8")
    sh = logging.StreamHandler()
    for h in (fh, sh):
        h.setFormatter(fmt)
        h.addFilter(mask)
        root.addHandler(h)
    # ไลบรารีที่ verbose
    for noisy in ("ultralytics", "urllib3", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------- systemd

def sd_notify(state: str) -> bool:
    """ส่ง sd_notify (READY=1 / WATCHDOG=1) ถ้ารันภายใต้ systemd Type=notify."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr or not hasattr(socket, "AF_UNIX"):
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr)
            s.sendall(state.encode())
        return True
    except OSError:
        return False


class Watchdog(threading.Thread):
    """ถ้า main loop ไม่ ``kick()`` นานเกิน stall_seconds → log แล้วออกจากโปรเซส (systemd restart)."""

    def __init__(self, stall_seconds: float = 120.0, on_stall: Optional[Callable[[], None]] = None) -> None:
        super().__init__(name="watchdog", daemon=True)
        self.stall_seconds = float(stall_seconds)
        self._last = time.monotonic()
        self._last_notify = 0.0
        self._stop = threading.Event()
        self._on_stall = on_stall or (lambda: os._exit(3))

    def kick(self) -> None:
        now = time.monotonic()
        self._last = now
        if now - self._last_notify >= 10.0:  # ไม่ต้องส่งทุกรอบ loop
            self._last_notify = now
            sd_notify("WATCHDOG=1")

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.wait(5.0):
            stalled = time.monotonic() - self._last
            if stalled > self.stall_seconds:
                log.critical("main loop stalled %.0fs > %.0fs — exiting for restart", stalled, self.stall_seconds)
                logging.shutdown()
                self._on_stall()
                return


# ---------------------------------------------------------------- tegrastats

def read_tegrastats(timeout: float = 5.0) -> Optional[str]:
    """อ่าน tegrastats 1 บรรทัด (Jetson เท่านั้น)."""
    exe = shutil.which("tegrastats")
    if not exe:
        return None
    try:
        p = subprocess.Popen([exe, "--interval", "1000"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except OSError:
        return None
    try:
        t0 = time.time()
        line = ""
        while time.time() - t0 < timeout:
            line = (p.stdout.readline() if p.stdout else "").strip()
            if line:
                break
        return line or None
    finally:
        p.terminate()
        try:
            p.wait(2)
        except subprocess.TimeoutExpired:
            p.kill()


class Periodic(threading.Thread):
    """เรียกฟังก์ชันทุก interval วินาที (exception ไม่ทำให้ thread ตาย)."""

    def __init__(self, name: str, interval: float, fn: Callable[[], None], first_delay: float = 0.0) -> None:
        super().__init__(name=name, daemon=True)
        self.interval = float(interval)
        self.fn = fn
        self.first_delay = first_delay
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        if self.first_delay and self._stop.wait(self.first_delay):
            return
        while not self._stop.is_set():
            try:
                self.fn()
            except Exception:  # noqa: BLE001
                log.exception("periodic task %s failed", self.name)
            if self._stop.wait(self.interval):
                return


def make_tegrastats_logger() -> Callable[[], None]:
    state = {"warned": False}

    def _log() -> None:
        line = read_tegrastats()
        if line:
            log.info("tegrastats: %s", line)
        elif not state["warned"]:
            log.info("tegrastats not available (not a Jetson?) — skipping GPU/temperature logging")
            state["warned"] = True

    return _log
