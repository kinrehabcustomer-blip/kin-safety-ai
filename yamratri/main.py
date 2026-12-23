"""จุดเริ่มโปรแกรม ยามราตรี.

Live (RTSP ทุกกล้องใน config/cameras.yaml):
    python -m yamratri.main
Replay (ไฟล์วิดีโอ — ปรับ threshold / ทดสอบซ้ำ):
    python -m yamratri.main --source tests/videos/fall_01.mp4 --camera cam01 --start-time 02:00
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import __version__
from .alerter import AlertDispatcher, build_alerters
from .capture import CameraCapture, FileSource
from .config import (DATA_DIR, PROJECT_ROOT, Section, Zones, get_mode, load_cameras, load_env, load_rules,
                     load_room_names, load_zones, mask_url, parse_hhmm)
from .db import EventDB
from .health import Periodic, Watchdog, make_memory_logger, make_tegrastats_logger, sd_notify, setup_logging
from .pipeline import CameraPipeline, Estimator
from .recorder import Recorder
from .types import Event

log = logging.getLogger("yamratri")


# ====================================================================== status

class StatusBoard:
    """สถานะสด (ใช้ร่วมกับ dashboard ในโปรเซสเดียวกัน + เขียน data/status.json)."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.started = time.time()
        self.pipelines: Dict[str, CameraPipeline] = {}
        self.captures: Dict[str, CameraCapture] = {}
        self.static: Dict[str, Dict[str, Any]] = {}  # กล้องที่ไม่ได้รัน (disabled / ไม่มี URL)
        self.loop_ts = time.time()

    def snapshot(self) -> Dict[str, Any]:
        cams = []
        for cid, p in self.pipelines.items():
            st = p.status()
            cap = self.captures.get(cid)
            if cap is not None:
                st.update(online=cap.online, backend_decode=cap.backend, fps_stream=round(cap.fps_measured, 2),
                          offline_seconds=round(cap.offline_seconds(), 0) if not cap.online else 0)
            cams.append(st)
        for cid, st in self.static.items():
            cams.append(st)
        return {
            "version": __version__,
            "mode": self.mode,
            "updated": time.time(),
            "started": self.started,
            "loop_age_s": round(time.time() - self.loop_ts, 1),
            "cameras": sorted(cams, key=lambda c: c["camera_id"]),
        }

    def preview(self, camera_id: str, real: bool = False, width: int = 0, plain: bool = False,
                bare: bool = False) -> Optional[bytes]:
        p = self.pipelines.get(camera_id)
        return p.preview_jpeg(real=real, width=width, plain=plain, bare=bare) if p else None

    def frame_seq(self, camera_id: str) -> Optional[int]:
        p = self.pipelines.get(camera_id)
        return p.frame_seq() if p else None

    def raw_frame(self, camera_id: str) -> Optional[bytes]:
        p = self.pipelines.get(camera_id)
        return p.raw_jpeg() if p else None

    def set_room_name(self, camera_id: str, name: str) -> bool:
        p = self.pipelines.get(camera_id)
        if p is not None:
            p.set_room_name(name)
        elif camera_id in self.static:
            self.static[camera_id]["room_name"] = name
        else:
            return False
        return True

    def reload_zones(self, camera_id: str) -> bool:
        p = self.pipelines.get(camera_id)
        if p is None:
            return False
        p.set_zones(load_zones(camera_id))
        return True

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(str(tmp), str(path))


# ====================================================================== live

def run_live(args: argparse.Namespace, rules: Section) -> int:
    mode = args.mode or get_mode()
    log.info("ยามราตรี v%s starting — MODE=%s", __version__, mode)
    cams = load_cameras(default_fps=float(rules.capture.default_fps))
    names = load_room_names()
    for cam in cams:
        cam.room_name = names.get(cam.id, cam.room_name)
    board = StatusBoard(mode)

    db = EventDB(DATA_DIR / "events.db")
    rec_cfg = rules.recorder
    recorder = Recorder(DATA_DIR, db, rec_cfg.pre_seconds, rec_cfg.post_seconds, rec_cfg.jpeg_quality,
                        rec_cfg.retention_days, rec_cfg.min_free_gb)

    from .dashboard.server import dashboard_public_url  # noqa: WPS433 (lazy: ไม่บังคับ fastapi ตอน replay)

    dash_url = dashboard_public_url()
    dispatcher = AlertDispatcher(
        build_alerters(mode, dict(os.environ), float(rules.alert.request_timeout_s)),
        dashboard_url=dash_url,
        retry_count=int(rules.alert.retry_count),
        retry_delay_s=float(rules.alert.retry_delay_s),
        on_result=lambda e, ok: db.mark_sent(e.id, ok),
        send_types=rules.alert.get("line_types"),
        group_s=float(rules.alert.get("camera_group_seconds", 0) or 0),
    )

    from .inference import PoseEstimator

    collector = None
    dl = rules.get("datalog") or {}
    if dl.get("enabled"):
        from .datalog import DataCollector

        collector = DataCollector(DATA_DIR / "dataset", dl)
        log.info("datalog enabled → %s (max %s GB)", DATA_DIR / "dataset", dl.get("max_gb", 4))

    cap_cfg = rules.capture
    for cam in cams:
        if not cam.enabled:
            board.static[cam.id] = {"camera_id": cam.id, "room_name": cam.room_name, "online": False,
                                    "note": "disabled"}
            continue
        url = cam.rtsp_url()
        if not url:
            log.error("[%s] %s is empty in .env — camera skipped", cam.id, cam.rtsp_url_env)
            board.static[cam.id] = {"camera_id": cam.id, "room_name": cam.room_name, "online": False,
                                    "note": "no RTSP URL in .env (%s)" % cam.rtsp_url_env}
            continue
        log.info("[%s] room %s · stream %s · fps_target %s", cam.id, cam.room_name, mask_url(url), cam.fps_target)
        cap = CameraCapture(cam.id, url, cam.fps_target, cap_cfg.reconnect_min_s, cap_cfg.reconnect_max_s,
                            cap_cfg.read_timeout_s)
        est = PoseEstimator(rules.inference, cam.id)
        pipe = CameraPipeline(cam.id, cam.room_name, load_zones(cam.id), rules, est, recorder, db, dispatcher, mode,
                              collector=collector)
        board.captures[cam.id] = cap
        board.pipelines[cam.id] = pipe
        cap.start()

    if not board.pipelines:
        log.error("No camera running — check config/cameras.yaml and .env")

    # ---- background tasks
    health = rules.health
    status_path = DATA_DIR / "status.json"
    tasks = [
        Periodic("status", float(health.status_write_seconds), lambda: board.write(status_path)),
        Periodic("heartbeat", float(health.heartbeat_seconds), lambda: _heartbeat(board, db),
                 first_delay=float(health.heartbeat_seconds)),
        Periodic("tegrastats", float(health.tegrastats_minutes) * 60, make_tegrastats_logger(), first_delay=30),
        Periodic("memory", 60.0, make_memory_logger(), first_delay=45),
        Periodic("cleanup", float(rec_cfg.cleanup_interval_minutes) * 60, recorder.cleanup, first_delay=60),
    ]
    for t in tasks:
        t.start()

    if not args.no_dashboard:
        from .dashboard.server import start_dashboard_thread

        start_dashboard_thread(db, DATA_DIR, board)

    watchdog = Watchdog(float(health.watchdog_stall_seconds))
    watchdog.start()

    stop = threading.Event()

    def _sig(signum, _frame):  # noqa: ANN001
        log.info("signal %s — shutting down", signum)
        stop.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    sd_notify("READY=1")
    offline_flag: Dict[str, bool] = {}
    offline_after = float(cap_cfg.offline_alert_seconds)
    try:
        while not stop.is_set():
            worked = False
            for cid, pipe in board.pipelines.items():
                cap = board.captures[cid]
                pkt = cap.latest(pipe.last_seq)
                if pkt is not None:
                    try:
                        pipe.step(pkt)
                    except Exception:  # noqa: BLE001
                        log.exception("[%s] pipeline step failed", cid)
                    worked = True
                # กล้องดับเกินกำหนด → CAMERA_OFFLINE (ครั้งเดียว) · กลับมา → CAMERA_ONLINE
                if not cap.online and cap.offline_seconds() > offline_after and not offline_flag.get(cid):
                    offline_flag[cid] = True
                    pipe.system_event("CAMERA_OFFLINE")
                elif cap.online and offline_flag.get(cid):
                    offline_flag[cid] = False
                    pipe.system_event("CAMERA_ONLINE")
                if args.display and pkt is not None:
                    _show(cid, pipe)
            recorder.flush_stale()
            board.loop_ts = time.time()
            watchdog.kick()
            if not worked:
                time.sleep(0.005)
    finally:
        log.info("stopping…")
        sd_notify("STOPPING=1")
        for cap in board.captures.values():
            cap.stop()
        for t in tasks:
            t.stop()
        watchdog.stop()
        recorder.close()
        if collector is not None:
            collector.close()
        dispatcher.close()
        board.write(status_path)
        db.close()
    return 0


def _heartbeat(board: StatusBoard, db: EventDB) -> None:
    snap = board.snapshot()
    parts = []
    for c in snap["cameras"]:
        parts.append("%s:%s %.1ffps" % (c["camera_id"], "on" if c.get("online") else "OFF", c.get("fps", 0) or 0))
    today = datetime.now().strftime("%Y-%m-%d")
    n_today = len(db.list_events(date_from=today, date_to=today, limit=10000))
    log.info("heartbeat mode=%s loop_age=%.1fs events_today=%d | %s", snap["mode"], snap["loop_age_s"], n_today,
             " ".join(parts) or "no cameras")


def _show(cid: str, pipe: CameraPipeline) -> None:
    import cv2

    jpg = pipe.preview_jpeg(90)
    if jpg is None:
        return
    import numpy as np

    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    cv2.imshow("YamRatri %s" % cid, img)
    cv2.waitKey(1)


# ====================================================================== replay

def parse_start_time(text: Optional[str]) -> float:
    """'02:00' (วันนี้) หรือ '2026-12-14 02:00' → epoch."""
    if not text:
        text = "02:00"
    text = text.strip()
    if " " in text or "T" in text:
        return datetime.fromisoformat(text.replace("T", " ")).timestamp()
    h, m = parse_hhmm(text)
    return datetime.now().replace(hour=h, minute=m, second=0, microsecond=0).timestamp()


def run_replay(
    source: str,
    camera_id: str,
    rules: Section,
    zones: Optional[Zones] = None,
    estimator: Optional[Estimator] = None,
    out_dir: Optional[Path] = None,
    start_ts: Optional[float] = None,
    fps: Optional[float] = None,
    room_name: Optional[str] = None,
    write_video: bool = True,
    record: bool = False,
    display: bool = False,
) -> List[Event]:
    """รัน pipeline เดียวกับ live กับไฟล์วิดีโอ → events.csv / events.jsonl / overlay.mp4 ใน out_dir."""
    import cv2

    zones = zones if zones is not None else load_zones(camera_id)
    if room_name is None:
        try:
            room_name = next((c.room_name for c in load_cameras() if c.id == camera_id), camera_id)
        except Exception:  # noqa: BLE001
            room_name = camera_id
    fps = fps or float(rules.capture.default_fps)
    start_ts = start_ts if start_ts is not None else parse_start_time(None)
    out_dir = Path(out_dir) if out_dir else DATA_DIR / "replay" / Path(source).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    if estimator is None:
        from .inference import PoseEstimator

        estimator = PoseEstimator(rules.inference, camera_id)

    db = recorder = None
    if record:
        db = EventDB(out_dir / "events.db")
        rc = rules.recorder
        recorder = Recorder(out_dir, db, rc.pre_seconds, rc.post_seconds, rc.jpeg_quality, 36500, 0)

    pipe = CameraPipeline(camera_id, room_name, zones, rules, estimator, recorder, db, None, "replay",
                          keep_preview=write_video or display)
    src = FileSource(source, fps, start_ts)
    log.info("replay %s (%.1f fps source → %.1f fps) camera=%s simulated start %s",
             source, src.src_fps, src.fps_target, camera_id, datetime.fromtimestamp(start_ts))

    writer = None
    events: List[Event] = []
    t_wall = time.time()
    n = 0
    for pkt in src:
        evs = pipe.step(pkt)
        events.extend(evs)
        n += 1
        if write_video or display:
            img = pipe.annotate(pkt.frame, pipe.last_dets, pkt.ts, header_extra=" ".join(e.type for e in evs))
            if write_video:
                if writer is None:
                    h, w = img.shape[:2]
                    writer = cv2.VideoWriter(str(out_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             src.fps_target, (w, h))
                writer.write(img)
            if display:
                cv2.imshow("YamRatri replay", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    if writer is not None:
        writer.release()
    if recorder is not None:
        recorder.close()
    if db is not None:
        db.close()
    wall = time.time() - t_wall

    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "time", "video_sec", "type", "severity", "bed_id", "confidence", "tags", "track_id"])
        for e in events:
            w.writerow([e.id, datetime.fromtimestamp(e.ts).strftime("%H:%M:%S"), round(e.ts - start_ts, 2), e.type,
                        e.severity, e.bed_id or "", e.confidence, ";".join(e.tags), e.track_id])
    with open(out_dir / "events.jsonl", "w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps({"id": e.id, "video_sec": round(e.ts - start_ts, 2), "type": e.type,
                                "severity": e.severity, "bed_id": e.bed_id, "confidence": e.confidence,
                                "tags": e.tags, "track_id": e.track_id}, ensure_ascii=False) + "\n")
    log.info("replay done: %d frames in %.1fs (%.1f fps processing, backend=%s) → %d events · output %s",
             n, wall, n / wall if wall > 0 else 0, getattr(estimator, "backend", "?"), len(events), out_dir)
    for e in events:
        log.info("  %6.1fs  %-9s %-8s bed=%s tags=%s", e.ts - start_ts, e.type, e.severity, e.bed_id, e.tags)
    return events


# ====================================================================== cli

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ยามราตรี — AI แจ้งเตือนลุกจากเตียง / ล้ม")
    p.add_argument("--source", help="ไฟล์วิดีโอสำหรับ replay mode (ไม่ใส่ = live RTSP)")
    p.add_argument("--camera", default=None, help="camera id (ใช้ zone ของกล้องนี้ใน replay)")
    p.add_argument("--start-time", default=None, help="replay: เวลาจำลองของเฟรมแรก เช่น 02:00 หรือ '2026-12-14 23:30'")
    p.add_argument("--fps", type=float, default=None, help="replay: fps ที่ประมวลผล (default = capture.default_fps)")
    p.add_argument("--out", default=None, help="replay: โฟลเดอร์ผลลัพธ์")
    p.add_argument("--record", action="store_true", help="replay: บันทึกคลิป/snapshot/DB ด้วย")
    p.add_argument("--no-video", action="store_true", help="replay: ไม่เขียน overlay.mp4")
    p.add_argument("--display", action="store_true", help="แสดงภาพ overlay บนจอ (ต้องมี display)")
    p.add_argument("--mode", choices=["shadow", "live"], default=None, help="override MODE ใน .env")
    p.add_argument("--no-dashboard", action="store_true", help="live: ไม่เปิด dashboard ในโปรเซสนี้")
    p.add_argument("--rules", default=None, help="path ของ rules.yaml (default config/rules.yaml)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    load_env()
    rules = load_rules(Path(args.rules) if args.rules else None)
    h = rules.health
    setup_logging(PROJECT_ROOT / "logs", float(h.log_max_mb), int(h.log_backups))
    if args.source:
        cam = args.camera
        if cam is None:
            cams = load_cameras()
            cam = cams[0].id if cams else "replay"
        run_replay(args.source, cam, rules, out_dir=Path(args.out) if args.out else None,
                   start_ts=parse_start_time(args.start_time), fps=args.fps, write_video=not args.no_video,
                   record=args.record, display=args.display)
        return 0
    return run_live(args, rules)


if __name__ == "__main__":
    sys.exit(main())
