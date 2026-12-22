"""เปิด dashboard ด้วยห้องจำลอง ดูหน้าตาและการจับการขยับใต้ผ้าห่มได้บนคอมพิวเตอร์ทั่วไป ไม่ต้องมีกล้องหรือ Jetson

    python tools/demo_dashboard.py            → http://127.0.0.1:8099  (ชื่อ demo · รหัส demo)
    python tools/demo_dashboard.py --fall     → มีเหตุล้มจำลองขึ้นแถบแดงด้วย

ภาพ คน และเหตุการณ์ทั้งหมดเป็นข้อมูลจำลอง · YOLO ถูกแทนด้วยท่าทางที่กำหนดไว้
ส่วนการขยับใต้ผ้าห่มคำนวณจริงด้วย yamratri/bed_motion.py จากภาพจำลอง · ข้อมูลอยู่ในโฟลเดอร์ชั่วคราว ลบเองเมื่อปิด
"""
from __future__ import annotations

import argparse
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402

from synth import bed_scene, person  # noqa: E402
from yamratri.capture import FramePacket  # noqa: E402
from yamratri.config import load_rules, parse_zones  # noqa: E402
from yamratri.dashboard.server import create_app  # noqa: E402
from yamratri.db import EventDB  # noqa: E402
from yamratri.main import StatusBoard  # noqa: E402
from yamratri.pipeline import CameraPipeline  # noqa: E402
from yamratri.recorder import Recorder  # noqa: E402
from yamratri.skeleton_view import encode_jpeg, render_skeleton  # noqa: E402
from yamratri.types import Event  # noqa: E402

FPS = 2.5
ZONES = {"beds": [{"bed_id": "1", "polygon": [[0.3, 0.3], [0.65, 0.3], [0.65, 0.8], [0.3, 0.8]]}]}
FOUR_BEDS = {"beds": ZONES["beds"] + [                          # ห้องรวม 4 เตียง
    {"bed_id": "2", "polygon": [[0.03, 0.1], [0.25, 0.1], [0.25, 0.45], [0.03, 0.45]]},
    {"bed_id": "3", "polygon": [[0.72, 0.08], [0.97, 0.12], [0.97, 0.45], [0.72, 0.42]]},
    {"bed_id": "4", "polygon": [[0.75, 0.55], [0.98, 0.58], [0.98, 0.98], [0.75, 0.95]]}]}
LYING = person(1, (0.47, 0.55), "lying", body=160)
ON_FLOOR = person(1, (0.18, 0.88), "lying", body=170)
TUCK_IN = 16                                      # วินาทีแรก YOLO เห็นคนเข้านอน แล้วค่อยห่มผ้า


def wiggle(t):
    return dict(body=(300 + (25 * np.sin(t * 1.5) if t % 40 < 25 else 0), 260))


def leg(t, moving):
    x = 0 if t < 25 else min(416 + 40 * (t - 25), 455) + (9 * np.sin(t * 2) if moving else 0)
    return dict(body=(300, 260), leg=(x, 300) if x else None)


# (ภาพจำลอง, คนที่ YOLO เห็น) ณ วินาทีที่ t
ROOMS = [
    (lambda t: dict(body=(300, 260)), lambda t: [LYING]),                          # นอนนิ่ง เห็นตัว
    (wiggle, lambda t: [LYING] if t < TUCK_IN else []),                            # ขยับใต้ผ้าห่ม
    (lambda t: leg(t, True), lambda t: [LYING] if t < TUCK_IN else []),            # ขาใต้ผ้าห่มพ้นขอบ
    (lambda t: leg(t, False), lambda t: [LYING] if t < TUCK_IN else []),           # ชายผ้าห่มห้อย
    (lambda t: dict(body=(300, 260)),                                              # ผู้ดูแลอยู่ข้างเตียง
     lambda t: [LYING] + ([person(9, (0.75, 0.55), "standing")] if t > TUCK_IN else [])),
    None,                                                                          # กล้องหลุด
    (lambda t: {}, lambda t: []),                                                  # เตียงว่าง
    (lambda t: dict(body=(300, 260)), lambda t: [LYING] if t < TUCK_IN else []),   # นอนนิ่งใต้ผ้าห่ม
    (lambda t: {}, lambda t: [person(1, (0.47, 0.55), "sitting_bed", body=170)]),  # นั่งบนเตียง
]


class Script:
    backend = "จำลอง"

    def __init__(self, dets):
        self.dets, self.t = dets, 0.0

    def infer(self, frame):
        return self.dets(self.t)


def save(db: EventDB, tmp: Path, e: Event) -> None:
    """บันทึกเหตุการณ์จำลองพร้อมภาพเส้นแกน."""
    pose, level = {
        "FALL": (ON_FLOOR, "urgent"),
        "BED_EXIT": (person(1, (0.75, 0.55), "standing"), "urgent"),
        "BED_EDGE_RISK": (person(1, (0.6, 0.6), "legs_hanging", body=160), "warn"),
    }.get(e.type, (None, ""))
    if e.type == "CAMERA_OFFLINE":
        db.insert_event(e)
        return
    cells = [] if pose else [(0.67 + 0.03 * i, 0.62 + 0.04 * j, 0.03, 0.04, "over") for i in range(2) for j in range(3)]
    img = render_skeleton(640, 480, [pose] if pose else [], parse_zones(ZONES, e.camera_id), levels={1: level}, ts=e.ts,
                          room=e.room_name, event_label=e.type_th, bed_motion={"1": {"cells": cells}})
    (tmp / ("%s.skel.jpg" % e.id)).write_bytes(encode_jpeg(img) or b"")
    db.insert_event(e, snapshot_path="%s.jpg" % e.id)


def past_events(db: EventDB, tmp: Path, rng: random.Random, fall: bool) -> None:
    now = time.time()
    plan = [("COVERED_EDGE", 9.4, 2, ["over_still"]), ("COVERED_EDGE", 6.1, 3, ["over_moving"]),
            ("BED_EDGE_RISK", 7.7, 1, ["legs_over_edge"]), ("BED_EXIT", 4.8, 5, ["assisted"]),
            ("BED_EXIT", 2.6, 1, ["from_bed"]), ("FALL", 3.4, 1, ["from_bed", "hip_drop"]),
            ("CAMERA_OFFLINE", 1.1, 6, [])]
    for i, (etype, ago, room, tags) in enumerate(plan):
        e = Event(type=etype, ts=now - ago * 3600 - rng.random() * 600, camera_id="cam%02d" % room,
                  room_name="จำลอง %d" % room, bed_id="1" if etype != "CAMERA_OFFLINE" else None, tags=tags)
        save(db, tmp, e)
        if i % 2 and etype != "CAMERA_OFFLINE":
            db.set_label(e.id, "true_positive", "demo")
    if fall:
        ROOMS[4] = (lambda t: {}, lambda t: [ON_FLOOR])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--fall", action="store_true", help="ใส่เหตุล้มจำลองที่ยังไม่มีคนยืนยัน")
    args = ap.parse_args()

    rules = load_rules()
    for sec in ("bed_motion", "edge_risk", "bed_exit"):       # demo ตอนกลางวันก็เห็นการเตือน
        rules[sec]["window_start"] = rules[sec]["window_end"] = "00:00"
    rng, noise = random.Random(4), np.random.default_rng(4)

    with tempfile.TemporaryDirectory(prefix="yamratri-demo-", ignore_cleanup_errors=True) as tmp:
        db = EventDB(Path(tmp) / "events.db")
        past_events(db, Path(tmp), rng, args.fall)
        rec = Recorder(Path(tmp), db, pre_seconds=2, post_seconds=2)
        board = StatusBoard("shadow")
        for i, room in enumerate(ROOMS, 1):
            if room is None:
                continue
            cid, dets = "cam%02d" % i, room[1]
            board.pipelines[cid] = CameraPipeline(cid, "จำลอง %d" % i, parse_zones(FOUR_BEDS if i in (4, 7) else ZONES, cid), rules, Script(dets), rec, db)
        board.static["cam06"] = {"camera_id": "cam06", "room_name": "จำลอง 6", "online": False, "fps": None,
                                 "offline_seconds": 3960, "beds": {"1": "VACANT"}}
        t0 = time.time() - 60

        def step_all(ts: float, seq: int) -> None:
            for (draw, _), p in zip(filter(None, ROOMS), board.pipelines.values()):
                p.estimator.t = ts - t0
                p.step(FramePacket(bed_scene(noise, **draw(ts - t0)), ts, seq))

        class Demo(StatusBoard):
            def snapshot(self):
                s = StatusBoard.snapshot(self)
                for c in s["cameras"]:
                    c.setdefault("online", True)
                return dict(s, note="หน้าตัวอย่าง: ห้อง คน และเหตุการณ์ทั้งหมดเป็นข้อมูลจำลอง")

        board.__class__ = Demo
        n = int(60 * FPS)
        for i in range(n):                                    # เดินเวลาล่วงหน้า 1 นาทีให้มีสถานะก่อนเปิดหน้า
            step_all(t0 + i / FPS, i)
        for k, p in enumerate(board.pipelines.values()):      # แท่งการขยับย้อนหลัง (ตัวเลขสุ่มสำหรับ demo)
            v = p.bed_motion._views["1"]
            m = int(time.time() // 60)
            old = [[m - j, float(rng.choice([0, 0, 0, 3, 7, 15 + 2 * k]))] for j in range(29, 1, -1)]
            v.minutes.extendleft(reversed(old))

        def run() -> None:
            seq = n
            while True:
                t = time.time()
                step_all(t, seq)
                seq += 1
                time.sleep(max(0.0, 1 / FPS - (time.time() - t)))

        threading.Thread(target=run, daemon=True).start()
        print("เปิด http://127.0.0.1:%d · ชื่อ demo · รหัส demo · กด Ctrl+C เพื่อปิด" % args.port, flush=True)
        uvicorn.run(create_app(db, Path(tmp), board, "demo", "demo"), host="127.0.0.1", port=args.port, log_level="warning")
        rec.close()
        db.close()
    return 0


if __name__ == "__main__":
    cv2.setNumThreads(1)
    sys.exit(main())
