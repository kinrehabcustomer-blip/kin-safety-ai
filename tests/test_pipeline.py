"""M3 acceptance: event → snapshot + คลิป + แถวใน DB + ส่ง (live) / ไม่ส่ง (shadow)."""
import time
from datetime import datetime

import numpy as np
import pytest

from synth import lerp, person
from test_alerter import FakeSession
from yamratri.alerter import AlertDispatcher, LineAlerter, ShadowAlerter
from yamratri.capture import FramePacket
from yamratri.config import load_rules, parse_zones
from yamratri.db import EventDB
from yamratri.pipeline import CameraPipeline
from yamratri.recorder import Recorder

ZONES = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.3, 0.35], [0.65, 0.35], [0.65, 0.7], [0.3, 0.7]]}]}, "c")


class Est:
    backend = "scripted"

    def __init__(self):
        self.t = 0.0

    def infer(self, frame):
        t = self.t
        spot = (0.15, 0.55)
        down = (0.15, 0.55 + 100 / 480)
        if t < 3:
            return [person(3, spot, "standing")]
        if t < 3.5:
            return [person(3, lerp(spot, down, (t - 3) / 0.5), "standing" if t < 3.25 else "lying")]
        return [person(3, down, "lying")]


def _run(tmp_path, mode, alerter):
    rules = load_rules()
    db = EventDB(tmp_path / "events.db")
    rec = Recorder(tmp_path, db, pre_seconds=2, post_seconds=2)
    disp = AlertDispatcher([alerter], dashboard_url="http://10.0.0.5:8080",
                           on_result=lambda e, ok: db.mark_sent(e.id, ok), sleep=lambda s: None)
    est = Est()
    pipe = CameraPipeline("c", "101", ZONES, rules, est, rec, db, disp, mode)
    t0 = datetime(2026, 12, 15, 2, 0).timestamp()
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(int(12 * 8)):
        est.t = i / 8
        pipe.step(FramePacket(frame, t0 + est.t, i + 1))
    rec.close()
    disp.close()
    return db


@pytest.mark.parametrize("mode", ["shadow", "live"])
def test_event_flow(tmp_path, mode):
    session = FakeSession([200] * 5)
    alerter = LineAlerter("T", "G", session=session) if mode == "live" else ShadowAlerter()
    db = _run(tmp_path, mode, alerter)
    rows = db.list_events()
    assert len(rows) == 1
    r = rows[0]
    assert r["type"] == "FALL" and r["mode"] == mode
    assert (tmp_path / r["snapshot_path"]).exists()
    assert r["clip_path"] and (tmp_path / r["clip_path"]).stat().st_size > 0
    if mode == "live":
        assert r["sent"] is True
        text = session.calls[0][1]["messages"][0]["text"]
        assert text.startswith("[CRITICAL] ล้ม · ห้อง 101") and "http://10.0.0.5:8080/events/" in text
    else:
        assert r["sent"] is False


def test_room_name_change_applies_to_new_events_without_reset():
    import numpy as np

    from yamratri.capture import FramePacket
    from yamratri.config import Zones, load_rules
    from yamratri.pipeline import CameraPipeline

    class Est:
        backend = "fake"

        def infer(self, frame):
            return []

    p = CameraPipeline("cam01", "CH1", Zones("cam01"), load_rules(), Est())
    eng = p.engine
    p.set_room_name("ห้อง A1")
    assert p.engine is eng and eng.room_name == p.status()["room_name"] == p.system_event("CAMERA_OFFLINE").room_name == "ห้อง A1"
    p.step(FramePacket(np.zeros((480, 640, 3), np.uint8), 1_800_000_000.0, 1))
    assert p.preview_jpeg(real=True)                       # ชื่อไทยต้องไม่ทำให้วาดภาพพัง


def test_preview_jpeg_is_reused_until_a_new_frame_arrives(monkeypatch):
    """เฟรมเดิม → ใช้ JPEG เดิม ไม่วาด/บีบซ้ำ · เฟรมใหม่ → วาดใหม่ · frame_seq นับเฟรมที่เก็บไว้ดู."""
    import yamratri.pipeline as pl
    from yamratri.config import Zones

    class E:
        backend = "fake"

        def infer(self, frame):
            return []

    p = CameraPipeline("cam01", "CH1", Zones("cam01"), load_rules(), E())
    assert p.frame_seq() == 0 and p.preview_jpeg(real=True, plain=True) is None
    calls = []
    real_encode = pl.encode_jpeg
    monkeypatch.setattr(pl, "encode_jpeg", lambda img, q=70: calls.append(1) or real_encode(img, q))
    p.step(FramePacket(np.zeros((480, 640, 3), np.uint8), 1_800_000_000.0, 1))
    assert p.frame_seq() == 1
    del calls[:]                                           # ไม่นับการบีบภาพของ snapshot ในตัว step
    a = p.preview_jpeg(real=True, plain=True, width=480)
    b = p.preview_jpeg(real=True, plain=True, width=480)
    assert a and a == b and len(calls) == 1                # ครั้งที่สองมาจากแคช
    p.preview_jpeg(real=True, plain=True, width=320)       # ขนาดอื่น = ภาพอื่น
    assert len(calls) == 2
    p.step(FramePacket(np.zeros((480, 640, 3), np.uint8), 1_800_000_000.4, 2))
    assert p.frame_seq() == 2
    p.preview_jpeg(real=True, plain=True, width=480)
    assert len(calls) == 3                                 # เฟรมใหม่ → วาดใหม่


def test_skeleton_is_drawn_only_while_someone_is_watching():
    """ไม่มีคนดู = ไม่วาดเส้นแกนทุกเฟรม (ประหยัด CPU ของ AI) · เปิดดูแล้ววาดเฉพาะโหมดที่ขอ."""
    from yamratri.config import Zones

    class E:
        backend = "fake"

        def infer(self, frame):
            return []

    p = CameraPipeline("cam01", "CH1", Zones("cam01"), load_rules(), E())
    calls = []
    real_skel = p.skeleton
    p.skeleton = lambda *a, **k: calls.append(k.get("captions", True)) or real_skel(*a, **k)
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(3):
        p.step(FramePacket(frame, 1_800_000_000.0 + i * 0.4, i + 1))
    assert calls == []                                      # ไม่มีคนดู → ไม่วาดเลย
    assert p.preview_jpeg(bare=True)                        # ขอดูครั้งแรก (ไม่มีภาพสด) → วาดจากเฟรมล่าสุดให้เลย
    calls.clear()
    p.step(FramePacket(frame, 1_800_000_002.0, 4))
    assert calls == [False]                                 # ตอนนี้วาดเฉพาะโหมด bare
    assert p.preview_jpeg(bare=True) and p.preview_jpeg(bare=True)
    assert p.preview_jpeg(real=True, plain=True)            # โหมดภาพจริงไม่ต้องวาดเส้นแกน
    assert calls == [False]
