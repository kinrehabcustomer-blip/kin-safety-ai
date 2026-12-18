import os
import time

import cv2
import numpy as np

from yamratri.db import EventDB
from yamratri.recorder import Recorder
from yamratri.types import Event


def _frame(i):
    f = np.zeros((120, 160, 3), np.uint8)
    cv2.putText(f, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return f


def _count_frames(path):
    c = cv2.VideoCapture(str(path))
    n = 0
    while c.read()[0]:
        n += 1
    c.release()
    return n


def test_clip_pre_and_post(tmp_path):
    db = EventDB(tmp_path / "e.db")
    rec = Recorder(tmp_path, db, pre_seconds=2, post_seconds=2, jpeg_quality=70)
    t0 = 1_800_000_000.0
    fps = 5
    ev = None
    for i in range(50):  # 10 วินาที
        ts = t0 + i / fps
        rec.add_frame("cam01", ts, _frame(i))
        if i == 25:  # event ที่วินาทีที่ 5
            ev = Event(type="FALL", ts=ts, camera_id="cam01", room_name="101")
            snap, clip = rec.trigger(ev, _frame(i))
            db.insert_event(ev, snapshot_path=snap)
    rec.close()
    row = db.get_event(ev.id)
    assert row["snapshot_path"].endswith(".jpg") and (tmp_path / row["snapshot_path"]).exists()
    assert row["clip_path"] and row["clip_path"].startswith("events/")
    n = _count_frames(tmp_path / row["clip_path"])
    assert 19 <= n <= 22  # 2s ก่อน + 2s หลัง @5fps ≈ 21 เฟรม


def test_ring_buffer_bounded(tmp_path):
    rec = Recorder(tmp_path, None, pre_seconds=1, post_seconds=1)
    for i in range(100):
        rec.add_frame("c", 1000 + i * 0.1, _frame(i))
    assert len(rec._rings["c"]) <= 11
    rec.close()


def test_stale_pending_flushed_when_camera_stops(tmp_path):
    db = EventDB(tmp_path / "e.db")
    rec = Recorder(tmp_path, db, pre_seconds=1, post_seconds=10)
    now = time.time()
    for i in range(5):
        rec.add_frame("c", now - 1 + i * 0.2, _frame(i))
    ev = Event(type="ON_FLOOR", ts=now, camera_id="c")
    rec.trigger(ev, None)
    db.insert_event(ev)
    rec.flush_stale(now + 20)
    rec.close()
    assert db.get_event(ev.id)["clip_path"]


def _old_event(db, tmp_path, days_ago, label=None):
    ts = time.time() - days_ago * 86400
    e = Event(type="FALL", ts=ts, camera_id="c")
    rel = "events/old/%s.jpg" % e.id
    (tmp_path / "events" / "old").mkdir(parents=True, exist_ok=True)
    (tmp_path / rel).write_bytes(b"x")
    db.insert_event(e, snapshot_path=rel)
    if label:
        db.set_label(e.id, label, "n")
    return e, tmp_path / rel


def test_retention_keeps_labeled(tmp_path):
    db = EventDB(tmp_path / "e.db")
    rec = Recorder(tmp_path, db, retention_days=30, min_free_gb=0)
    old, old_p = _old_event(db, tmp_path, 40)
    kept, kept_p = _old_event(db, tmp_path, 40, label="false_positive")
    new, new_p = _old_event(db, tmp_path, 1)
    assert rec.cleanup() == 1
    assert not old_p.exists() and kept_p.exists() and new_p.exists()
    assert db.get_event(old.id)["snapshot_path"] is None  # แถวยังอยู่ แต่ไม่มีไฟล์
    rec.close()


def test_low_disk_deletes_oldest_first(tmp_path, monkeypatch):
    db = EventDB(tmp_path / "e.db")
    rec = Recorder(tmp_path, db, retention_days=30, min_free_gb=5)
    e1, p1 = _old_event(db, tmp_path, 3)
    e2, p2 = _old_event(db, tmp_path, 2)
    e3, p3 = _old_event(db, tmp_path, 1, label="true_positive")
    state = {"free": 4.0}

    def fake_unlink(self, *a, **k):  # ลบ 1 ไฟล์ = ได้พื้นที่คืน 1 GB
        state["free"] += 1.0
        os.remove(str(self))

    monkeypatch.setattr(type(p1), "unlink", fake_unlink)
    monkeypatch.setattr(rec, "free_gb", lambda: state["free"])
    rec.cleanup()
    assert not p1.exists() and p2.exists() and p3.exists()
    rec.close()
