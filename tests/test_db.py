from datetime import datetime

import pytest

from yamratri.db import EventDB
from yamratri.types import Event


def _ev(t, etype="FALL", room="101", cam="cam01"):
    return Event(type=etype, ts=datetime(2026, 12, 15, *t).timestamp(), camera_id=cam, room_name=room, bed_id="1",
                 confidence=0.8, tags=["hip_drop"], mode="shadow")


def test_schema_columns(tmp_path):
    db = EventDB(tmp_path / "e.db")
    cols = [r[1] for r in db._conn.execute("PRAGMA table_info(events)").fetchall()]
    assert cols == ["id", "ts", "camera_id", "room_name", "bed_id", "type", "severity", "confidence", "tags", "mode",
                    "snapshot_path", "clip_path", "sent", "label", "labeled_by", "labeled_at", "note"]


def test_insert_get_label_sent(tmp_path):
    db = EventDB(tmp_path / "e.db")
    e = _ev((2, 14, 33))
    db.insert_event(e, snapshot_path="events/x.jpg")
    db.update_paths(e.id, clip_path="events/x.mp4")
    db.mark_sent(e.id)
    assert db.set_label(e.id, "true_positive", "nurse A", note="ok")
    row = db.get_event(e.id)
    assert row["severity"] == "CRITICAL" and row["tags"] == ["hip_drop"] and row["sent"] is True
    assert row["label"] == "true_positive" and row["labeled_by"] == "nurse A" and row["clip_path"] == "events/x.mp4"
    with pytest.raises(ValueError):
        db.set_label(e.id, "maybe", "x")
    assert db.labeled_ids() == {e.id}


def test_filters_and_summary(tmp_path):
    db = EventDB(tmp_path / "e.db")
    a, b, c = _ev((2, 0, 0)), _ev((3, 0, 0), "BED_EXIT", room="102"), _ev((23, 0, 0), "BED_EXIT", room="102")
    for e in (a, b, c):
        db.insert_event(e)
    db.set_label(b.id, "false_positive", "n")
    db.set_label(c.id, "true_positive", "n")
    assert len(db.list_events(date_from="2026-12-15", date_to="2026-12-15")) == 3
    assert len(db.list_events(date_from="2026-12-16")) == 0
    assert [r["id"] for r in db.list_events(room="102", etype="BED_EXIT")] == [c.id, b.id]
    assert [r["id"] for r in db.list_events(label="none")] == [a.id]
    s = {(r["room_name"], r["type"]): r for r in db.daily_summary()}
    assert s[("102", "BED_EXIT")]["total"] == 2
    assert s[("102", "BED_EXIT")]["true_positive"] == 1 and s[("102", "BED_EXIT")]["false_positive"] == 1
    assert s[("101", "FALL")]["unlabeled"] == 1
    assert db.distinct("room_name") == ["101", "102"]


def test_daily_summary_counts_sent(tmp_path):
    db = EventDB(tmp_path / "e.db")
    evs = [Event(type="FALL", ts=1_800_000_000.0 + i, camera_id="c", room_name="1") for i in range(3)]
    for e in evs:
        db.insert_event(e)
    for e in evs[:2]:
        db.mark_sent(e.id)
    assert db.daily_summary()[0]["sent"] == 2 and db.daily_summary()[0]["sent"] is not True
