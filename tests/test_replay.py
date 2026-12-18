"""Integration: replay mode ทั้ง pipeline (FileSource → estimator → rules → output files).

ใช้ estimator สคริปต์ (ไม่ต้องมีโมเดล) — ส่วน test กับคลิปจริงอยู่ใน test_replay_videos.py
"""
import csv
from datetime import datetime

import cv2
import numpy as np

from synth import lerp, person
from yamratri.config import load_rules, parse_zones
from yamratri.main import parse_start_time, run_replay

ZONES = parse_zones(
    {"beds": [{"bed_id": "1", "polygon": [[0.30, 0.35], [0.65, 0.35], [0.65, 0.70], [0.30, 0.70]]}]}, "rp")


class ScriptedEstimator:
    """คืน detection ตามเวลาในคลิป (นับจากจำนวนครั้งที่ถูกเรียก)."""

    backend = "scripted"

    def __init__(self, fps, script):
        self.fps = fps
        self.script = script
        self.i = 0

    def infer(self, frame):
        assert frame.ndim == 3  # IR ขาวดำต้องถูกแปลงเป็น 3 channel แล้ว
        t = self.i / self.fps
        self.i += 1
        return self.script(t)


def _make_video(path, seconds, fps=10, gray=True):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480), not gray)
    for i in range(int(seconds * fps)):
        f = np.full((480, 640) if gray else (480, 640, 3), 40 + i % 50, np.uint8)
        w.write(f)
    w.release()


def _bed_exit_script(t):
    if t < 15:
        return [person(1, (0.47, 0.52), "lying")]
    if t < 16:
        return [person(1, (0.47, 0.52), "sitting_bed")]
    return [person(1, lerp((0.47, 0.75), (0.2, 0.9), (t - 16) / 2), "standing")]


def test_replay_bed_exit_night_ir(tmp_path):
    vid = tmp_path / "bed_exit.mp4"
    _make_video(vid, 25, fps=10, gray=True)
    rules = load_rules()
    start = datetime(2026, 12, 15, 2, 0).timestamp()
    events = run_replay(str(vid), "rp", rules, zones=ZONES, estimator=ScriptedEstimator(8.0, _bed_exit_script),
                        out_dir=tmp_path / "out", start_ts=start, fps=8.0, room_name="101", record=True)
    assert [e.type for e in events] == ["BED_EXIT"]
    assert (tmp_path / "out" / "overlay.mp4").stat().st_size > 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "events.csv", encoding="utf-8-sig")))
    assert rows[0]["type"] == "BED_EXIT" and 20 <= float(rows[0]["video_sec"]) <= 23
    # --record → snapshot + คลิปถูกเขียน
    assert list((tmp_path / "out" / "events").rglob("*.jpg"))
    assert list((tmp_path / "out" / "events").rglob("*.mp4"))


def test_replay_same_clip_daytime_no_bed_exit(tmp_path):
    vid = tmp_path / "bed_exit.mp4"
    _make_video(vid, 25, fps=10, gray=False)
    rules = load_rules()
    start = datetime(2026, 12, 15, 14, 0).timestamp()
    events = run_replay(str(vid), "rp", rules, zones=ZONES, estimator=ScriptedEstimator(8.0, _bed_exit_script),
                        out_dir=tmp_path / "out", start_ts=start, fps=8.0, write_video=False)
    assert events == []


def test_parse_start_time():
    ts = parse_start_time("2026-12-14 23:30")
    assert datetime.fromtimestamp(ts).strftime("%H:%M") == "23:30"
    assert datetime.fromtimestamp(parse_start_time("02:15")).strftime("%H:%M") == "02:15"
