"""การขยับใต้ผ้าห่ม: ทดสอบด้วยภาพจำลองเท่านั้น (ห้องสี่เหลี่ยม เตียง ผ้าห่มมีลาย + noise ของกล้อง).

ผ่านชุดนี้ = ตรรกะทำงานตามที่ออกแบบ ไม่ได้แปลว่าแม่นในห้องจริง
"""
from datetime import datetime

import cv2
import numpy as np
import pytest

from synth import bed_scene, person
from yamratri.bed_motion import BedMotionMonitor
from yamratri.capture import FramePacket
from yamratri.config import load_rules, parse_zones
from yamratri.pipeline import CameraPipeline
from yamratri.skeleton_view import render_skeleton

W, H = 640, 480
cv2.setNumThreads(1)
ZONES = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.3, 0.3], [0.65, 0.3], [0.65, 0.8], [0.3, 0.8]]}]}, "c")
NIGHT = datetime(2026, 12, 15, 1, 0).timestamp()
DAY = datetime(2026, 12, 15, 13, 0).timestamp()
FPS = 2.5                                                    # ใกล้เคียงที่ระบบจริงได้

class Est:
    backend = "fake"

    def __init__(self):
        self.dets = []

    def infer(self, frame):
        return self.dets


class World:
    """ห้องจำลอง: เริ่มด้วยคนเข้านอน (YOLO เห็น) แล้วห่มผ้าจนมองไม่เห็นตัว."""

    def __init__(self, t0=NIGHT, tuck_in=True, zones=ZONES):
        self.est = Est()
        self.rules = load_rules()
        self.pipe = CameraPipeline("c", "101", zones, self.rules, self.est, keep_preview=False)
        self.rng = np.random.default_rng(7)
        self.ts, self.seq, self.events = t0, 0, []
        if tuck_in:
            self.run(15, lambda t: dict(body=(300, 260)), [person(1, (0.47, 0.55), "lying", body=160)])
            self.run(10, lambda t: dict(body=(300, 260)))
            assert self.pipe.engine.bed_status() == {"1": "OCCUPIED"} and not self.events

    def run(self, seconds, draw, dets=()):
        states = []
        for i in range(int(seconds * FPS)):
            t = i / FPS
            self.est.dets = dets(t) if callable(dets) else list(dets)
            self.seq += 1
            self.events += self.pipe.step(FramePacket(bed_scene(self.rng, **draw(t)), self.ts, self.seq))
            states.append(self.bed["state"])
            self.ts += 1 / FPS
        return states

    @property
    def bed(self):
        return self.pipe.bed_motion.summary()["1"]

    def covered(self):
        return [e for e in self.events if e.type == "COVERED_EDGE"]


def still(t):
    return dict(body=(300, 260))


# ---------------------------------------------------------------- 1) ผ้าบนเตียงขยับแบบไหน

def test_still_sleeper_under_blanket_is_never_reported_as_moving():
    w = World()
    assert set(w.run(60, still)) == {"still"}
    assert w.bed["still_seconds"] >= 55 and w.bed["label"] == "ไม่เห็นการขยับ" and not w.events


def test_body_moving_under_blanket_is_detected_without_any_pose():
    w = World()
    states = w.run(15, lambda t: dict(body=(300 + 25 * np.sin(t * 1.5), 260)))
    assert states[-1] == "moving"
    assert w.bed["label"] == "ขยับใต้ผ้าห่ม" and w.bed["seen"] is False
    assert sum(w.bed["minutes"]) > 5 and w.bed["level"] > 0
    assert not w.events                                      # ขยับตัวบนเตียงเฉย ๆ ไม่ใช่เหตุ


def test_blanket_sliding_once_is_a_short_shift_not_a_body():
    w = World()
    states = w.run(25, lambda t: dict(body=(300, 260), cloth=int(min(t, 1.0) * 12)))
    assert "shift" in states and "moving" not in states and states[-1] == "still"


def test_moving_with_visible_pose_is_not_called_under_blanket():
    w = World()
    w.run(15, lambda t: dict(body=(300 + 25 * np.sin(t * 1.5), 260)), [person(1, (0.47, 0.55), "lying", body=160)])
    assert w.bed["seen"] is True and w.bed["label"] == "ขยับตัว"


def test_movement_under_blanket_keeps_bed_occupied_past_hold_time():
    w = World()
    w.rules["bed"]["occupancy_hold_minutes"] = 1
    w.run(35, still)
    w.run(12, lambda t: dict(body=(300 + 25 * np.sin(t * 1.5), 260)))
    w.run(45, still)
    assert w.pipe.engine.bed_status()["1"] == "OCCUPIED"     # รวมไม่เห็นตัวเกิน 1 นาที แต่มีการขยับยืนยัน
    w.run(40, still)
    assert w.pipe.engine.bed_status()["1"] == "VACANT"


# ---------------------------------------------------------------- 2) สิ่งที่พ้นขอบเตียง

def test_moving_leg_under_blanket_over_edge_alerts_once_after_20s():
    w = World()
    leg = lambda t: dict(body=(300, 260), leg=(min(416 + 40 * t, 455) + (9 * np.sin(t * 2) if t > 2 else 0), 300))  # noqa: E731
    w.run(17, leg)
    assert not w.covered() and w.bed["over"] is True
    t0 = w.ts - 17
    w.run(30, lambda t: leg(t + 17))
    e, = w.covered()
    assert 19 <= e.ts - t0 <= 24 and e.bed_id == "1" and "over_moving" in e.tags and e.severity == "WARNING"
    assert w.pipe.status()["risks"] == [{"track": -1, "kind": "over_moving", "bed": "1", "seconds": w.bed["over_seconds"]}]


def test_blanket_hanging_still_is_counted_separately():
    w = World()
    w.run(30, lambda t: dict(body=(300, 260), leg=(min(416 + 40 * t, 455), 300)))
    e, = w.covered()
    assert "over_still" in e.tags and "over_moving" not in e.tags


def test_short_crossing_and_two_second_gap():
    w = World()
    out = lambda t: dict(body=(300, 260), leg=(455, 300))    # noqa: E731
    w.run(12, out)
    w.run(6, still)                                          # ดึงกลับ → เริ่มนับใหม่
    w.run(12, out)
    assert not w.covered()
    w.run(1.2, still)                                        # หายไปแวบเดียว → นับต่อ
    w.run(9, out)
    assert len(w.covered()) == 1


def test_object_away_from_bed_and_empty_bed_do_not_alert():
    w = World()
    w.run(40, lambda t: dict(body=(300, 260), chair=True))
    assert not w.covered()
    empty = World(tuck_in=False)
    empty.run(15, lambda t: {})
    empty.run(40, lambda t: dict(leg=(455, 300)))            # ไม่มีคนนอน → ผ้าห่มห้อยไม่ใช่เหตุ
    assert not empty.covered()


def test_only_in_night_window_and_not_duplicated_when_pose_already_alerted():
    day = World(t0=DAY)
    day.run(30, lambda t: dict(body=(300, 260), leg=(455, 300)))
    assert not day.covered() and day.bed["over"] is True
    w = World()
    d = person(1, (0.62, 0.7), "legs_hanging", body=160)
    w.run(30, lambda t: dict(body=(300, 260), leg=(455, 300)), [d])
    types = [e.type for e in w.events]
    assert "BED_EDGE_RISK" in types and "COVERED_EDGE" not in types


def test_new_object_left_beside_bed_is_learned_after_a_while():
    w = World()
    w.rules["bed_motion"]["absorb_minutes"] = 1
    w.run(80, lambda t: dict(body=(300, 260), leg=(455, 300)))
    assert len(w.covered()) == 1 and w.bed["over"] is False


# ---------------------------------------------------------------- 3) สิ่งรบกวน

def test_light_switch_is_not_movement_and_not_an_edge_alert():
    w = World()
    states = w.run(40, lambda t: dict(body=(300, 260), light=45 if t > 2 else 0))
    assert "light" in states and "moving" not in states and states[-1] == "still" and not w.events


def test_slow_light_drift_is_ignored():
    w = World()
    assert set(w.run(90, lambda t: dict(body=(300, 260), light=t * 0.4))) == {"still"} and not w.events


def test_caregiver_walking_past_or_standing_beside_is_not_the_patient_moving():
    w = World()
    states = w.run(24, still, lambda t: [person(9, (0.05 + 0.04 * t, 0.6), "standing")] if t < 20 else [])
    assert "moving" not in states
    assert not w.covered()


def test_caregiver_covering_the_bed_says_blocked_not_still():
    w = World()
    big = person(9, (0.47, 0.95), "standing")
    big.bbox = (180.0, 100.0, 430.0, 478.0)
    states = w.run(8, still, [big])
    assert "blocked" in states


def test_camera_gap_does_not_count_as_movement():
    w = World()
    w.ts += 60
    assert set(w.run(5, lambda t: dict(body=(330, 280)))) == {"still"}


# ---------------------------------------------------------------- 4) ต่อเข้าระบบ

def test_failure_in_bed_motion_never_stops_the_pipeline(monkeypatch):
    w = World()
    w.pipe.keep_preview = True
    monkeypatch.setattr(BedMotionMonitor, "process", lambda *a, **k: 1 / 0)
    w.run(2, still)
    assert w.pipe.preview_jpeg() is not None and w.pipe.status()["beds"]["1"] == "OCCUPIED"


def test_can_be_turned_off_and_is_optional_in_config():
    rules = load_rules()
    rules["bed_motion"]["enabled"] = False
    assert BedMotionMonitor("c", "1", ZONES, rules).enabled is False
    del rules["bed_motion"]
    p = CameraPipeline("c", "1", ZONES, rules, Est())
    assert p.step(FramePacket(bed_scene(np.random.default_rng(0)), NIGHT, 1)) == [] and p.status()["bed_motion"] == {}


def test_status_is_json_and_has_no_picture_data():
    import json

    w = World()
    w.run(10, lambda t: dict(body=(300 + 25 * np.sin(t * 1.5), 260)))
    st = w.pipe.status()
    json.dumps(st)
    assert "cells" not in st["bed_motion"]["1"]


def test_skeleton_view_shows_motion_as_coarse_dots_on_black():
    w = World()
    w.run(10, lambda t: dict(body=(300 + 25 * np.sin(t * 1.5), 260)))
    cells = w.bed["cells"]
    assert cells and all(k in ("move", "over") and cw > 0.02 for _, _, cw, _, k in cells)
    img = render_skeleton(W, H, [], ZONES, ts=NIGHT, bed_motion=w.pipe.bed_motion.summary())
    assert (img.sum(axis=-1) == 0).mean() > 0.85


@pytest.mark.parametrize("size", [(1280, 720), (320, 240)])
def test_other_resolutions(size):
    rules = load_rules()
    pipe = CameraPipeline("c", "1", ZONES, rules, Est())
    rng = np.random.default_rng(3)
    for i in range(60):
        f = cv2.resize(bed_scene(rng, body=(300 + 25 * np.sin(i / FPS * 1.5), 260)), size)
        pipe.step(FramePacket(f, NIGHT + i / FPS, i))
    assert pipe.bed_motion.summary()["1"]["state"] == "moving"
