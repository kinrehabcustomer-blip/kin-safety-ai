"""Unit test rules engine ด้วยลำดับ keypoint สังเคราะห์ (REQUIREMENTS ข้อ 7).

ทุก test ใช้ threshold จาก config/rules.yaml จริง
"""
from __future__ import annotations

import copy
from datetime import datetime

import pytest

from synth import BODY, Sim, lerp, person
from yamratri.config import load_rules, parse_zones
from yamratri.geometry import point_in_polygon
from yamratri.rules import RulesEngine, in_time_window

ZONES = parse_zones(
    {
        "beds": [{"bed_id": "1", "polygon": [[0.30, 0.35], [0.65, 0.35], [0.65, 0.70], [0.30, 0.70]]}],
        "floor": [[[0.0, 0.40], [1.0, 0.40], [1.0, 1.0], [0.0, 1.0]]],
        "door": [[[0.85, 0.10], [1.0, 0.10], [1.0, 0.60], [0.85, 0.60]]],
    },
    "test",
)

IN_BED = (0.47, 0.52)
NIGHT = datetime(2026, 12, 15, 2, 0, 0).timestamp()
DAY = datetime(2026, 12, 15, 14, 0, 0).timestamp()


@pytest.fixture()
def rules():
    return load_rules()


def make(rules, start=NIGHT):
    eng = RulesEngine("test", "101", ZONES, rules)
    return eng, Sim(eng, start, fps=8.0)


def occupy(sim, tid=1, seconds=15.0, pose="lying"):
    sim.run(seconds, lambda t: [person(tid, IN_BED, pose)])


# ------------------------------------------------------------------ time window

def test_time_window_crosses_midnight():
    assert in_time_window(datetime(2026, 1, 1, 23, 0).timestamp(), "20:00", "06:00")
    assert in_time_window(datetime(2026, 1, 1, 2, 0).timestamp(), "20:00", "06:00")
    assert not in_time_window(datetime(2026, 1, 1, 14, 0).timestamp(), "20:00", "06:00")
    assert in_time_window(datetime(2026, 1, 1, 14, 0).timestamp(), "08:00", "18:00")


# ------------------------------------------------------------------ A. occupancy

def test_bed_becomes_occupied_after_occupy_seconds(rules):
    eng, sim = make(rules)
    sim.run(rules.bed.occupy_seconds - 1, lambda t: [person(1, IN_BED, "lying")])
    assert eng.bed_status()["1"] == "VACANT"
    sim.run(2, lambda t: [person(1, IN_BED, "lying")])
    assert eng.bed_status()["1"] == "OCCUPIED"


def test_occupancy_held_when_person_not_detected(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(20 * 60, lambda t: [])  # ห่มผ้ามิด 20 นาที
    assert eng.bed_status()["1"] == "OCCUPIED"
    sim.run(11 * 60, lambda t: [])  # รวม 31 นาที > hold 30
    assert eng.bed_status()["1"] == "VACANT"


# ------------------------------------------------------------------ B. bed exit

def _walk_out(t):
    # ลุกนั่ง → ยืนข้างเตียง → เดินออกห่าง
    if t < 1.0:
        return [person(1, IN_BED, "sitting_bed")]
    return [person(1, lerp((0.47, 0.72), (0.40, 0.92), (t - 1.0) / 2.0), "standing")]


def test_bed_exit_detected(rules):
    eng, sim = make(rules)
    occupy(sim)
    t0 = sim.ts
    sim.run(10, _walk_out)
    assert sim.types() == ["BED_EXIT"]
    ev = sim.events[0]
    assert ev.severity == "WARNING" and ev.bed_id == "1" and ev.room_name == "101"
    assert "assisted" not in ev.tags and not ev.suppress_alert
    # latency: ออกนอกขอบ (หลัง t=1s) + bed_exit_seconds + ไม่เกิน 1 วินาที
    assert ev.ts - t0 <= 1.0 + rules.bed_exit.bed_exit_seconds + 1.0
    assert eng.bed_status()["1"] == "VACANT"


def test_bed_exit_not_reported_outside_window(rules):
    eng, sim = make(rules, start=DAY)
    occupy(sim)
    sim.run(10, _walk_out)
    assert sim.types() == []
    assert eng.bed_status()["1"] == "VACANT"


def test_walk_past_bed_from_door_is_ignored(rules):
    eng, sim = make(rules)
    # เตียงว่าง — คนเดินจากประตูผ่านเตียง (สะโพกผ่าน polygon ราว 2 วินาที) ออกไปอีกฝั่ง
    sim.run(8, lambda t: [person(2, lerp((0.92, 0.45), (0.05, 0.60), t / 8.0), "standing")])
    assert sim.types() == []


def test_walk_past_occupied_bed_is_ignored(rules):
    eng, sim = make(rules)
    occupy(sim)
    # ผู้ป่วยยังนอนอยู่ + พยาบาลเดินจากประตูผ่านเตียงแล้วออกไป
    sim.run(8, lambda t: [person(1, IN_BED, "lying"),
                          person(2, lerp((0.92, 0.45), (0.05, 0.85), t / 8.0), "standing")])
    sim.run(10, lambda t: [person(1, IN_BED, "lying")])
    assert sim.types() == []
    assert eng.bed_status()["1"] == "OCCUPIED"


def test_sit_on_bed_edge_then_lie_back(rules):
    eng, sim = make(rules)
    occupy(sim)
    edge = (0.47, 0.72)  # เลยขอบล่าง 0.02 < margin 0.05
    sim.run(10, lambda t: [person(1, edge, "sitting_bed")])
    sim.run(10, lambda t: [person(1, IN_BED, "lying")])
    # นั่งห้อยขาที่ขอบเตียงนาน → เตือน "เสี่ยงตกเตียง" แต่ไม่ใช่ "ลุกจากเตียง"
    assert sim.types() == ["BED_EDGE_RISK"]
    assert eng.bed_status()["1"] == "OCCUPIED"


def test_new_track_at_bed_edge_after_blanket(rules):
    """ห่มผ้ามิด (ตรวจไม่เจอ) แล้วลุก → track ใหม่เกิดที่ขอบเตียง แล้วเดินออก."""
    eng, sim = make(rules)
    occupy(sim)
    sim.run(5 * 60, lambda t: [])
    sim.run(10, lambda t: [person(7, lerp((0.66, 0.60), (0.80, 0.90), t / 2.0), "standing")])
    assert sim.types() == ["BED_EXIT"]
    assert sim.events[0].track_id == 7


def test_new_track_at_bed_edge_sits_then_lies_back(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(60, lambda t: [])
    sim.run(6, lambda t: [person(7, (0.47, 0.72), "sitting_bed")])
    sim.run(10, lambda t: [person(7, IN_BED, "lying")])
    assert "BED_EXIT" not in sim.types()


def test_new_track_at_edge_after_hold_expired_is_ignored(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(31 * 60, lambda t: [])
    sim.run(10, lambda t: [person(7, lerp((0.66, 0.60), (0.80, 0.90), t / 2.0), "standing")])
    assert sim.types() == []


def test_nurse_appearing_beside_visible_patient_is_not_patient(rules):
    eng, sim = make(rules)
    occupy(sim)
    # พยาบาลโผล่ข้างเตียง (ไม่ได้มาจาก door เพราะกล้องไม่เห็นประตู) ขณะผู้ป่วยยังนอนให้เห็น แล้วเดินออก
    sim.run(10, lambda t: [person(1, IN_BED, "lying"),
                           person(9, lerp((0.67, 0.60), (0.20, 0.90), t / 3.0), "standing")])
    assert sim.types() == []


def test_assisted_bed_exit_is_tagged_and_suppressed(rules):
    eng, sim = make(rules)
    occupy(sim)
    nurse_pos = (0.75, 0.80)
    sim.run(3, lambda t: [person(1, IN_BED, "lying"),
                          person(2, lerp((0.92, 0.45), nurse_pos, t / 3.0), "standing")])
    sim.run(10, lambda t: _walk_out(t) + [person(2, nurse_pos, "standing")])
    assert sim.types() == ["BED_EXIT"]
    ev = sim.events[0]
    assert "assisted" in ev.tags and ev.suppress_alert


def test_assisted_not_suppressed_when_config_false(rules):
    r = copy.deepcopy(rules)
    r["bed_exit"]["suppress_assisted"] = False
    eng, sim = make(r)
    occupy(sim)
    sim.run(4, lambda t: [person(1, IN_BED, "lying"), person(2, (0.72, 0.62), "standing")])
    sim.run(10, lambda t: _walk_out(t) + [person(2, (0.72, 0.62), "standing")])
    ev = sim.first("BED_EXIT")
    assert ev is not None and "assisted" in ev.tags and not ev.suppress_alert


def test_patient_leaves_view_quickly_still_detected(rules):
    """ลุกแล้วเดินพ้นกล้องก่อนครบ bed_exit_seconds → ยังต้องแจ้ง."""
    eng, sim = make(rules)
    occupy(sim)
    sim.run(2, lambda t: [person(1, (0.47, 0.85), "standing")])
    sim.run(8, lambda t: [])
    assert sim.types() == ["BED_EXIT"]


# ------------------------------------------------------------------ C. fall

FLOOR_SPOT = (0.15, 0.55)


def _fall_seq(t, tid=3):
    """ยืน 3s → ล้มภายใน 0.5s → นอนบนพื้น."""
    lying_hip = (FLOOR_SPOT[0], FLOOR_SPOT[1] + 0.5 * 200 / 480)
    if t < 3.0:
        return [person(tid, FLOOR_SPOT, "standing")]
    if t < 3.5:
        p = lerp(FLOOR_SPOT, lying_hip, (t - 3.0) / 0.5)
        return [person(tid, p, "standing" if t < 3.25 else "lying")]
    return [person(tid, lying_hip, "lying")]


def test_fall_confirmed(rules):
    eng, sim = make(rules)
    t0 = sim.ts
    sim.run(10, _fall_seq)
    assert sim.types() == ["FALL"]
    ev = sim.events[0]
    assert ev.severity == "CRITICAL"
    assert "hip_drop" in ev.tags
    # ล้มที่ t≈3.25 → ยืนยันหลัง fall_confirm_seconds (+ เผื่อ 1s)
    assert ev.ts - t0 <= 3.25 + rules.fall.fall_confirm_seconds + 1.0


def test_fall_works_in_daytime_too(rules):
    eng, sim = make(rules, start=DAY)
    sim.run(10, _fall_seq)
    assert sim.types() == ["FALL"]


def test_fall_repeat_while_still_on_floor_then_recover(rules):
    eng, sim = make(rules)
    sim.run(10, _fall_seq)
    lying_hip = (FLOOR_SPOT[0], FLOOR_SPOT[1] + 0.5 * 200 / 480)
    sim.run(rules.alert.repeat_minutes * 60 + 5, lambda t: [person(3, lying_hip, "lying")])
    assert sim.types() == ["FALL", "FALL"]
    assert sim.events[1].repeat and "repeat" in sim.events[1].tags
    # ลุกขึ้นยืน → ไม่ส่งซ้ำอีก
    sim.run(rules.alert.repeat_minutes * 60 + 5, lambda t: [person(3, FLOOR_SPOT, "standing")])
    assert sim.types() == ["FALL", "FALL"]


def test_on_floor_without_seeing_fall(rules):
    """เจอคนนอนอยู่บนพื้นแล้ว (keypoint มองไม่ชัด — กลางคืน IR) → ON_FLOOR หลัง on_floor_seconds."""
    eng, sim = make(rules)
    spot = (0.15, 0.85)
    sim.run(rules.fall.on_floor_seconds - 1, lambda t: [person(4, spot, "lying", kp_conf=0.1)])
    assert sim.types() == []
    sim.run(3, lambda t: [person(4, spot, "lying", kp_conf=0.1)])
    assert sim.types() == ["ON_FLOOR"]
    assert sim.events[0].severity == "CRITICAL"


def test_lying_person_with_keypoints_found_on_floor(rules):
    """เจอคนนอนบนพื้น (เห็น keypoint ชัด): มุมลำตัว + aspect = 2/3 → FALL ภายในไม่กี่วินาที."""
    eng, sim = make(rules)
    sim.run(6, lambda t: [person(4, (0.15, 0.85), "lying")])
    assert sim.types() == ["FALL"]


def test_lying_in_bed_is_not_fall(rules):
    eng, sim = make(rules)
    sim.run(60, lambda t: [person(1, IN_BED, "lying")])
    assert sim.types() == []


def test_sit_down_on_floor_slowly(rules):
    eng, sim = make(rules)
    sit_hip = (FLOOR_SPOT[0], FLOOR_SPOT[1] + 0.45 * 200 / 480)

    def seq(t):
        if t < 2:
            return [person(5, FLOOR_SPOT, "standing")]
        if t < 6:  # ค่อยๆ นั่งลง 4 วินาที
            return [person(5, lerp(FLOOR_SPOT, sit_hip, (t - 2) / 4), "standing")]
        return [person(5, sit_hip, "sitting_floor")]

    sim.run(30, seq)
    assert sim.types() == []


def test_bend_to_pick_up_object(rules):
    eng, sim = make(rules)

    def seq(t):
        if 2 <= t < 6:
            return [person(6, FLOOR_SPOT, "bending")]
        return [person(6, FLOOR_SPOT, "standing")]

    sim.run(12, seq)
    assert sim.types() == []


def test_keypoint_flicker_does_not_fake_drop(rules):
    """keypoint สะโพกหาย/กลับมาสลับกัน (fallback = ขอบล่าง bbox) ต้องไม่นับเป็นการตก."""
    eng, sim = make(rules)
    sim.run(10, lambda t: [person(6, FLOOR_SPOT, "standing", kp_conf=0.9 if int(t * 8) % 2 else 0.1)])
    assert sim.types() == []


# ------------------------------------------------------------------ D. cooldown

def test_cooldown_per_camera_and_type(rules):
    eng, sim = make(rules)
    sim.run(10, lambda t: _fall_seq(t, tid=3) + _fall_seq(t, tid=8))
    assert sim.types() == ["FALL"]
    # หลัง cooldown ล้มอีกครั้ง (คนใหม่) → แจ้งได้
    sim.run(rules.alert.cooldown_seconds, lambda t: [])
    sim.run(10, lambda t: _fall_seq(t, tid=11))
    assert sim.types() == ["FALL", "FALL"]


# ------------------------------------------------------------------ ใครล้ม (ผู้ป่วย / คนจากประตู / ไม่ทราบ)

def test_fall_by_patient_from_bed_is_tagged(rules):
    """ผู้ป่วยนอนเตียง 1 → ลุกออก → ล้ม: event ต้องติด from_bed และ bed_id = เตียงเดิม."""
    eng, sim = make(rules, start=DAY)
    occupy(sim)
    sim.run(4, lambda t: [person(1, lerp((0.47, 0.72), FLOOR_SPOT, t / 3.0), "standing")])
    sim.run(10, lambda t: _fall_seq(t, tid=1))
    falls = [e for e in sim.events if e.type == "FALL"]
    assert falls and "from_bed" in falls[0].tags and falls[0].bed_id == "1"
    assert "PATIENT-bed1" in eng.track_flags()[1]


def test_fall_by_unknown_person_is_tagged(rules):
    eng, sim = make(rules)
    sim.run(10, _fall_seq)
    assert "unknown_person" in sim.events[0].tags and "from_bed" not in sim.events[0].tags


# ------------------------------------------------------------------ E/F/G. บทบาท · ผู้ช่วยพยุง · เสี่ยงตกเตียง

LEGS_OUT = (0.47, 0.60)   # สะโพกอยู่ในเตียง ขาห้อยลงเลยขอบล่าง (y=0.70)


def test_bed_occupant_is_patient_and_walker_is_caregiver(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(8, lambda t: [person(1, IN_BED, "lying"),
                          person(9, lerp((0.10, 0.90), (0.20, 0.85), t / 8.0), "standing")])
    assert eng.tracks[1].role == "patient"
    assert eng.tracks[9].role == "caregiver"
    assert "CAREGIVER" in eng.track_flags()[9]


def test_far_visitor_does_not_suppress_bed_exit(rules):
    """มีคนอื่นอยู่ในห้องแต่ไม่ได้ใกล้ผู้ป่วย → ไม่ถือว่าช่วยพยุง ต้องแจ้งเตือนตามปกติ."""
    eng, sim = make(rules)
    occupy(sim)
    sim.run(12, lambda t: _walk_out(t) + [person(9, (0.08, 0.30), "standing")])
    ev = sim.first("BED_EXIT")
    assert ev is not None and not ev.suppress_alert and "assisted" not in ev.tags
    assert "others_present" in ev.tags


def test_legs_over_edge_raises_risk_once(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(12, lambda t: [person(1, LEGS_OUT, "legs_hanging")])
    assert sim.types() == ["BED_EDGE_RISK"]
    ev = sim.events[0]
    assert ev.severity == "WARNING" and ev.bed_id == "1" and "legs_over_edge" in ev.tags
    assert "EDGE-RISK" in eng.track_flags()[1]


def test_lying_with_legs_in_bed_is_no_risk(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(60, lambda t: [person(1, IN_BED, "lying")])
    assert sim.types() == []


def test_brief_leg_over_edge_is_ignored(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(2, lambda t: [person(1, LEGS_OUT, "legs_hanging")])
    sim.run(10, lambda t: [person(1, IN_BED, "lying")])
    assert sim.types() == []


def test_edge_risk_not_raised_while_caregiver_assists(rules):
    eng, sim = make(rules)
    occupy(sim)
    sim.run(14, lambda t: [person(1, LEGS_OUT, "legs_hanging"), person(2, (0.55, 0.62), "standing")])
    assert "BED_EDGE_RISK" not in sim.types()


def test_edge_risk_only_in_night_window(rules):
    eng, sim = make(rules, start=DAY)
    occupy(sim)
    sim.run(12, lambda t: [person(1, LEGS_OUT, "legs_hanging")])
    assert sim.types() == []


def test_edge_risk_restless_tag(rules):
    eng, sim = make(rules)
    occupy(sim)

    def kick(t):
        d = person(1, LEGS_OUT, "legs_hanging")
        swing = 25 if int(t * 4) % 2 else -25
        kps = [list(k) for k in d.keypoints]
        for i in (13, 14, 15, 16):
            kps[i][0] += swing
        d.keypoints = [tuple(k) for k in kps]
        return [d]
    sim.run(12, kick)
    ev = sim.first("BED_EDGE_RISK")
    assert ev is not None and "restless" in ev.tags


def test_assisted_slow_lowering_to_floor_is_recorded_not_alerted(rules):
    eng, sim = make(rules)
    occupy(sim)
    pat = (0.40, 0.85)
    # ผู้ป่วยลุกมายืนติดผู้ดูแล แล้วนอนบนพื้นช้าๆ (ไม่มี hip drop เร็ว) โดยผู้ดูแลยืนข้างๆ
    sim.run(6, lambda t: [person(1, lerp((0.47, 0.72), pat, t / 3.0), "standing"), person(2, (0.46, 0.85), "standing")])
    sim.run(20, lambda t: [person(1, pat, "lying"), person(2, (0.46, 0.85), "standing")])
    falls = [e for e in sim.events if e.type in ("FALL", "ON_FLOOR")]
    assert falls and all(e.suppress_alert and "assisted" in e.tags for e in falls)


def test_unassisted_floor_fall_still_alerts(rules):
    eng, sim = make(rules)
    occupy(sim)
    pat = (0.40, 0.85)
    sim.run(4, lambda t: [person(1, lerp((0.47, 0.72), pat, t / 3.0), "standing")])
    sim.run(20, lambda t: [person(1, pat, "lying")])
    falls = [e for e in sim.events if e.type in ("FALL", "ON_FLOOR")]
    assert falls and not any(e.suppress_alert for e in falls)


# ------------------------------------------------------------------ B2. ลุกแล้วไม่กลับเตียง

def _leave(sim, walk=_walk_out):
    occupy(sim)
    sim.run(10, walk)


def test_not_returned_fires_once_after_limit(rules):
    _, sim = make(rules)
    _leave(sim)
    out = sim.first("BED_EXIT").ts
    sim.run(rules.not_returned.minutes * 60 - 30, lambda t: [])
    assert "NOT_RETURNED" not in sim.types()
    sim.run(40 * 60, lambda t: [])
    assert sim.types().count("NOT_RETURNED") == 1
    ev = sim.first("NOT_RETURNED")
    assert ev.bed_id == "1" and ev.severity == "WARNING" and not ev.suppress_alert
    assert 0 <= ev.ts - out - rules.not_returned.minutes * 60 < 2


def test_not_returned_cleared_when_patient_is_back_even_if_detection_flickers(rules):
    _, sim = make(rules)
    _leave(sim)
    sim.run(5 * 60, lambda t: [])
    sim.run(40, lambda t: [person(7, IN_BED, "lying")] if int(t * 8) % 2 else [])   # เห็นสลับหาย
    sim.run(30 * 60, lambda t: [])                                                  # ห่มผ้ามิด
    assert "NOT_RETURNED" not in sim.types()


def test_not_returned_ignores_daytime_exit_even_when_night_comes(rules):
    _, sim = make(rules, start=datetime(2026, 12, 15, 19, 40).timestamp())
    _leave(sim)
    sim.run(60 * 60, lambda t: [])
    assert sim.types() == []


def test_not_returned_exit_just_before_window_end_still_tracked(rules):
    _, sim = make(rules, start=datetime(2026, 12, 15, 5, 50).timestamp())
    _leave(sim)
    sim.run(20 * 60, lambda t: [])
    assert "NOT_RETURNED" in sim.types()


def test_not_returned_waits_while_patient_is_still_in_view(rules):
    _, sim = make(rules)
    _leave(sim)
    sim.run(20 * 60, lambda t: [person(1, (0.15, 0.6), "standing")])
    assert "NOT_RETURNED" not in sim.types()
    sim.run(5, lambda t: [])
    assert "NOT_RETURNED" in sim.types()


def test_not_returned_after_camera_gap_gives_time_to_see_patient(rules):
    _, sim = make(rules)
    _leave(sim)
    sim.ts += 30 * 60                                        # กล้องหลุด 30 นาที ระหว่างนั้นผู้ป่วยกลับมานอนแล้ว
    sim.run(60, lambda t: [person(9, IN_BED, "lying")])
    assert "NOT_RETURNED" not in sim.types()


def test_not_returned_two_beds_both_reported(rules):
    zones = parse_zones({"beds": [
        {"bed_id": "1", "polygon": [[0.05, 0.3], [0.3, 0.3], [0.3, 0.6], [0.05, 0.6]]},
        {"bed_id": "2", "polygon": [[0.6, 0.3], [0.9, 0.3], [0.9, 0.6], [0.6, 0.6]]}]}, "t")
    sim = Sim(RulesEngine("t", "101", zones, rules), NIGHT, fps=4.0)
    sim.run(15, lambda t: [person(1, (0.17, 0.45), "lying"), person(2, (0.75, 0.45), "lying")])
    sim.run(10, lambda t: [person(1, (0.17, 0.9), "standing"), person(2, (0.75, 0.9), "standing")])
    sim.run(17 * 60, lambda t: [])
    assert sorted(e.bed_id for e in sim.events if e.type == "NOT_RETURNED") == ["1", "2"]


def test_not_returned_can_be_disabled(rules):
    rules = copy.deepcopy(rules)
    rules["not_returned"]["enabled"] = False
    _, sim = make(rules)
    _leave(sim)
    sim.run(20 * 60, lambda t: [])
    assert "NOT_RETURNED" not in sim.types()


# ------------------------------------------------------------------ โซฟา/เก้าอี้

REST_ZONES = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]]}],
                          "rest": [[[0.6, 0.6], [0.9, 0.6], [0.9, 0.8], [0.6, 0.8]]]}, "t")


def test_lying_on_sofa_is_not_a_fall_but_floor_beside_it_is(rules):
    sim = Sim(RulesEngine("t", "101", REST_ZONES, rules), DAY, fps=8.0)
    sim.run(60, lambda t: [person(1, (0.75, 0.7), "lying")])
    assert sim.types() == []
    sim.run(20, lambda t: [person(1, (0.75, 0.88), "lying")])          # กลิ้งตกจากโซฟาลงพื้น
    assert "FALL" in sim.types() or "ON_FLOOR" in sim.types()


def test_without_rest_zone_same_pose_alerts(rules):
    zones = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]]}]}, "t")
    sim = Sim(RulesEngine("t", "101", zones, rules), DAY, fps=8.0)
    sim.run(60, lambda t: [person(1, (0.75, 0.7), "lying")])
    assert sim.types() != []


# ------------------------------------------------------------------ จุดที่โมเดลหาไม่เจอ = (0,0) แต่ conf 0.3–0.5

def _zero(det, *idx):
    det.keypoints = [(0.0, 0.0, 0.4) if i in idx else k for i, k in enumerate(det.keypoints)]
    return det


def test_missing_hip_reported_at_origin_is_not_averaged():
    d = _zero(person(1, (0.64, 0.31), "sitting_bed"), 12)
    (hx, hy), real = d.hip_px(0.3)
    assert real and abs(hx / 640 - 0.64) < 0.03 and abs(hy / 480 - 0.31) < 0.03
    both = _zero(person(1, (0.64, 0.31), "sitting_bed"), 11, 12)
    assert both.hip_px(0.3)[1] is False and both.torso_px(0.3) is None


def test_eating_in_bed_with_flickering_hip_is_not_a_fall_or_exit(rules):
    """เหตุจริง cam05 18 ธ.ค. 2569: นั่งกินข้าวบนเตียง สะโพกข้างหนึ่งหลุดเป็นพัก ๆ → แจ้งล้มซ้ำหลายครั้ง."""
    _, sim = make(rules)
    occupy(sim, pose="sitting_bed")
    for _ in range(10):
        sim.run(8, lambda t: [person(1, IN_BED, "sitting_bed")])
        sim.run(8, lambda t: [_zero(person(1, IN_BED, "sitting_bed"), 12)])
    assert sim.types() == []


def test_real_fall_still_detected_when_one_hip_is_missing(rules):
    _, sim = make(rules)
    sim.run(3, lambda t: [_zero(person(1, (0.8, 0.6), "standing"), 12)])
    sim.run(10, lambda t: [_zero(person(1, (0.8, 0.85), "lying"), 12)])
    assert "FALL" in sim.types()


# ------------------------------------------------------------------ ตรวจซ้ำก่อนส่งเสียง

FLOOR = (0.8, 0.85)


def test_sure_fall_alerts_without_waiting(rules):
    _, sim = make(rules)
    sim.run(3, lambda t: [person(1, (0.8, 0.6), "standing")])
    t0 = sim.ts
    sim.run(6, lambda t: [person(1, FLOOR, "lying")])
    ev = sim.first("FALL")
    assert ev and ev.ts - t0 < 4 and "rechecked" not in ev.tags and not ev.suppress_alert


def test_weak_fall_is_rechecked_then_alerts_if_still_down(rules):
    eng, sim = make(rules)
    t0 = sim.ts
    sim.run(6, lambda t: [person(1, FLOOR, "lying", conf=0.4)])
    assert sim.types() == [] and eng.risk_summary()[0]["kind"] == "fall_check"
    sim.run(6, lambda t: [person(1, FLOOR, "lying", conf=0.4)])
    ev = sim.first("FALL")
    assert ev and "rechecked" in ev.tags and not ev.suppress_alert
    assert ev.ts - t0 <= rules.fall.on_floor_seconds + 1


def test_weak_fall_that_resolves_is_recorded_silently_and_does_not_mask_real_fall(rules):
    eng, sim = make(rules)
    sim.run(5, lambda t: [person(1, FLOOR, "lying", conf=0.4)])
    sim.run(8, lambda t: [person(1, (0.8, 0.6), "standing", conf=0.4)])
    assert [(e.type, e.suppress_alert) for e in sim.events] == [("FALL", True)] and "unsure" in sim.events[0].tags
    assert eng.risk_summary() == []
    sim.run(6, lambda t: [person(1, FLOOR, "lying")])                     # ล้มจริงภายใน 60 วินาที ต้องไม่ถูกกลืน
    assert [e.suppress_alert for e in sim.events] == [True, False]


def test_person_vanishing_during_recheck_alerts_but_flash_detection_does_not(rules):
    _, sim = make(rules)
    sim.run(12, lambda t: [person(1, (0.8, 0.6), "standing", conf=0.4)])
    sim.run(5, lambda t: [person(1, FLOOR, "lying", conf=0.4)])
    sim.run(6, lambda t: [])
    ev = sim.first("FALL")
    assert ev and "lost_view" in ev.tags and not ev.suppress_alert
    _, sim = make(rules)
    sim.run(5, lambda t: [person(2, FLOOR, "lying", conf=0.4)])
    sim.run(6, lambda t: [])
    assert [(e.type, e.suppress_alert) for e in sim.events] == [("FALL", True)]


def test_full_frame_box_without_body_is_ignored(rules):
    from yamratri.types import Detection

    ghost = lambda: Detection(5, (3, 2, 638, 478), 0.7, [(0.0, 0.0, 0.4)] * 17, 640, 480)  # noqa: E731
    _, sim = make(rules)
    sim.run(60, lambda t: [ghost()])
    assert sim.types() == []


# ------------------------------------------------------------------ ของที่ไม่ใช่คน (ตุ๊กตา cam08 21 ธ.ค. 2569)

DOLL = (0.36, 0.52)
IGN = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.3], [0.0, 0.3]]}],
                   "ignore": [[[0.31, 0.38], [0.41, 0.38], [0.41, 0.62], [0.31, 0.62]]]}, "t")


def _doll():
    return person(9, DOLL, "standing", body=BODY * 0.4)


def test_doll_in_ignore_zone_is_not_a_person(rules):
    eng = RulesEngine("t", "101", IGN, rules)
    assert eng.drop_ignored([_doll()]) == []
    sim = Sim(eng, NIGHT, fps=4.0)
    sim.run(15, lambda t: [person(1, (0.1, 0.15), "lying")])
    sim.run(10, lambda t: [person(1, (0.1, 0.5), "standing"), _doll()])   # ลุกขณะที่ตุ๊กตายังอยู่
    ev = sim.first("BED_EXIT")
    assert ev and "assisted" not in ev.tags and not ev.suppress_alert     # ตุ๊กตาต้องไม่ถูกนับเป็นผู้ช่วย


def test_real_person_crossing_ignore_zone_still_counts(rules):
    eng = RulesEngine("t", "101", IGN, rules)
    walker = person(2, DOLL, "standing")                    # ตัวเต็มคน ใหญ่กว่ากรอบ
    assert eng.drop_ignored([walker]) == [walker]
    sim = Sim(eng, DAY, fps=8.0)
    sim.run(3, lambda t: [person(2, (0.36, 0.5), "standing")])
    sim.run(10, lambda t: [person(2, (0.36, 0.7), "lying")])
    assert "FALL" in sim.types()


# ------------------------------------------------------------------ ผู้ป่วยนอนบนเตียงตัวเอง (cam05 21 ธ.ค. 2569)

def _hip_off(det, x):
    det.keypoints = [(x * 640, k[1], k[2]) if i in (11, 12) else k for i, k in enumerate(det.keypoints)]
    return det


def test_patient_lying_on_own_bed_with_hip_off_outline_is_not_a_fall(rules):
    _, sim = make(rules)
    occupy(sim)
    d = _hip_off(person(1, (0.55, 0.5), "lying"), 0.68)   # จุดสะโพกคลาดออกนอกกรอบ แต่ตัวยังทับเตียง
    assert not point_in_polygon(d.norm(d.hip_px(0.3)[0]), ZONES.beds[0].polygon)
    sim.run(60, lambda t: [_hip_off(person(1, (0.55, 0.5), "lying"), 0.68)])
    assert [e.type for e in sim.events if e.type in ("FALL", "ON_FLOOR")] == []


def test_patient_rolling_out_of_own_bed_still_falls(rules):
    _, sim = make(rules)
    occupy(sim)
    sim.run(12, lambda t: [person(1, (0.47, 0.88), "lying")])
    assert "FALL" in sim.types() or "ON_FLOOR" in sim.types()


def test_stranger_lying_over_bed_edge_is_still_checked(rules):
    _, sim = make(rules)
    sim.run(30, lambda t: [_hip_off(person(5, (0.55, 0.5), "lying"), 0.68)])
    assert "FALL" in sim.types() or "ON_FLOOR" in sim.types()


# ------------------------------------------------------------------ คนไกล ๆ ตัวถูกขอบภาพตัด (cam07 21 ธ.ค. 2569)

def _cut(det, x1, y1, x2, y2):
    """กรอบถูกขอบภาพตัด และมองไม่เห็นไหล่/สะโพกชัด"""
    det.bbox = (x1 * 640, y1 * 480, x2 * 640, y2 * 480)
    det.keypoints = [(0.0, 0.0, 0.2)] * 17
    return det


NO_FLOOR = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.3, 0.35], [0.65, 0.35], [0.65, 0.7], [0.3, 0.7]]}]}, "t")


def test_person_cut_by_frame_edge_is_not_lying(rules):
    sim = Sim(RulesEngine("t", "101", NO_FLOOR, rules), DAY, fps=8.0)          # ไม่วาดพื้น = ทั้งภาพนับเป็นพื้น
    sim.run(30, lambda t: [_cut(person(4, (0.9, 0.1), "standing"), 0.88, 0.0, 0.99, 0.08)])  # ชิดขอบบน
    sim.run(30, lambda t: [_cut(person(5, (0.97, 0.4), "standing"), 0.93, 0.3, 1.0, 0.36)])  # ชิดขอบขวา
    assert [e.type for e in sim.events if e.type in ("FALL", "ON_FLOOR")] == []


def test_same_shape_away_from_edge_still_alerts(rules):
    sim = Sim(RulesEngine("t", "101", NO_FLOOR, rules), DAY, fps=8.0)
    sim.run(30, lambda t: [_cut(person(6, (0.13, 0.84), "standing"), 0.05, 0.8, 0.21, 0.88)])
    assert "ON_FLOOR" in sim.types() or "FALL" in sim.types()


def test_real_fall_at_frame_edge_still_alerts(rules):
    _, sim = make(rules)
    sim.run(3, lambda t: [person(7, (0.93, 0.6), "standing")])
    sim.run(12, lambda t: [person(7, (0.93, 0.85), "lying")])
    assert "FALL" in sim.types() or "ON_FLOOR" in sim.types()


# ------------------------------------------------------------------ นอนนิ่งทับเตียงตัวเองบางส่วน (กรอบเตียงวาดไม่ครอบ · cam05 21 ธ.ค. 2569)

def _settle(rules, start=(0.64, 0.5), seconds=40):
    _, sim = make(rules)
    sim.run(seconds, lambda t: [person(1, start, "lying")])
    return sim


def test_patient_still_over_part_of_own_bed_is_not_a_fall(rules):
    d = person(1, (0.70, 0.5), "lying")
    ov = RulesEngine._bed_overlap(d, ZONES.beds[0].polygon)
    assert 0.25 <= ov < 0.5, ov                         # กรอบเตียงครอบตัวไม่ถึงครึ่ง = ตัวแก้เดิมไม่ช่วย
    sim = _settle(rules)
    sim.run(80, lambda t: [_hip_off(person(1, (0.70, 0.5), "lying"), 0.68)])
    assert [e.type for e in sim.events if e.type in ("FALL", "ON_FLOOR")] == []


def test_patient_sliding_off_bed_still_falls_even_if_partly_over_bed(rules):
    sim = _settle(rules)
    sim.run(30, lambda t: [person(1, (0.64, 0.5), "lying")])
    sim.run(20, lambda t: [_hip_off(person(1, (0.64 + 0.14 * min(1.0, t / 4.0), 0.5 + 0.38 * min(1.0, t / 4.0)), "lying"), 0.68)])
    assert "FALL" in sim.types() or "ON_FLOOR" in sim.types()


# ------------------------------------------------------------------ ท่าล้มสั้น ๆ ต้องมีบันทึก (ไม่ส่งเสียง)

ON_GROUND = (0.20, 0.85)


@pytest.mark.parametrize("after", ["gone", "stands_up"])
def test_short_fall_is_recorded_quietly(rules, after):
    eng, sim = make(rules)
    sim.run(2.0, lambda t: [person(9, ON_GROUND, "lying")])
    assert "FALL" not in sim.types()
    sim.run(8.0, lambda t: [] if after == "gone" else [person(9, ON_GROUND, "standing")])
    falls = [e for e in sim.events if e.type == "FALL"]
    assert len(falls) == 1
    assert falls[0].suppress_alert and {"unsure", "brief"} <= set(falls[0].tags)


def test_flicker_is_not_recorded(rules):
    eng, sim = make(rules)
    sim.run(0.5, lambda t: [person(9, ON_GROUND, "lying")])
    sim.run(8.0, lambda t: [])
    assert "FALL" not in sim.types()


def test_brief_record_does_not_block_real_fall(rules):
    eng, sim = make(rules)
    sim.run(2.0, lambda t: [person(9, ON_GROUND, "lying")])
    sim.run(6.0, lambda t: [])
    sim.run(15.0, lambda t: [person(10, ON_GROUND, "lying")])
    real = [e for e in sim.events if e.type == "FALL" and not e.suppress_alert]
    assert len(real) == 1


def test_fall_beside_bed_overlapping_box_is_recorded_quietly(rules):
    """โผล่มานอนติดขอบเตียง (สะโพกนอกกรอบ แต่กรอบตัวยังซ้อนเตียงเกินครึ่ง) — ไม่แจ้งเสียง แต่ต้องมีบันทึก"""
    eng, sim = make(rules)
    occupy(sim)
    sim.run(25.0, lambda t: [person(2, (0.47, 0.705), "lying")])
    falls = [e for e in sim.events if e.type == "FALL"]
    assert len(falls) == 1
    assert falls[0].suppress_alert and "brief" in falls[0].tags
