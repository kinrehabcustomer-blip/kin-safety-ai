"""ป้ายสถานการณ์ที่เตียง (ตามฟอร์มทดสอบ 8 แบบ) — ทดสอบด้วยท่าจำลอง ไม่ได้แปลว่าแม่นในห้องจริง"""
from types import SimpleNamespace

from synth import person
from yamratri.bed_scene import SCENE_TH, BedScenes
from yamratri.config import load_rules, parse_zones

ZONES = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.3, 0.3], [0.65, 0.3], [0.65, 0.8], [0.3, 0.8]]}]}, "c")
RULES = load_rules()


def track(det, hip, ts, assisted=False, role="patient"):
    return SimpleNamespace(occupant_of="1", exited=False, det=det, last_seen=ts, role=role, hip=hip,
                           assisted=lambda t: assisted)


def run(dets_fn, motion_fn=lambda t: {}, seconds=6, fps=2.5, assisted=False):
    sc, t, label = BedScenes("c", ZONES, RULES), 1000.0, ""
    for i in range(int(seconds * fps)):
        t = 1000.0 + i / fps
        det, hip = dets_fn(t)
        tracks = {1: track(det, hip, t, assisted)} if det is not None else {}
        sc.update(t, [det] if det is not None else [], SimpleNamespace(tracks=tracks), {"1": motion_fn(t)})
    return sc.summary().get("1", {}).get("code", "")


def lying(x=0.47, y=0.55):
    return lambda t: (person(1, (x, y), "lying", body=160), (x, y))


def test_scene_labels_cover_the_form():
    assert {"legs_bare", "legs_covered", "sit_edge", "turning", "blanket", "passing", "reach", "caregiver"} <= set(SCENE_TH)


def test_nothing_special_lying_still_shows_no_scene():
    assert run(lying()) == ""


def test_bare_legs_over_edge():
    # สะโพกอยู่ในเตียง ขาห้อยพ้นขอบล่าง
    assert run(lambda t: (person(1, (0.47, 0.78), "legs_hanging", body=160), (0.47, 0.78))) == "legs_bare"


def test_legs_under_blanket_from_bed_motion():
    mo = lambda t: {"over": True, "over_kind": "over_moving", "state": "still"}  # noqa: E731
    assert run(lambda t: (None, None), mo) == "legs_covered"


def test_blanket_fell_still_object_over_edge():
    mo = lambda t: {"over": True, "over_kind": "over_still", "state": "still"}  # noqa: E731
    assert run(lambda t: (None, None), mo) == "blanket"


def test_turning_when_body_moves_and_nobody_else_near():
    mo = lambda t: {"state": "moving", "others": False}  # noqa: E731
    assert run(lying(), mo) == "turning"


def test_sitting_at_edge_vs_in_bed():
    assert run(lambda t: (person(1, (0.47, 0.76), "standing", body=160), (0.47, 0.76))) == "sit_edge"
    assert run(lambda t: (person(1, (0.47, 0.55), "standing", body=160), (0.47, 0.55))) == "sit_bed"


def test_reaching_arm_out_of_bed():
    def dets(t):
        d = person(1, (0.47, 0.55), "lying", body=160)
        kp = [tuple(k) for k in d.keypoints]
        kp[9] = (0.72 * d.frame_w, 0.55 * d.frame_h, 0.9)           # ข้อมือขวาอยู่นอกขอบเตียงด้านขวา
        d.keypoints = kp
        return d, (0.47, 0.55)
    assert run(dets) == "reach"


def test_passing_then_caregiver_by_how_long_someone_stays():
    near = lambda t: {"others": True, "state": "still"}  # noqa: E731
    assert run(lying(), near, seconds=4) == "passing"
    assert run(lying(), near, seconds=12) == "caregiver"
    assert run(lying(), lambda t: {"others": False}, seconds=4, assisted=True) == ""   # ไม่มีคนอื่นติดเตียง ไม่ขึ้น


def test_flicker_is_held_not_dropped():
    sc = BedScenes("c", ZONES, RULES)
    for i in range(10):                                           # 4 วินาที ขาพ้นขอบ
        t = 1000.0 + i * 0.4
        d = person(1, (0.47, 0.78), "legs_hanging", body=160)
        sc.update(t, [d], SimpleNamespace(tracks={1: track(d, (0.47, 0.78), t)}), {})
    assert sc.summary()["1"]["code"] == "legs_bare"
    t += 0.4                                                      # หายไป 1 เฟรม ป้ายต้องค้าง
    sc.update(t, [], SimpleNamespace(tracks={}), {})
    assert sc.summary()["1"]["code"] == "legs_bare"
    sc.update(t + 3.0, [], SimpleNamespace(tracks={}), {})
    assert "1" not in sc.summary()
