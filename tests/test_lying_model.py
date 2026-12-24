"""โมเดลแยกนอน/ยืน: ใช้ต้นไม้ปลอม ไม่ใช้โมเดลหรือข้อมูลจริง."""
from __future__ import annotations

import json
import math
from datetime import datetime

import pytest

from yamratri import rules as rules_mod
from yamratri.config import load_rules, parse_zones
from yamratri.lying_model import N_FEATURES, LyingModel, features, load_model
from yamratri.rules import RulesEngine
from yamratri.types import Detection

W, H, L = 704, 576, 260.0
ZONES = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.40, 0.25], [0.58, 0.25], [0.58, 0.80], [0.40, 0.80]]}],
                     "rest": [[[0.80, 0.3], [0.99, 0.3], [0.99, 0.8], [0.80, 0.8]]]}, "t")
BED, FLOOR = (345.0, 300.0), (480.0, 300.0)
BODY = {0: (-.45, 0), 5: (-.32, .09), 6: (-.32, -.09), 11: (0, .06), 12: (0, -.06), 13: (.24, .06), 14: (.24, -.06),
        15: (.47, .06), 16: (.47, -.06)}


def fake(value):
    return LyingModel({"base": 0.0, "n_features": N_FEATURES, "trees": [[[value]]]})


def body(tid, hip):
    kp = [(0.0, 0.0, 0.0)] * 17
    for i, (u, v) in BODY.items():
        kp[i] = (hip[0] - v * L, hip[1] + u * L, 0.8)
    xs, ys = zip(*[(x, y) for x, y, c in kp if c])
    return Detection(tid, (min(xs) - 10, min(ys) - 10, max(xs) + 10, max(ys) + 10), 0.7, kp, W, H)


def run(value, path, seconds=20, drift=0.0):
    e = RulesEngine("t", "t", ZONES, load_rules())
    e.lying_model = fake(value) if value is not None else None
    ts, out, n = datetime(2026, 12, 15, 14).timestamp(), [], 0
    for hip, sec in path:
        for _ in range(int(sec * 2)):
            out += e.process(ts, [body(1, (hip[0], hip[1] + drift * n))])
            ts, n = ts + 0.5, n + 1
    return [x for x in out if "lying_model" in x.tags]


@pytest.mark.parametrize("lying", [2, 15, 120])
def test_fall_beside_vertical_bed_recorded_once_without_sound(lying):
    got = run(5.0, [(BED, lying), (FLOOR, 60)])
    assert len(got) == 1 and got[0].type == "FALL" and got[0].suppress_alert and got[0].confidence > 0.9


def test_not_recorded_when_standing_on_bed_resting_moving_or_no_model():
    assert not run(-5.0, [(BED, 10), (FLOOR, 30)])
    assert not run(5.0, [(BED, 60)])
    assert not run(5.0, [((630.0, 300.0), 30)])
    assert not run(5.0, [(FLOOR, 5)])
    assert not run(5.0, [((480.0, 200.0), 20)], drift=6.0)
    assert not run(None, [(BED, 10), (FLOOR, 30)])


def test_quiet_record_does_not_swallow_a_loud_fall():
    e = RulesEngine("t", "t", ZONES, load_rules())
    mk = lambda ts, tags: rules_mod.Event(type="FALL", ts=ts, camera_id="t", tags=tags)  # noqa: E731
    assert e._pass_cooldown(mk(1000.0, ["unsure", "lying_model"]))
    assert not e._pass_cooldown(mk(1100.0, ["unsure", "lying_model"]))
    assert e._pass_cooldown(mk(1101.0, []))


def test_tree_walk_missing_values_and_bad_file(tmp_path):
    m = LyingModel({"base": 0.0, "n_features": N_FEATURES, "trees": [[[0, 0.5, True, 1, 2], [3.0], [-3.0]]]})
    f = [0.0] * N_FEATURES
    assert m.score(f) > 0.9 and m.score([0.9] + f[1:]) < 0.1 and m.score([math.nan] + f[1:]) > 0.9
    assert len(features(body(1, BED))) == N_FEATURES
    assert load_model(str(tmp_path / "none.json")) is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"base": 0, "trees": [], "n_features": 1}))
    assert load_model(str(bad)) is None
