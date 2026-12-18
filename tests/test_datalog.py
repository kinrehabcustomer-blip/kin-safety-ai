import json

import numpy as np

from synth import person
from yamratri.config import Section, load_rules, parse_zones
from yamratri.datalog import DataCollector
from yamratri.rules import RulesEngine

ZONES = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.3, 0.35], [0.65, 0.35], [0.65, 0.7], [0.3, 0.7]]}]}, "t")


def test_collector_writes_poses_and_images(tmp_path):
    rules = load_rules()
    eng = RulesEngine("cam01", "101", ZONES, rules)
    dc = DataCollector(tmp_path, Section({"pose_hz": 1, "image_every_people_s": 5, "jpeg_quality": 80, "max_gb": 1}))
    frame = np.zeros((480, 640, 3), np.uint8)
    for i in range(30):
        ts = 1_800_000_000.0 + i * 0.5
        dets = [person(1, (0.47, 0.52), "lying")]
        eng.process(ts, dets)
        dc.add("cam01", ts, frame, dets, eng)
    dc.close()
    day = next(tmp_path.iterdir())
    lines = (day / "poses_cam01.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    assert 13 <= len(lines) <= 16 and len(rec["tracks"][0]["kp"]) == 17 and rec["tracks"][0]["role"] in ("unknown", "patient")
    assert 2 <= len(list((day / "cam01").glob("*.jpg"))) <= 4


def test_collector_stops_images_at_cap(tmp_path):
    dc = DataCollector(tmp_path, Section({"max_gb": 0.000001, "image_every_people_s": 0}))
    dc.used = dc.max_bytes
    eng = RulesEngine("cam01", "101", ZONES, load_rules())
    dc.add("cam01", 1_800_000_000.0, np.zeros((480, 640, 3), np.uint8), [], eng)
    dc.close()
    assert not list(tmp_path.rglob("*.jpg"))
