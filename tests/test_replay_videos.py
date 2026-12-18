"""Integration test กับคลิปจริงใน tests/videos/ (ต้องมีไฟล์ <name>.expect.yaml คู่กัน) — ใช้โมเดลจริง.

ไม่มีคลิป = skip · รัน:  pytest tests/test_replay_videos.py -v
"""
from pathlib import Path

import pytest
import yaml

from yamratri.config import load_rules, load_zones, parse_zones
from yamratri.main import parse_start_time, run_replay

VID_DIR = Path(__file__).parent / "videos"
CASES = sorted(p for p in VID_DIR.glob("*.expect.yaml"))


@pytest.mark.skipif(not CASES, reason="no clips with .expect.yaml in tests/videos/")
@pytest.mark.parametrize("expect_file", CASES, ids=[p.name.replace(".expect.yaml", "") for p in CASES])
def test_clip(expect_file, tmp_path):
    pytest.importorskip("ultralytics")
    spec = yaml.safe_load(expect_file.read_text(encoding="utf-8")) or {}
    stem = expect_file.name[: -len(".expect.yaml")]
    clips = [p for p in VID_DIR.iterdir() if p.stem == stem and p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov")]
    assert clips, "clip for %s not found" % stem
    cam = str(spec.get("camera", "cam01"))
    zones = parse_zones(spec["zones"], cam) if spec.get("zones") else load_zones(cam)
    events = run_replay(str(clips[0]), cam, load_rules(), zones=zones, out_dir=tmp_path,
                        start_ts=parse_start_time(spec.get("start_time", "02:00")), write_video=False)
    got = [e.type for e in events if not e.repeat]
    assert got == list(spec.get("expected", [])), "events: %s" % [(e.type, e.tags) for e in events]
