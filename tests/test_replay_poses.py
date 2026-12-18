"""ตัวตรวจย้อนหลัง: นับเหตุที่กดแจ้งผิด/แจ้งถูกให้ถูกฝั่ง."""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from synth import H, W, person
from yamratri.db import EventDB
from yamratri.types import Event

ROOT = Path(__file__).parent.parent


def _line(ts, det):
    b = det.bbox
    return json.dumps({"t": ts, "cam": "camX", "beds": {}, "tracks": [{
        "id": det.track_id, "conf": det.conf, "bbox": [b[0] / W, b[1] / H, b[2] / W, b[3] / H],
        "kp": [[x / W, y / H, c] for x, y, c in det.keypoints]}]})


def test_report_compares_with_labels(tmp_path):
    t0 = datetime(2026, 12, 18, 14, 0, 0).timestamp()
    d = tmp_path / "dataset" / "2026-12-18"
    d.mkdir(parents=True)
    rows = [_line(t0 + i, person(1, (0.5, 0.5), "standing")) for i in range(60)]
    rows += [_line(t0 + 60 + i, person(1, (0.5, 0.8), "lying")) for i in range(30)]
    (d / "poses_camX.jsonl").write_text("\n".join(rows) + '\n{"t": 1, "tra', encoding="utf-8")
    db = EventDB(tmp_path / "events.db")
    for dt, label in ((10, "false_positive"), (64, "true_positive"), (-300, "true_positive")):
        e = Event(type="FALL", ts=t0 + dt, camera_id="camX")
        db.insert_event(e)
        db.set_label(e.id, label, "t")
    db.close()
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "replay_poses.py"), "--data", str(tmp_path)],
                       capture_output=True, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr
    assert "ไม่แจ้งแล้ว 1 · ยังแจ้งผิดอยู่ 0" in r.stdout
    assert "ยังจับได้ 1 · หายไป 1" in r.stdout and "ต้องตรวจก่อน" in r.stdout
