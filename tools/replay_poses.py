#!/usr/bin/env python3
"""ตรวจตัวเอง: เล่นข้อมูลโครงกระดูกที่บันทึกไว้ผ่านกฎชุดปัจจุบัน แล้วเทียบกับที่เจ้าหน้าที่กด "แจ้งถูก/แจ้งผิด".

    nice -n 19 .venv/bin/python tools/replay_poses.py                 # วันล่าสุด
    nice -n 19 .venv/bin/python tools/replay_poses.py --day 2026-12-18 --sure-conf 0.6

- อ่านอย่างเดียว: ไม่แก้กฎ ไม่เทรนโมเดล ไม่เปิดภาพ
- ข้อมูลที่บันทึกมี 1 ภาพ/วินาที (ระบบจริงเร็วกว่า) ตัวเลขจึงใช้ "เทียบก่อน-หลังปรับค่า" ไม่ใช่จำนวนจริง
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from yamratri.config import DATA_DIR, Section, load_rules, load_zones  # noqa: E402
from yamratri.db import EventDB  # noqa: E402
from yamratri.rules import RulesEngine  # noqa: E402
from yamratri.types import TYPE_TH, Detection, Event  # noqa: E402

DOWN = ("FALL", "ON_FLOOR")
NEAR_S = 30.0


def frames(path: Path, w: int = 704, h: int = 576) -> Iterator[Tuple[float, List[Detection]]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:                        # บรรทัดสุดท้ายอาจยังเขียนไม่เสร็จ
                continue
            yield r["t"], [Detection(t["id"], (t["bbox"][0] * w, t["bbox"][1] * h, t["bbox"][2] * w, t["bbox"][3] * h),
                                     t["conf"], [(x * w, y * h, c) for x, y, c in t["kp"]], w, h) for t in r["tracks"]]


def replay(path: Path, rules: Section, zones_dir: Optional[Path] = None) -> List[Event]:
    cam = path.stem.replace("poses_", "")
    eng = RulesEngine(cam, cam, load_zones(cam, zones_dir), rules)
    return [e for ts, dets in frames(path) for e in eng.process(ts, dets)]


def same(kind: str, ts: float, events: List[Event]) -> bool:
    ok = DOWN if kind in DOWN else (kind,)
    return any(e.type in ok and not e.suppress_alert and abs(e.ts - ts) <= NEAR_S for e in events)


def main() -> int:
    ap = argparse.ArgumentParser(description="ตรวจกฎกับข้อมูลที่บันทึกไว้")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--day")
    ap.add_argument("--sure-conf", type=float)
    a = ap.parse_args()
    logging.disable(logging.CRITICAL)
    base = a.data / "dataset"
    day = a.day or max((p.name for p in base.glob("20*") if p.is_dir()), default="")
    files = sorted((base / day).glob("poses_*.jsonl")) if day else []
    if not files:
        print("ไม่มีข้อมูลโครงกระดูกใน %s" % base)
        return 1
    rules = load_rules()
    if a.sure_conf is not None:
        rules["fall"]["sure_conf"] = a.sure_conf

    found: Dict[str, List[Event]] = {}
    loud, quiet = collections.Counter(), collections.Counter()
    for p in files:
        cam = p.stem.replace("poses_", "")
        found[cam] = replay(p, rules)
        for e in found[cam]:
            (quiet if e.suppress_alert else loud)[e.type] += 1
    print("ข้อมูลวันที่ %s · %d กล้อง" % (day, len(files)))
    for t, name in TYPE_TH.items():
        if loud[t] or quiet[t]:
            print("  %-22s แจ้ง %3d · บันทึกอย่างเดียว %3d" % (name, loud[t], quiet[t]))

    db_path = a.data / "events.db"
    if not db_path.exists():
        return 0
    db = EventDB(db_path)
    rows = [r for r in db.list_events(date_from=day, date_to=day, limit=100000)
            if r.get("label") and r["camera_id"] in found]
    wrong = [r for r in rows if r["label"] == "false_positive"]
    right = [r for r in rows if r["label"] == "true_positive"]
    still = [r for r in wrong if same(r["type"], float(r["ts"]), found[r["camera_id"]])]
    lost = [r for r in right if not same(r["type"], float(r["ts"]), found[r["camera_id"]])]
    print("\nที่กด “แจ้งผิด” %d เหตุ: ตอนนี้ไม่แจ้งแล้ว %d · ยังแจ้งผิดอยู่ %d" % (len(wrong), len(wrong) - len(still), len(still)))
    print("ที่กด “แจ้งถูก” %d เหตุ: ยังจับได้ %d · หายไป %d%s" % (
        len(right), len(right) - len(lost), len(lost), "  << ต้องตรวจก่อนใช้กฎชุดนี้" if lost else ""))
    for r in still + lost:
        print("  %s %s %s" % (datetime.fromtimestamp(float(r["ts"])).strftime("%H:%M:%S"), r["camera_id"], TYPE_TH.get(r["type"], r["type"])))
    db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
