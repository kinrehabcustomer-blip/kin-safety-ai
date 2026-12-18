"""บันทึกสุขภาพระบบทุก N วินาทีลง data/logs/overnight.csv (ใช้ดูผลตอนเช้า) — รัน: python3 tools/overnight_log.py [วินาที]"""
import json
import shutil
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/logs/overnight.csv"
every = int(sys.argv[1]) if len(sys.argv) > 1 else 300
OUT.parent.mkdir(parents=True, exist_ok=True)
if not OUT.exists():
    OUT.write_text("time,mem_avail_mb,disk_free_gb,data_mb,cams_online,min_fps,max_infer_ms,fall,on_floor,bed_exit,system,status_age_s\n")
while True:
    try:
        mem = [int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0]
        d = json.loads((ROOT / "data/status.json").read_text())
        cams = [c for c in d.get("cameras", []) if c.get("online")]
        fps = min([c.get("fps") or 0 for c in cams] or [0])
        inf = max([c.get("infer_ms") or 0 for c in cams] or [0])
        con = sqlite3.connect(str(ROOT / "data/events.db"), timeout=5)
        n = dict(con.execute("select type,count(*) from events where ts>=? group by type", (time.time() - 86400,)).fetchall())
        con.close()
        data_mb = sum(f.stat().st_size for f in (ROOT / "data").rglob("*") if f.is_file()) // 1048576
        row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), mem, shutil.disk_usage(ROOT).free // 2**30, data_mb,
               len(cams), round(fps, 1), round(inf), n.get("FALL", 0), n.get("ON_FLOOR", 0), n.get("BED_EXIT", 0),
               n.get("CAMERA_OFFLINE", 0) + n.get("CAMERA_ONLINE", 0), round(time.time() - float(d.get("updated", 0)))]
    except Exception as ex:  # noqa: BLE001
        row = [datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "ERR:%s" % type(ex).__name__] + [""] * 10
    with OUT.open("a") as f:
        f.write(",".join(map(str, row)) + "\n")
    time.sleep(every)
