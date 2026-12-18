#!/usr/bin/env python3
"""ตัวช่วยรับคำขอจากแชท Claude ตอนเจ้าของไม่อยู่หน้าเครื่อง (ทำได้ 3 อย่างเท่านั้น)

    .venv/bin/python tools/remote_helper.py install     # ติดตั้ง (ถามก่อนทุกเรื่องสำคัญ) หมดอายุเองใน 3 วัน
    .venv/bin/python tools/remote_helper.py remove      # ถอนออกทันที

Claude วางไฟล์คำขอใน ~/Documents/kin-safety-ai/requests/request.json (โฟลเดอร์ที่เจ้าของอนุญาตไว้แล้ว):
  {"id": "...", "action": "status"}                     สถานะระบบ หน่วยความจำ เขตเวลา
  {"id": "...", "action": "find-cameras"}               หากล้องที่ยังไม่อยู่ในระบบ (อ่านอย่างเดียว)
  {"id": "...", "action": "update", "commit": "<sha>"}  อัปเดตเป็น commit ที่ระบุบน main แล้ว restart
อย่างอื่นถูกปฏิเสธ · ผลลัพธ์ลง logs/remote_helper.log · ไม่อ่านและไม่แสดง .env

update: ต้องได้รับอนุญาตตอนติดตั้ง · ไม่ทำช่วงเฝ้ากลางคืน · กล้องกลับมาไม่ครบ → ย้อนกลับเวอร์ชันเดิมเอง
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
REQUEST = Path.home() / "Documents" / "kin-safety-ai" / "requests" / "request.json"
STATE = ROOT / "data" / "remote_helper.json"
RESULT = ROOT / "logs" / "remote_helper.log"
APP_LOG = ROOT / "logs" / "yamratri.log"
UNIT = Path.home() / ".config" / "systemd" / "user" / "yamratri-helper.service"
PY = str(ROOT / ".venv" / "bin" / "python")
DAYS = 3
QUIET_HOURS = (19, 7)            # ไม่อัปเดตช่วง 19:00–07:00 (ครอบช่วงเฝ้า 20:00–06:00)
SHA = re.compile(r"^[0-9a-f]{40}$")


def sh(cmd: List[str], timeout: float = 120.0) -> Tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as ex:
        return 1, type(ex).__name__


def say(text: str) -> None:
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    with RESULT.open("a", encoding="utf-8") as f:
        f.write("%s %s\n" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), text))
    print(text, flush=True)


def load() -> Dict[str, Any]:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def store(s: Dict[str, Any]) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s), encoding="utf-8")


# ---------------------------------------------------------------- งานที่ทำได้

def status() -> str:
    parts = []
    for name, cmd in (("service", ["systemctl", "--user", "is-active", "yamratri"]), ("commit", ["git", "log", "--oneline", "-1"]),
                      ("แก้ในเครื่อง", ["git", "status", "--short"]), ("เวลา", ["date", "+%F %T %Z %z"]), ("หน่วยความจำ", ["free", "-m"])):
        parts.append("%s: %s" % (name, sh(cmd, 20)[1]))
    return "\n".join(parts)


def find_cameras() -> str:
    return sh([PY, "tools/find_cameras.py"], 600)[1]


def expected_cameras() -> int:
    code, out = sh([PY, "-c", "from yamratri.config import *; load_env(); print(sum(1 for c in load_cameras() if c.enabled and c.rtsp_url()))"], 60)
    return int(out.splitlines()[-1]) if code == 0 and out and out.splitlines()[-1].isdigit() else -1


def restart_ok(want: int, wait_s: float = 240.0) -> Tuple[bool, str]:
    """restart แล้วรอจนทุกกล้องที่ตั้งไว้เปิดสตรีมได้."""
    start = APP_LOG.stat().st_size if APP_LOG.exists() else 0
    code, out = sh(["systemctl", "--user", "restart", "yamratri"], 300)
    if code != 0:
        return False, "restart ไม่สำเร็จ: " + out
    until, up = time.time() + wait_s, set()
    while time.time() < until:
        time.sleep(3)
        try:
            with APP_LOG.open("rb") as f:
                f.seek(start if APP_LOG.stat().st_size >= start else 0)
                up = set(re.findall(r"\[(\w+)\] stream opened", f.read().decode("utf-8", "replace")))
        except OSError:
            continue
        if want > 0 and len(up) >= want:
            time.sleep(20)                       # เปิดครบแล้วต้องอยู่รอดต่ออีกสักครู่ (เช่นหน่วยความจำไม่พอ)
            ok = sh(["systemctl", "--user", "is-active", "yamratri"], 20)[1] == "active"
            return ok, "กล้อง %d/%d" % (len(up), want)
    return False, "กล้อง %d/%d" % (len(up), want)


def update(commit: str, allowed: bool, now: datetime) -> str:
    if not SHA.match(commit or ""):
        return "ปฏิเสธ: commit ไม่ถูกรูปแบบ"
    if not allowed:
        return "ปฏิเสธ: เจ้าของยังไม่อนุญาตให้ restart เอง"
    if now.hour >= QUIET_HOURS[0] or now.hour < QUIET_HOURS[1]:
        return "ปฏิเสธ: ช่วงเฝ้ากลางคืน รอหลัง %02d:00" % QUIET_HOURS[1]
    old = sh(["git", "rev-parse", "HEAD"])[1]
    if sh(["git", "symbolic-ref", "--short", "HEAD"])[1] != "main":
        return "ปฏิเสธ: เครื่องนี้ไม่ได้อยู่ที่ branch main"
    code, out = sh(["git", "fetch", "origin", "main"], 180)
    if code != 0:
        return "ดึงจาก GitHub ไม่ได้: " + out
    if sh(["git", "merge-base", "--is-ancestor", commit, "origin/main"])[0] != 0:
        return "ปฏิเสธ: commit นี้ไม่ได้อยู่บน main"
    code, out = sh(["git", "merge", "--ff-only", commit])
    if code != 0:
        return "ไม่ได้อัปเดต (ไฟล์ในเครื่องถูกแก้ไว้): " + out
    want = expected_cameras()
    if want <= 0:
        sh(["git", "reset", "--keep", old])
        return "โค้ดใหม่เปิดไม่ผ่าน ย้อนกลับแล้ว ไม่ได้ restart"
    ok, detail = restart_ok(want)
    if ok:
        return "อัปเดตสำเร็จ %s → %s · %s" % (old[:7], commit[:7], detail)
    code, out = sh(["git", "reset", "--keep", old])
    if code != 0:
        return "!! ตัวใหม่มีปัญหา (%s) และย้อนกลับไม่ได้: %s" % (detail, out)
    back, detail2 = restart_ok(expected_cameras())
    return "ตัวใหม่มีปัญหา (%s) ย้อนกลับเวอร์ชันเดิม%s · %s" % (detail, "แล้ว" if back else " แต่ยังไม่ปกติ !!", detail2)


def handle(raw: str, state: Dict[str, Any], now: datetime) -> bool:
    """ทำคำขอ 1 รายการ (id เดิมไม่ทำซ้ำ) · คืน True ถ้าได้ทำ."""
    try:
        req = json.loads(raw)
        rid, action = str(req["id"])[:64], str(req["action"])
    except (ValueError, KeyError, TypeError):
        return False
    if rid == state.get("last_id"):
        return False
    state["last_id"] = rid
    store(state)                                  # จดก่อนทำ: ค้างกลางทางก็ไม่วนทำซ้ำ
    say("=== เริ่ม %s (%s)" % (action, rid))
    if action == "status":
        out = status()
    elif action == "find-cameras":
        out = find_cameras()
    elif action == "update":
        out = update(str(req.get("commit") or ""), bool(state.get("allow_restart")), now)
    else:
        out = "ปฏิเสธ: ไม่รู้จักคำขอนี้"
    say(out + "\n=== จบ %s" % rid)
    return True


# ---------------------------------------------------------------- ติดตั้ง / ทำงาน

def yes(q: str) -> bool:
    return input(q + " (y/n): ").strip().lower() in ("y", "yes")


def remove() -> None:
    UNIT.unlink(missing_ok=True)
    sh(["systemctl", "--user", "daemon-reload"])
    say("ถอนตัวช่วยแล้ว")
    sh(["systemctl", "--user", "stop", "yamratri-helper"])


def install() -> int:
    print("ตัวช่วยนี้ให้ Claude ในแชทขอได้ 3 อย่าง: ดูสถานะ หากล้องใหม่ และอัปเดตจาก GitHub ของโปรเจกต์นี้\n"
          "สั่งอย่างอื่นไม่ได้ ไม่อ่านรหัสใน .env และหมดอายุเองใน %d วัน\n" % DAYS)
    if not yes("ติดตั้งไหม"):
        print("ไม่ได้ติดตั้ง")
        return 1
    allow = yes("อนุญาตให้อัปเดตและ restart เองตอนคุณไม่อยู่ไหม\n"
                "เฉพาะ 07:00–19:00 · แต่ละครั้งระบบหยุดเฝ้าราว 1 นาที เจ้าหน้าที่ต้องดูแลตามปกติ")
    REQUEST.parent.mkdir(parents=True, exist_ok=True)
    store({"allow_restart": allow, "expires": time.time() + DAYS * 86400})
    UNIT.parent.mkdir(parents=True, exist_ok=True)
    UNIT.write_text("[Unit]\nDescription=YamRatri - remote helper (expires)\n\n[Service]\nWorkingDirectory=%s\n"
                    "ExecStart=%s tools/remote_helper.py run\nRestart=on-failure\nRestartSec=30\n\n"
                    "[Install]\nWantedBy=default.target\n" % (ROOT, PY), encoding="utf-8")
    if yes("\nตอนนี้มีเจ้าหน้าที่ดูเตียงแทนไหม ถ้ามีจะ restart เพื่อใช้ตัวแก้แจ้งล้มผิดเลย"):
        print("กำลัง restart รอสักครู่")
        ok, detail = restart_ok(expected_cameras())
        say("restart ตอนติดตั้ง: %s · %s" % ("ปกติ" if ok else "!! ไม่ปกติ", detail))
    say(status())
    for c in (["daemon-reload"], ["enable", "yamratri-helper"], ["restart", "yamratri-helper"]):
        code, out = sh(["systemctl", "--user"] + c)
        if code != 0:
            print("ติดตั้งไม่สำเร็จ: " + out)
            return 1
    print("\nกำลังหากล้องใหม่ ไม่เกิน 2-3 นาที (ปิดหน้าต่างนี้ได้หลังขึ้นว่าเสร็จ)")
    say(find_cameras())
    print("\nเสร็จแล้ว ไปได้เลย · ถอนออก: .venv/bin/python tools/remote_helper.py remove")
    return 0


def run() -> int:
    say("ตัวช่วยเริ่มทำงาน")
    while True:
        state = load()
        if time.time() > float(state.get("expires") or 0):
            say("ตัวช่วยหมดอายุ")
            sh(["systemctl", "--user", "disable", "yamratri-helper"])
            remove()
            return 0
        try:
            if REQUEST.is_file() and REQUEST.stat().st_size < 4096:
                handle(REQUEST.read_text(encoding="utf-8"), state, datetime.now())
        except Exception as ex:  # noqa: BLE001
            say("ผิดพลาด: %s" % type(ex).__name__)
        time.sleep(15)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) == 2 else ""
    if cmd == "install":
        sys.exit(install())
    if cmd == "remove":
        sh(["systemctl", "--user", "disable", "yamratri-helper"])
        remove()
        sys.exit(0)
    if cmd == "run":
        sys.exit(run())
    print(__doc__)
    sys.exit(2)
