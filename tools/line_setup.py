#!/usr/bin/env python3
"""ตั้งค่าแจ้งเตือน LINE แบบถาม-ตอบ (รันบน Jetson เท่านั้น).

    .venv/bin/python tools/line_setup.py            # ตั้งค่า + ส่งข้อความทดสอบ
    .venv/bin/python tools/line_setup.py --check    # ดูโหมด ผู้รับ และโควตาที่เหลือ
    .venv/bin/python tools/line_setup.py --off      # หยุดส่ง LINE ทันที (กลับเป็น shadow)

- token พิมพ์ในเครื่องนี้เท่านั้น ไม่แสดงบนจอ ไม่ลง log · บันทึกลง .env (สิทธิ์ 600) หลังทดสอบส่งสำเร็จแล้ว
- หา Group ID: เปิดช่องรับ webhook ชั่วคราวผ่าน Tailscale Funnel แล้วปิดเองเมื่อเสร็จ
  ช่องนี้เห็นแค่ตัวรับเล็ก ๆ ในไฟล์นี้ ไม่ใช่ dashboard และไม่เก็บข้อความในกลุ่ม
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402

API = "https://api.line.me/v2/bot"
ENV_PATH = ROOT / ".env"
LOG_PATH = ROOT / "logs" / "yamratri.log"
HOOK_PORT = 8099
ID_RE = re.compile(r"^[UC][0-9a-f]{32}$")


class Stop(Exception):
    """หยุดพร้อมข้อความบอกผู้ใช้ (ยังไม่ได้แก้อะไร)."""


# ---------------------------------------------------------------- .env

def read_env(path: Path) -> Dict[str, str]:
    from yamratri.config import load_env

    keep = dict(os.environ)
    try:
        return load_env(path)
    finally:                                  # load_env ใส่ os.environ ให้ด้วย — ที่นี่อ่านอย่างเดียว
        os.environ.clear()
        os.environ.update(keep)


def update_env(path: Path, values: Dict[str, str]) -> Path:
    """แก้เฉพาะคีย์ที่ระบุ บรรทัดอื่นคงเดิมทุกตัวอักษร · สำรองไฟล์เดิมก่อน."""
    old = path.read_text(encoding="utf-8")
    backup = path.with_name(".env.bak-" + time.strftime("%Y%m%d-%H%M%S"))
    _write_private(backup, old)
    left, out = dict(values), []
    for line in old.splitlines():
        key = line.split("=", 1)[0].strip()
        key = key[7:].strip() if key.startswith("export ") else key
        if "=" in line and not line.lstrip().startswith("#") and key in values:
            if key in left:
                out.append("%s=%s" % (key, left.pop(key)))
            continue                          # คีย์ซ้ำ: เก็บบรรทัดเดียว
        out.append(line)
    out += ["%s=%s" % kv for kv in left.items()]
    tmp = path.with_name(".env.tmp")
    _write_private(tmp, "\n".join(out) + "\n")
    os.replace(str(tmp), str(path))
    return backup


def _write_private(path: Path, text: str) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(str(path), 0o600)


# ---------------------------------------------------------------- LINE

class Line:
    def __init__(self, token: str) -> None:
        self._s = requests.Session()
        self._s.headers["Authorization"] = "Bearer " + token

    def call(self, method: str, path: str, body: Optional[dict] = None) -> Tuple[int, Dict[str, Any]]:
        try:
            r = self._s.request(method, API + path, json=body, timeout=15)
        except requests.RequestException as ex:
            raise Stop("ติดต่อ LINE ไม่ได้ (%s) ตรวจอินเทอร์เน็ตของ Jetson" % type(ex).__name__)
        try:
            data = r.json()
        except ValueError:
            data = {}
        return r.status_code, data if isinstance(data, dict) else {}

    def quota(self) -> str:
        _, q = self.call("GET", "/message/quota")
        _, used = self.call("GET", "/message/quota/consumption")
        if q.get("type") == "limited":
            return "ใช้ไป %s จาก %s ข้อความในเดือนนี้" % (used.get("totalUsage", "?"), q.get("value", "?"))
        return "ใช้ไป %s ข้อความในเดือนนี้" % used.get("totalUsage", "?")


def yes(text: str) -> bool:
    return input(text + " (y/n): ").strip().lower() in ("y", "yes", "ใช่")


# ---------------------------------------------------------------- หา Group ID

def start_hook(path: str, found: "queue.Queue[str]") -> ThreadingHTTPServer:
    class Hook(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            size = int(self.headers.get("Content-Length") or 0)
            ok = self.path == path and 0 <= size <= 262144
            raw = self.rfile.read(size) if ok else b""
            self.send_response(200 if ok else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            try:
                events = json.loads(raw or b"{}").get("events") or []
                for e in events:
                    gid = (e.get("source") or {}).get("groupId") or ""      # เก็บเฉพาะรหัสกลุ่ม ไม่เก็บข้อความ
                    if ID_RE.match(gid):
                        found.put(gid)
            except (ValueError, AttributeError):
                pass

        def log_message(self, *_a: Any) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", HOOK_PORT), Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def tailscale_json(*args: str) -> Dict[str, Any]:
    try:
        out = subprocess.run(["tailscale", *args, "--json"], capture_output=True, text=True, timeout=20).stdout
        return json.loads(out or "{}") or {}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}


def find_group(line: Line, wait_s: float = 900.0) -> str:
    host = str((tailscale_json("status").get("Self") or {}).get("DNSName") or "").rstrip(".")
    if not host:
        raise Stop("อ่านชื่อเครื่องจาก Tailscale ไม่ได้ ตรวจว่า Tailscale เปิดอยู่และเปิด MagicDNS แล้ว")
    if "443" in (tailscale_json("serve", "status").get("TCP") or {}):
        raise Stop("พอร์ต 443 ของ Tailscale มีอย่างอื่นใช้อยู่ ไม่แตะของเดิม · ส่งผลคำสั่ง tailscale serve status มาให้ดูก่อน")
    code, cur = line.call("GET", "/channel/webhook/endpoint")
    endpoint = str(cur.get("endpoint") or "") if code == 200 else ""
    if endpoint and not endpoint.startswith("https://%s/" % host):
        raise Stop("LINE OA นี้มี webhook ใช้งานอยู่แล้ว (อาจเป็นแชทบอท) ถ้าเปลี่ยน บอทเดิมจะหยุดตอบ · ให้ใช้ LINE OA ใหม่สำหรับระบบนี้")

    path, found = "/" + secrets.token_urlsafe(24), queue.Queue()  # type: Tuple[str, queue.Queue]
    srv = start_hook(path, found)
    try:
        print("\nเปิดช่องรับชั่วคราว อาจถามรหัสผ่านของ Jetson\nถ้ามีลิงก์ของ Tailscale ขึ้นมา ให้เปิดลิงก์นั้นแล้วกดอนุญาต จากนั้นกลับมาที่หน้านี้")
        if subprocess.run(["sudo", "tailscale", "funnel", "--bg", "--https=443", str(HOOK_PORT)]).returncode != 0:
            raise Stop("เปิดช่องรับไม่สำเร็จ ส่งข้อความด้านบนมาให้ดู")
        code, err = line.call("PUT", "/channel/webhook/endpoint", {"endpoint": "https://%s%s" % (host, path)})
        if code != 200:
            raise Stop("ตั้ง webhook ไม่สำเร็จ: %s %s" % (code, err.get("message", "")))
        print("กำลังรอให้ LINE ติดต่อเครื่องนี้ได้ ครั้งแรกอาจใช้เวลาหลายนาที", end="", flush=True)
        until = time.time() + wait_s
        while True:
            code, t = line.call("POST", "/channel/webhook/test", {})       # LINE ให้เรียกได้ 60 ครั้ง/ชั่วโมง
            if t.get("success"):
                break
            if code == 429:
                raise Stop("\nทดสอบถี่เกินที่ LINE กำหนด รอ 1 ชั่วโมงแล้วรันใหม่")
            if time.time() > until:
                raise Stop("\nLINE ยังติดต่อเครื่องนี้ไม่ได้ (%s)" % (t.get("reason") or "ไม่ทราบสาเหตุ"))
            print(".", end="", flush=True)
            time.sleep(30)
        print(" พร้อมแล้ว\n\nทำตามนี้:\n"
              "  1. หน้า LINE Developers > แท็บ Messaging API: เปิด Use webhook และ Allow bot to join group chats\n"
              "  2. เชิญ LINE OA นี้เข้ากลุ่มเจ้าหน้าที่\n"
              "  3. พิมพ์ข้อความอะไรก็ได้ในกลุ่ม 1 ครั้ง\nกำลังรอ… (Ctrl+C เพื่อยกเลิก)")
        skipped = set()
        until = time.time() + wait_s
        while time.time() < until:
            try:
                gid = found.get(timeout=1)
            except queue.Empty:
                continue
            if gid in skipped:
                continue
            code, g = line.call("GET", "/group/%s/summary" % gid)      # ตอบเฉพาะกลุ่มที่ OA นี้อยู่จริง
            if code == 200 and yes("\nพบกลุ่ม “%s” ใช้กลุ่มนี้ไหม" % g.get("groupName", "?")):
                return gid
            skipped.add(gid)
        raise Stop("ไม่ได้รับข้อความจากกลุ่มในเวลาที่กำหนด ตรวจข้อ 1–3 แล้วรันใหม่")
    finally:
        print("\nปิดช่องรับชั่วคราว")
        off = subprocess.run(["sudo", "tailscale", "funnel", "--https=443", "off"], capture_output=True, text=True)
        if off.returncode != 0 and "443" in (tailscale_json("serve", "status").get("TCP") or {}):
            print("!! ปิดไม่สำเร็จ ให้รันเอง: sudo tailscale funnel --https=443 off")
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- ขั้นตอนหลัก

def restart() -> None:
    size = LOG_PATH.stat().st_size if LOG_PATH.exists() else 0
    if subprocess.run(["systemctl", "--user", "restart", "yamratri"]).returncode != 0:
        print("!! restart ไม่สำเร็จ ให้รันเอง: systemctl --user restart yamratri")
        return
    for _ in range(60):
        time.sleep(2)
        try:
            with LOG_PATH.open("rb") as f:
                f.seek(size if LOG_PATH.stat().st_size >= size else 0)
                m = re.findall(r"starting — MODE=(\w+)", f.read().decode("utf-8", "replace"))
        except OSError:
            m = []
        if m:
            print("ระบบเปิดใหม่แล้ว โหมดที่ใช้จริง: %s" % m[-1])
            return
    print("!! ยังไม่เห็นระบบเปิดใหม่ใน log ให้ตรวจ: systemctl --user status yamratri")


def setup() -> None:
    if not ENV_PATH.exists():
        raise Stop("ไม่พบ %s" % ENV_PATH)
    print("วาง Channel access token (long-lived) แล้วกด Enter · ตัวอักษรจะไม่ขึ้นบนจอ")
    token = "".join(getpass.getpass("token: ").split())
    if not token:
        raise Stop("ไม่ได้ใส่ token")
    line = Line(token)
    code, info = line.call("GET", "/info")
    if code != 200:
        raise Stop("token ใช้ไม่ได้ (HTTP %s) ให้ออก token ใหม่แล้วลองอีกครั้ง" % code)
    print("\nLINE OA: %s (%s) · %s" % (info.get("displayName"), info.get("basicId"), line.quota()))
    if not yes("ใช่ LINE OA ที่ตั้งใจใช้กับระบบนี้ไหม"):
        raise Stop("ยกเลิก")

    print("\nส่งแจ้งเตือนไปที่ไหน\n  1 = LINE ของฉันคนเดียว (ใช้ทดลองก่อน)\n  2 = กลุ่มเจ้าหน้าที่")
    pick = input("เลือก 1 หรือ 2: ").strip()
    people = 1
    if pick == "1":
        print("เพิ่ม LINE OA นี้เป็นเพื่อนก่อน แล้วคัดลอก Your user ID จาก LINE Developers > แท็บ Basic settings")
        to = input("Your user ID: ").strip()
        if not re.match(r"^U[0-9a-f]{32}$", to):
            raise Stop("รูปแบบไม่ถูก ต้องขึ้นต้นด้วย U ตามด้วยตัวอักษร 32 ตัว (ไม่ใช่ LINE ID ที่ใช้ค้นหาเพื่อน)")
    elif pick == "2":
        to = find_group(line)
        code, c = line.call("GET", "/group/%s/members/count" % to)
        people = int(c.get("count") or 0) if code == 200 else 0
        print("กลุ่มนี้มี %s คน การแจ้งเตือน 1 ครั้งจะใช้ประมาณ %s ข้อความ" % (people or "?", people or "?"))
    else:
        raise Stop("ไม่ได้เลือก 1 หรือ 2")

    if not yes("\nส่งข้อความทดสอบ 1 ครั้งเลยไหม"):
        raise Stop("ยกเลิก")
    code, err = line.call("POST", "/message/push", {"to": to, "messages": [{"type": "text", "text":
        "[ทดสอบ] ระบบเฝ้าระวังเชื่อมกับ LINE แล้ว\nข้อความนี้ไม่ใช่เหตุจริง ไม่ต้องไปดูผู้ป่วย"}]})
    if code != 200:
        raise Stop("ส่งไม่สำเร็จ (HTTP %s %s)%s" % (code, err.get("message", ""),
                   " · ตรวจว่าเพิ่ม LINE OA เป็นเพื่อนแล้ว" if pick == "1" else ""))
    if not yes("ได้รับข้อความทดสอบใน LINE ไหม"):
        raise Stop("ยังไม่บันทึก ตรวจว่าไม่ได้บล็อก LINE OA นี้ แล้วรันใหม่")

    values = {"LINE_CHANNEL_ACCESS_TOKEN": token, "LINE_GROUP_ID": to, "MODE": "shadow"}
    print("\nเปิดส่งจริงเลยไหม · ล้ม นอนอยู่บนพื้น และกล้องดับ จะส่งเข้า LINE ทันที\n"
          "LINE เป็นตัวช่วยเสริม เจ้าหน้าที่ยังต้องเฝ้าตามปกติ")
    if input("พิมพ์ live เพื่อเปิด หรือกด Enter เพื่อบันทึกค่าไว้ก่อน: ").strip().lower() == "live":
        values["MODE"] = "live"
    backup = update_env(ENV_PATH, values)
    print("บันทึกแล้ว โหมด %s (ไฟล์เดิมสำรองที่ %s)" % (values["MODE"], backup.name))
    if yes("restart ระบบตอนนี้ไหม ระหว่างนี้ให้เจ้าหน้าที่ดูเตียงแทน"):
        restart()
    else:
        print("ค่าใหม่จะใช้หลังรัน: systemctl --user restart yamratri")
    if pick == "2":
        print("เสร็จแล้ว ปิด Use webhook ใน LINE Developers ได้เลย ไม่ต้องใช้อีก")


def check() -> None:
    env = read_env(ENV_PATH)
    to = env.get("LINE_GROUP_ID", "")
    print("โหมดใน .env: %s" % (env.get("MODE") or "shadow"))
    print("ผู้รับ: %s" % ("กลุ่ม" if to.startswith("C") else "คนเดียว" if to.startswith("U") else "ยังไม่ได้ตั้ง"))
    if not env.get("LINE_CHANNEL_ACCESS_TOKEN"):
        print("token: ยังไม่ได้ใส่")
        return
    line = Line(env["LINE_CHANNEL_ACCESS_TOKEN"])
    code, info = line.call("GET", "/info")
    print("LINE OA: %s · %s" % (info.get("displayName"), line.quota()) if code == 200 else "token ใช้ไม่ได้ (HTTP %s)" % code)


def main() -> int:
    ap = argparse.ArgumentParser(description="ตั้งค่าแจ้งเตือน LINE")
    ap.add_argument("--check", action="store_true", help="ดูโหมด ผู้รับ และโควตา")
    ap.add_argument("--off", action="store_true", help="หยุดส่ง LINE (กลับเป็น shadow) แล้ว restart")
    a = ap.parse_args()
    try:
        if a.check:
            check()
        elif a.off:
            update_env(ENV_PATH, {"MODE": "shadow"})
            print("ตั้งเป็น shadow แล้ว กำลัง restart")
            restart()
        else:
            setup()
    except Stop as ex:
        print("\n%s" % ex)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nยกเลิก ไม่ได้บันทึกอะไร")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
