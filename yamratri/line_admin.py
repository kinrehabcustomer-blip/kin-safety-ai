"""ตั้งค่า LINE จากหน้าเว็บ (/line) — อ่าน/เขียน .env และคุย LINE Messaging API.

- token ไม่ถูกส่งกลับไปที่หน้าเว็บ ไม่ลง log ไม่ใส่ในข้อความ error
- แก้เฉพาะคีย์ที่ระบุ บรรทัดอื่นคงเดิม · สำรองไฟล์เดิม (สิทธิ์ 600) เก็บ 3 ชุดล่าสุด
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import requests

API = "https://api.line.me/v2/bot"
ID_RE = re.compile(r"^[UC][0-9a-f]{32}$")
TOKEN_RE = re.compile(r"^[A-Za-z0-9+/=_\-.]{40,600}$")
TEST_TEXT = "[ทดสอบ] ระบบเฝ้าระวังเชื่อมกับ LINE แล้ว\nข้อความนี้ไม่ใช่เหตุจริง ไม่ต้องไปดูผู้ป่วย"
KEEP_BACKUPS = 3


class LineError(Exception):
    """ข้อความภาษาไทยที่แสดงให้ผู้ใช้ได้ (ไม่มี token)."""


def clean_token(raw: str) -> str:
    return "".join((raw or "").split())


def recipient_kind(to: str) -> str:
    return "group" if to.startswith("C") else "user" if to.startswith("U") else ""


def read_env_file(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        key = key[7:].strip() if key.startswith("export ") else key
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        out[key] = value
    return out


def _write_private(path: Path, text: str) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(str(path), 0o600)


def update_env_file(path: Path, values: Dict[str, str]) -> None:
    """แก้เฉพาะคีย์ใน values · คีย์ใหม่ต่อท้ายไฟล์ · สำรองไฟล์เดิมไว้ก่อน."""
    for k, v in values.items():
        if "\n" in v or "\r" in v or "=" in k or not k:
            raise LineError("ค่าที่ใส่มีอักขระที่ไม่อนุญาต")
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if old:
        _write_private(path.with_name(".env.bak-" + time.strftime("%Y%m%d-%H%M%S")), old)
        for stale in sorted(path.parent.glob(".env.bak-*"))[:-KEEP_BACKUPS]:
            try:
                stale.unlink()
            except OSError:
                pass
    left, out = dict(values), []
    for line in old.splitlines():
        key = line.split("=", 1)[0].strip()
        key = key[7:].strip() if key.startswith("export ") else key
        if "=" in line and not line.lstrip().startswith("#") and key in values:
            if key in left:
                out.append("%s=%s" % (key, left.pop(key)))
            continue
        out.append(line)
    out += ["%s=%s" % kv for kv in left.items()]
    tmp = path.with_name(".env.tmp")
    _write_private(tmp, "\n".join(out) + "\n")
    os.replace(str(tmp), str(path))


class LineApi:
    """ตัวเรียก LINE (แยกเป็นคลาสเพื่อให้เทสต์แทนที่ได้)."""

    def __init__(self, token: str, session: Optional[Any] = None, timeout: float = 10.0) -> None:
        self._token = token
        self._s = session or requests.Session()
        self._timeout = timeout

    def call(self, method: str, path: str, body: Optional[dict] = None) -> Tuple[int, Dict[str, Any]]:
        try:
            r = self._s.request(method, API + path, json=body, timeout=self._timeout,
                                headers={"Authorization": "Bearer " + self._token})
        except requests.RequestException as ex:
            raise LineError("ติดต่อ LINE ไม่ได้ (%s) ตรวจอินเทอร์เน็ตของเครื่อง" % type(ex).__name__)
        try:
            data = r.json()
        except ValueError:
            data = {}
        return r.status_code, data if isinstance(data, dict) else {}

    def info(self) -> Dict[str, Any]:
        code, data = self.call("GET", "/info")
        if code == 401:
            raise LineError("token ไม่ถูกต้องหรือหมดอายุ ให้ออก Channel access token (long-lived) ใหม่")
        if code != 200:
            raise LineError("LINE ตอบกลับผิดปกติ (HTTP %s)" % code)
        return data

    def quota(self) -> str:
        try:
            _, q = self.call("GET", "/message/quota")
            _, used = self.call("GET", "/message/quota/consumption")
        except LineError:
            return ""
        total = used.get("totalUsage", "?")
        if q.get("type") == "limited":
            return "ใช้ไป %s จาก %s ข้อความในเดือนนี้" % (total, q.get("value", "?"))
        return "ใช้ไป %s ข้อความในเดือนนี้" % total

    def push_test(self, to: str) -> None:
        code, err = self.call("POST", "/message/push", {"to": to, "messages": [{"type": "text", "text": TEST_TEXT}]})
        if code == 200:
            return
        hint = ""
        if to.startswith("U"):
            hint = " · ตรวจว่าเพิ่ม LINE OA นี้เป็นเพื่อนแล้ว และไม่ได้บล็อก"
        elif to.startswith("C"):
            hint = " · ตรวจว่า LINE OA นี้ยังอยู่ในกลุ่ม"
        raise LineError("ส่งข้อความทดสอบไม่สำเร็จ (HTTP %s %s)%s" % (code, err.get("message", ""), hint))


def mask(secret: str) -> str:
    return ("…" + secret[-4:]) if len(secret) >= 8 else ("ตั้งแล้ว" if secret else "")
