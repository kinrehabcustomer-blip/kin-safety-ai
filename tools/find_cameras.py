#!/usr/bin/env python3
"""หากล้องที่ยังไม่อยู่ในระบบ: ลองทุกช่องของเครื่องบันทึก (NVR) ด้วยรหัสที่มีอยู่แล้วใน .env

    .venv/bin/python tools/find_cameras.py            # ช่อง 1-16
    .venv/bin/python tools/find_cameras.py --max 32

อ่านอย่างเดียว: ไม่แก้การตั้งค่า ไม่บันทึกภาพ ไม่แสดงรหัสผ่าน · ระบบหลักทำงานต่อได้ตามปกติ
"""
from __future__ import annotations

import argparse
import contextlib
import ipaddress
import os
import re
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

from yamratri.config import load_cameras, load_env  # noqa: E402

CH_RE = re.compile(r"([?&]channel=)(\d+)")


def used_channels() -> Tuple[Dict[int, str], Optional[str]]:
    """ช่องที่ระบบใช้อยู่ → ชื่อกล้อง และ URL ต้นแบบ (มีรหัสผ่าน ห้ามพิมพ์ออกจอ)."""
    used, sample = {}, None
    for c in load_cameras():
        url = c.rtsp_url()
        m = CH_RE.search(url or "")
        if m:
            used[int(m.group(2))] = c.id + ("" if c.enabled else " (ปิดอยู่)")
            sample = sample or url
    return used, sample


@contextlib.contextmanager
def quiet_stderr() -> Iterator[None]:
    """ข้อความ error ของ FFmpeg อาจมี URL พร้อมรหัสผ่าน → ไม่ให้ขึ้นจอ."""
    sys.stderr.flush()
    keep, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(keep, 2)
        os.close(keep)
        os.close(null)


def probe(url: str, timeout_ms: int = 6000) -> Optional[Tuple[int, int]]:
    """ได้ภาพ 1 เฟรม → (กว้าง, สูง) · ไม่ได้ → None."""
    import cv2

    with quiet_stderr():
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
                                                         cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms])
        except (TypeError, AttributeError):
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            return (frame.shape[1], frame.shape[0]) if ok and frame is not None else None
        finally:
            cap.release()


def titles(sample: str) -> Dict[int, str]:
    """ชื่อช่องที่ตั้งไว้ใน NVR (Dahua) · อ่านไม่ได้ก็ข้าม."""
    import requests
    from requests.auth import HTTPDigestAuth

    u = urlsplit(sample)
    try:
        r = requests.get("http://%s/cgi-bin/configManager.cgi?action=getConfig&name=ChannelTitle" % u.hostname,
                         auth=HTTPDigestAuth(unquote(u.username or ""), unquote(u.password or "")), timeout=6)
        r.encoding = "utf-8"
        found = re.findall(r"ChannelTitle\[(\d+)\]\.Name=(.*)", r.text) if r.status_code == 200 else []
    except requests.RequestException:
        return {}
    return {int(i) + 1: name.strip() for i, name in found}


def rtsp_hosts(nvr: str) -> List[str]:
    """เครื่องอื่นในวงเดียวกับ NVR ที่เปิดพอร์ตกล้อง (554)."""
    try:
        net = ipaddress.ip_network(nvr + "/24", strict=False)
    except ValueError:
        return []

    def alive(ip: str) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.7)
            return s.connect_ex((ip, 554)) == 0

    ips = [str(i) for i in net.hosts() if str(i) != nvr]
    with ThreadPoolExecutor(48) as pool:
        return [ip for ip, ok in zip(ips, pool.map(alive, ips)) if ok]


def main() -> int:
    ap = argparse.ArgumentParser(description="หากล้องที่ยังไม่อยู่ในระบบ")
    ap.add_argument("--max", type=int, default=16, help="ลองถึงช่องที่เท่าไร")
    a = ap.parse_args()
    load_env()
    used, sample = used_channels()
    if not sample:
        print("ไม่พบ URL กล้องแบบ channel=N ใน .env")
        return 1
    names = titles(sample)
    print("ช่องที่ระบบใช้อยู่: %s\nกำลังลองช่องที่เหลือ ใช้เวลาไม่เกิน 2-3 นาที\n" % ", ".join(
        "%d=%s" % kv for kv in sorted(used.items())))
    new = []
    for ch in range(1, max(1, min(64, a.max)) + 1):
        title = " · ชื่อใน NVR: %s" % names[ch] if names.get(ch) else ""
        if ch in used:
            print("  ช่อง %2d  ใช้อยู่แล้ว (%s)%s" % (ch, used[ch], title), flush=True)
            continue
        size = probe(CH_RE.sub(lambda m: m.group(1) + str(ch), sample, count=1))
        if size:
            new.append(ch)
        print("  ช่อง %2d  %s%s" % (ch, "** มีภาพ ยังไม่อยู่ในระบบ ** %dx%d" % size if size else "ไม่มีภาพ", title), flush=True)

    print("\nสรุป: พบกล้องที่ยังไม่อยู่ในระบบ %d ตัว%s" % (
        len(new), " ที่ช่อง " + ", ".join(map(str, new)) if new else ""))
    if not new:
        print("ถ้าติดกล้องแล้วแต่ไม่เจอ ให้ดูในเครื่องบันทึกก่อนว่าเพิ่มกล้องแล้วและเห็นภาพ")
    others = rtsp_hosts(urlsplit(sample).hostname or "")
    if others:
        print("อุปกรณ์กล้องในวงเน็ตเดียวกัน (อาจเป็นกล้องเดิมที่ต่อ NVR อยู่แล้ว): %s" % ", ".join(others))
    return 0


if __name__ == "__main__":
    sys.exit(main())
