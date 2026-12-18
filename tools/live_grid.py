"""ดูภาพสดหลายกล้องแบบ realtime บนจอ Jetson (ไม่ใช้ AI — เบา ไม่กระทบระบบที่รันอยู่)

    .venv/bin/python tools/live_grid.py                  # cam01-cam04 (2x2)
    .venv/bin/python tools/live_grid.py cam05 cam06      # เลือกกล้อง
    .venv/bin/python tools/live_grid.py --all            # ทั้ง 9 ตัว (3x3)
    .venv/bin/python tools/live_grid.py --ai --all       # แสดงโครงกระดูก/กรอบคน/สถานะจากระบบ AI (ต้องรันระบบหลักอยู่)
กด q หรือ Esc เพื่อปิด · f = เต็มจอ/ย่อ · วงกรอบน้ำเงิน = โซนเตียง
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from yamratri.config import load_cameras, load_env, load_zones  # noqa: E402

TILE = (528, 432)


class Reader(threading.Thread):
    def __init__(self, url: str) -> None:
        super().__init__(daemon=True)
        self.url, self.frame, self.stop = url, None, False

    def run(self) -> None:
        while not self.stop:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            while not self.stop and cap.isOpened():
                ok, f = cap.read()
                if not ok:
                    break
                self.frame = f
            cap.release()
            time.sleep(1)


class AiReader(threading.Thread):
    """ดึงภาพที่ระบบหลักวาดโครงกระดูกไว้แล้วจาก dashboard (/preview/<cam>.jpg) — ไม่รัน AI ซ้ำ."""

    def __init__(self, cam_id: str) -> None:
        super().__init__(daemon=True)
        self.cam_id, self.frame, self.stop = cam_id, None, False

    def run(self) -> None:
        import requests

        host = os.environ.get("DASHBOARD_HOST") or "127.0.0.1"
        url = "http://%s:%s/preview/%s.jpg" % (host, os.environ.get("DASHBOARD_PORT") or "8080", self.cam_id)
        auth = (os.environ.get("DASHBOARD_USER", ""), os.environ.get("DASHBOARD_PASSWORD", ""))
        sess = requests.Session()
        while not self.stop:
            try:
                r = sess.get(url, auth=auth, timeout=3)
                if r.status_code == 200:
                    self.frame = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            except Exception:  # noqa: BLE001
                time.sleep(1)
            time.sleep(0.25)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cams", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--ai", action="store_true", help="แสดงโครงกระดูก/กรอบคนจากระบบ AI")
    a = ap.parse_args()
    load_env()
    cams = {c.id: c for c in load_cameras() if c.rtsp_url()}
    ids = list(cams) if a.all else (a.cams or ["cam01", "cam02", "cam03", "cam04"])
    ids = [i for i in ids if i in cams]
    if not ids:
        sys.exit("ไม่พบกล้อง / ยังไม่ได้ใส่ RTSP ใน .env")
    readers = {i: (AiReader(i) if a.ai else Reader(cams[i].rtsp_url())) for i in ids}
    for r in readers.values():
        r.start()
    zones = {i: load_zones(i) for i in ids}
    cols = math.ceil(math.sqrt(len(ids)))
    rows = math.ceil(len(ids) / cols)
    win = "YamRatri LIVE%s (q = close, f = fullscreen)" % (" + AI skeleton" if a.ai else "")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(1600, TILE[0] * cols), min(900, TILE[1] * rows))
    full = False
    while True:
        tiles = []
        for i in ids:
            f = readers[i].frame
            t = np.zeros((TILE[1], TILE[0], 3), np.uint8) if f is None else cv2.resize(f, TILE)
            for b in ([] if a.ai else zones[i].beds):  # โหมด AI ภาพวาดโซนมาแล้ว
                p = np.array([[int(x * TILE[0]), int(y * TILE[1])] for x, y in b.polygon], np.int32)
                cv2.polylines(t, [p], True, (255, 160, 0), 1)
            cv2.rectangle(t, (0, TILE[1] - 26), (210, TILE[1]), (0, 0, 0), -1)
            label = "%s  %s%s" % (i, "room " + cams[i].room_name, "" if f is not None else "  (no signal)")
            cv2.putText(t, label, (6, TILE[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) < rows * cols:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imshow(win, np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)]))
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("f"):
            full = not full
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
    for r in readers.values():
        r.stop = True
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
