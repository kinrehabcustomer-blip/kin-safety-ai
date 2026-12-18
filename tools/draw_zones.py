"""วาด zone (bed / floor / door) บนภาพจากกล้อง → config/zones/<camera_id>.yaml

    python tools/draw_zones.py --camera cam01                 # ดึง 1 เฟรมจาก RTSP แล้ววาด (ต้องมีจอ)
    python tools/draw_zones.py --camera cam01 --save-frame    # Jetson ไม่มีจอ: บันทึกภาพไว้ data/zones/cam01.jpg
    python tools/draw_zones.py --camera cam01 --image cam01.jpg   # วาดบนโน้ตบุ๊ก แล้ว copy yaml กลับไป Jetson

ปุ่ม:
    b = โหมดเตียง (bed)   f = โหมดพื้น (floor)   d = โหมดประตู (door)
    คลิกซ้าย = เพิ่มจุด   คลิกขวา / Enter = ปิด polygon   z = ลบจุดล่าสุด   x = ลบ polygon ล่าสุดของโหมดนี้
    s = บันทึก   q / Esc = ออก
ภาพกลางคืน (IR) ไม่ชัด → แนะนำให้ดึงภาพตอนเปิดไฟ
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from yamratri.capture import grab_single_frame  # noqa: E402
from yamratri.config import (CONFIG_DIR, DATA_DIR, Bed, Zones, load_cameras, load_env, load_zones,  # noqa: E402
                             save_zones)

COLORS = {"bed": (255, 160, 0), "floor": (0, 180, 0), "door": (0, 200, 255)}


class ZoneEditor:
    def __init__(self, img: np.ndarray, zones: Zones) -> None:
        self.img = img
        self.h, self.w = img.shape[:2]
        self.zones = zones
        self.mode = "bed"
        self.current: list = []
        self.dirty = False

    def on_mouse(self, event, x, y, flags, param):  # noqa: ANN001
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current.append((x / self.w, y / self.h))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.close_polygon()

    def close_polygon(self) -> None:
        if len(self.current) < 3:
            print("polygon ต้องมีอย่างน้อย 3 จุด")
            return
        poly = list(self.current)
        if self.mode == "bed":
            existing = {b.bed_id for b in self.zones.beds}
            n = 1
            while str(n) in existing:
                n += 1
            self.zones.beds.append(Bed(bed_id=str(n), polygon=poly))
            print("เพิ่มเตียง bed_id=%s (แก้ชื่อเตียงได้ในไฟล์ yaml)" % n)
        elif self.mode == "floor":
            self.zones.floor.append(poly)
        else:
            self.zones.door.append(poly)
        self.current = []
        self.dirty = True

    def undo_polygon(self) -> None:
        lst = {"bed": self.zones.beds, "floor": self.zones.floor, "door": self.zones.door}[self.mode]
        if lst:
            lst.pop()
            self.dirty = True

    def render(self) -> np.ndarray:
        img = self.img.copy()
        overlay = img.copy()

        def px(poly):
            return np.array([[int(x * self.w), int(y * self.h)] for x, y in poly], np.int32)

        for p in self.zones.floor:
            cv2.fillPoly(overlay, [px(p)], COLORS["floor"])
        for p in self.zones.door:
            cv2.fillPoly(overlay, [px(p)], COLORS["door"])
        for b in self.zones.beds:
            cv2.fillPoly(overlay, [px(b.polygon)], COLORS["bed"])
        img = cv2.addWeighted(overlay, 0.3, img, 0.7, 0)
        for b in self.zones.beds:
            pts = px(b.polygon)
            cv2.polylines(img, [pts], True, COLORS["bed"], 2)
            cv2.putText(img, "bed %s" % b.bed_id, tuple(pts[0] + [5, 20]), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        COLORS["bed"], 2)
        if self.current:
            pts = px(self.current)
            cv2.polylines(img, [pts], False, COLORS[self.mode], 2)
            for p in pts:
                cv2.circle(img, tuple(int(v) for v in p), 4, COLORS[self.mode], -1)
        help_text = "mode=%s | b bed  f floor  d door | L-click add  R-click/Enter close | z undo x del s save q quit" \
            % self.mode.upper()
        cv2.rectangle(img, (0, 0), (self.w, 24), (0, 0, 0), -1)
        cv2.putText(img, help_text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--image", help="ใช้ไฟล์ภาพ/วิดีโอแทนการดึงจากกล้อง")
    ap.add_argument("--save-frame", action="store_true", help="ดึงภาพจากกล้องเก็บเป็นไฟล์อย่างเดียว (ไม่เปิดหน้าต่าง)")
    ap.add_argument("--zones-dir", default=str(CONFIG_DIR / "zones"))
    args = ap.parse_args()
    load_env()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            img = grab_single_frame(args.image)
    else:
        cams = {c.id: c for c in load_cameras()}
        cam = cams.get(args.camera)
        if cam is None:
            print("ไม่พบกล้อง %s ใน config/cameras.yaml" % args.camera)
            return 1
        url = cam.rtsp_url()
        if not url:
            print("ยังไม่ได้ใส่ %s ใน .env" % cam.rtsp_url_env)
            return 1
        print("กำลังดึงภาพจากกล้อง %s ..." % args.camera)
        img = grab_single_frame(url)
    if img is None:
        print("ดึงภาพไม่สำเร็จ")
        return 1

    if args.save_frame:
        out = DATA_DIR / "zones" / ("%s.jpg" % args.camera)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        print("บันทึกภาพ:", out)
        print("นำไฟล์ไปวาดบนเครื่องที่มีจอ: python tools/draw_zones.py --camera %s --image %s.jpg" % (args.camera, args.camera))
        return 0

    zones_dir = Path(args.zones_dir)
    zones = load_zones(args.camera, zones_dir)
    zones.camera_id = args.camera
    ed = ZoneEditor(img, zones)
    win = "draw zones - %s" % args.camera
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, ed.on_mouse)
    while True:
        cv2.imshow(win, ed.render())
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("b"), ord("f"), ord("d")):
            ed.mode = {ord("b"): "bed", ord("f"): "floor", ord("d"): "door"}[k]
            ed.current = []
        elif k in (13, 10):
            ed.close_polygon()
        elif k == ord("z") and ed.current:
            ed.current.pop()
        elif k == ord("x"):
            ed.undo_polygon()
        elif k == ord("s"):
            path = save_zones(ed.zones, zones_dir)
            ed.dirty = False
            print("บันทึก:", path)
        elif k in (ord("q"), 27):
            if ed.dirty:
                print("ยังไม่ได้บันทึก — กด s เพื่อบันทึก หรือ q อีกครั้งเพื่อออกโดยไม่บันทึก")
                ed.dirty = False
                continue
            break
    cv2.destroyAllWindows()
    if not ed.zones.beds:
        print("คำเตือน: ยังไม่มีเตียง — การตรวจลุกจากเตียงจะไม่ทำงานในกล้องนี้")
    return 0


if __name__ == "__main__":
    sys.exit(main())
