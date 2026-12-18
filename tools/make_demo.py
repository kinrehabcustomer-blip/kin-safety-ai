"""สร้างหน้า demo แบบ static (GitHub Pages) ด้วย "คนจำลอง" — ไม่มีข้อมูลจริงของผู้พักอาศัยเลย

    python tools/make_demo.py   → docs/index.html + docs/demo/*.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import cv2  # noqa: E402

from synth import person  # noqa: E402
from yamratri.config import parse_zones  # noqa: E402
from yamratri.skeleton_view import render_skeleton  # noqa: E402

ZONES = parse_zones({"beds": [
    {"bed_id": "1", "polygon": [[0.15, 0.35], [0.5, 0.35], [0.5, 0.8], [0.15, 0.8]]},
    {"bed_id": "2", "polygon": [[0.58, 0.35], [0.92, 0.35], [0.92, 0.8], [0.58, 0.8]]},
]}, "demo")
TS = 1_800_000_000.0   # เวลาสมมติ

SCENES = [
    ("normal", "ปกติ", "ผู้ป่วยนอนบนเตียง — สีฟ้า", [person(1, (0.32, 0.58), "lying")], {1: "normal"}),
    ("watch", "เฝ้าระวัง", "ลุกนั่งบนเตียง — สีเหลือง", [person(1, (0.32, 0.55), "sitting_bed")], {1: "watch"}),
    ("warn", "เตือน", "ขาพ้นขอบเตียง / กำลังปีนออก — สีส้ม (กล่อง \"เสี่ยงตกเตียง\")",
     [person(1, (0.32, 0.55), "legs_hanging")], {1: "warn"}),
    ("urgent", "เตือนด่วน", "นอนอยู่บนพื้น / ล้ม — สีแดง", [person(1, (0.38, 0.9), "lying")], {1: "urgent"}),
    ("assist", "ผู้ดูแลช่วยพยุง", "ผู้ดูแล (สีเทา) อยู่ใกล้ผู้ป่วย — ไม่นับเป็นการตกเตียง",
     [person(1, (0.32, 0.55), "sitting_bed"), person(2, (0.58, 0.62), "standing")], {1: "watch", 2: "outside"}),
    ("nobody", "มองไม่เห็นคน", "ไม่เจอคน — ขึ้นว่า \"มองไม่เห็นคน\" ไม่ขึ้นว่า \"ปกติ\"", [], {}),
]


def main() -> None:
    out = ROOT / "docs" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    cards = []
    for key, title, cap, dets, levels in SCENES:
        img = render_skeleton(640, 480, dets, ZONES, levels=levels, ts=TS, room="DEMO")
        cv2.imwrite(str(out / ("%s.jpg" % key)), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cards.append('<figure><img src="demo/%s.jpg" alt="%s"><figcaption><b>%s</b><br>%s</figcaption></figure>' % (key, title, title, cap))
    html = """<!doctype html><html lang="th"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ยามราตรี (YamRatri) — ตัวอย่างโหมดเส้นแกน</title>
<style>body{font-family:'Noto Sans Thai',system-ui,sans-serif;background:#0d1117;color:#e6edf3;margin:0;padding:24px;max-width:1100px;margin:auto}
h1{margin:0 0 4px}.sub{color:#9aa4af;margin-bottom:18px}.note{background:#1c2430;border-left:4px solid #ffc107;padding:10px 14px;border-radius:6px;margin:14px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}figure{margin:0;background:#000;border:1px solid #2a3340;border-radius:8px;overflow:hidden}
figure img{width:100%;display:block}figcaption{padding:8px 10px;font-size:.92em;color:#c9d1d9}</style></head><body>
<h1>🛡 ยามราตรี (YamRatri)</h1>
<div class="sub">ระบบกล้องเฝ้าระวังผู้สูงอายุกลางคืน ประมวลผลบนอุปกรณ์ในอาคาร (NVIDIA Jetson) — ตัวอย่างหน้าจอ "โหมดเส้นแกนร่างกาย"</div>
<div class="note"><b>ภาพทั้งหมดในหน้านี้เป็นคนจำลอง ไม่ใช่ข้อมูลจริง</b> · หน้าจอแจ้งเตือนไม่แสดงภาพจริง (ไม่เห็นใบหน้า ผิวหนัง เสื้อผ้า หรือห้อง) แสดงเฉพาะเส้นแกนร่างกายและกรอบเตียงบนพื้นดำ ·
กล้อง/เครื่องบันทึกยังบันทึกวิดีโอตามปกติ และการดูภาพจริงต้องใช้รหัสของผู้มีสิทธิ์ (หมดอายุใน 5 นาที)</div>
<div class="grid">@@CARDS@@</div>
<div class="note">สี: ฟ้า = ปกติ · เหลือง = เฝ้าระวัง · ส้ม = เตือน · แดง = เตือนด่วน · เทา = คนนอกเตียง (เช่น ผู้ดูแล)</div>
</body></html>""".replace("@@CARDS@@", "".join(cards))
    (ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")
    print("wrote docs/index.html +", len(SCENES), "images")


if __name__ == "__main__":
    main()
