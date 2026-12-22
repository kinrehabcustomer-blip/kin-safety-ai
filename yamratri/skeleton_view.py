"""โหมดเส้นแกนร่างกาย — หน้าจอแจ้งเตือนที่ "ไม่แสดงภาพจริง".

หลักการ (ตามใบสั่งงาน):
- สร้างภาพพื้นดำขึ้นใหม่ แล้ววาดเฉพาะเส้นแกน + กรอบเตียง — ห้ามเบลอ/วาดทับภาพจริง (ฟังก์ชันนี้ไม่รับ frame จริงเลย)
- วาดเฉพาะลำตัว+แขนขา ไม่วาดตา จมูก หู (ใช้วงกลมแทนศีรษะ) · จุดที่ไม่มั่นใจไม่วาด
- แสดงรหัสเตียง เวลา ระดับเตือน 3 สี · ไม่มีชื่อผู้รับบริการ/ชื่อสาขา
- ไม่เห็นคน → ขึ้น "มองไม่เห็นคน" (ห้ามขึ้น "ปกติ")
- ขัดข้อง → จอดำพร้อมข้อความ (``render_message``) ห้ามสลับไปภาพจริง
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Zones
from .types import Detection

# BGR
COLORS = {
    "normal": (255, 255, 0),     # ฟ้า (cyan)   นอน: ปกติ
    "watch": (0, 220, 255),      # เหลือง       นั่งขอบเตียง: เฝ้าระวัง
    "warn": (0, 140, 255),       # ส้ม          เตือน
    "urgent": (0, 0, 255),       # แดง          ยืน/ล้ม: เตือนด่วน
    "outside": (170, 170, 170),  # เทา          คนนอกโซนเตียง (ผู้ดูแล ฯลฯ)
}
BED_COLOR = (0, 190, 240)
MOVE_COLOR = (200, 170, 90)      # ช่องที่ผ้าบนเตียงกำลังขยับ
OVER_COLOR = (0, 140, 255)       # ช่องที่มีสิ่งพ้นขอบเตียง
LEVEL_TH = {"normal": "ปกติ", "watch": "เฝ้าระวัง", "warn": "เตือน", "urgent": "เตือนด่วน", "outside": ""}
LEVEL_RANK = {"outside": 0, "normal": 1, "watch": 2, "warn": 3, "urgent": 4}

# (a, b) ลำตัว + แขนขา เท่านั้น — ไม่มี 0-4 (หน้า)
BODY_LINES = [(5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16)]
HEAD_KPS = (0, 1, 2, 3, 4)

_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/tlwg/Loma.ttf",
    "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
    "/usr/share/fonts/truetype/tlwg/Waree.ttf",
    "/usr/share/fonts/truetype/tlwg/Umpush.ttf",
    "C:/Windows/Fonts/LeelawUI.ttf",      # เครื่องพัฒนาที่เป็น Windows
    "C:/Windows/Fonts/tahoma.ttf",
]


@lru_cache(maxsize=8)
def _font(size: int):
    for p in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _poly_px(poly: Sequence[Tuple[float, float]], w: int, h: int) -> np.ndarray:
    return np.array([[int(x * w), int(y * h)] for x, y in poly], dtype=np.int32)


def _draw_texts(img: np.ndarray, items: List[Tuple[Tuple[int, int], str, int, Tuple[int, int, int]]]) -> np.ndarray:
    if not items:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for (x, y), text, size, bgr in items:
        d.text((x, y), text, font=_font(size), fill=(bgr[2], bgr[1], bgr[0]))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _ok(kps, i: int, kp_conf: float) -> bool:
    """จุดใช้ได้เมื่อ conf พอ และไม่ใช่ (0,0) — โมเดลบางครั้งคืนจุดที่หาไม่เจอเป็นมุมซ้ายบนด้วย conf ไม่ศูนย์."""
    return i < len(kps) and kps[i][2] >= kp_conf and kps[i][0] >= 1 and kps[i][1] >= 1


def _head_circle(d: Detection, kp_conf: float) -> Optional[Tuple[Tuple[int, int], int]]:
    """ตำแหน่ง/ขนาดวงกลมศีรษะ (ใช้จุดใบหน้าหาตำแหน่งเท่านั้น ไม่วาดจุดนั้น)."""
    kps = d.keypoints
    sh = [(kps[i][0], kps[i][1]) for i in (5, 6) if _ok(kps, i, kp_conf)]
    hp = [(kps[i][0], kps[i][1]) for i in (11, 12) if _ok(kps, i, kp_conf)]
    face = [(kps[i][0], kps[i][1]) for i in HEAD_KPS if _ok(kps, i, kp_conf)]
    if not sh and not face:
        return None
    if len(sh) == 2:
        sw = ((sh[0][0] - sh[1][0]) ** 2 + (sh[0][1] - sh[1][1]) ** 2) ** 0.5
    else:
        sw = 0.0
    torso = 0.0
    if sh and hp:
        smx = sum(p[0] for p in sh) / len(sh)
        smy = sum(p[1] for p in sh) / len(sh)
        hmx = sum(p[0] for p in hp) / len(hp)
        hmy = sum(p[1] for p in hp) / len(hp)
        torso = ((smx - hmx) ** 2 + (smy - hmy) ** 2) ** 0.5
    r = int(max(7, min(28, max(sw * 0.5, torso * 0.22))))
    if face:
        cx = sum(p[0] for p in face) / len(face)
        cy = sum(p[1] for p in face) / len(face)
        return (int(cx), int(cy)), r
    smx = sum(p[0] for p in sh) / len(sh)
    smy = sum(p[1] for p in sh) / len(sh)
    if hp:   # ศีรษะอยู่ฝั่งตรงข้ามสะโพก
        hmx = sum(p[0] for p in hp) / len(hp)
        hmy = sum(p[1] for p in hp) / len(hp)
        vx, vy = smx - hmx, smy - hmy
        n = max(1e-6, (vx * vx + vy * vy) ** 0.5)
        return (int(smx + vx / n * r * 1.6), int(smy + vy / n * r * 1.6)), r
    return (int(smx), int(smy - r * 1.6)), r


def _draw_cells(img: np.ndarray, cells: Sequence[Tuple[float, float, float, float, str]], w: int, h: int) -> None:
    """ช่องหยาบบอกว่าตรงไหนขยับ (มาจาก bed_motion เป็นพิกัด ไม่ใช่ภาพ)."""
    for x, y, cw, ch, kind in cells:
        color = OVER_COLOR if kind == "over" else MOVE_COLOR
        c = (int((x + cw / 2) * w), int((y + ch / 2) * h))
        cv2.circle(img, c, max(2, int(min(cw * w, ch * h) * 0.3)), color, -1, cv2.LINE_AA)


def _draw_bed_number(img: np.ndarray, pts: np.ndarray, bed_id: str) -> None:
    """เลขเตียงตัวใหญ่ที่มุมบนของกรอบ ให้อ่านออกเมื่อย่อภาพ (กรอบชิดขอบภาพ → เลื่อนเข้ามาในภาพ)."""
    text = str(bed_id)
    if not text.isascii():          # cv2 วาดตัวอักษรไทยไม่ได้
        return
    h, w = img.shape[:2]
    scale = h / 420.0
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    x, y = pts[pts[:, 1].argmin()]
    x, y = min(max(int(x) - tw // 2, 4), w - tw - 4), min(max(int(y) - 10, th + 6), h - 6)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, BED_COLOR, 3, cv2.LINE_AA)


def render_skeleton(
    w: int,
    h: int,
    dets: Sequence[Detection],
    zones: Optional[Zones] = None,
    bed_status: Optional[Dict[str, str]] = None,
    levels: Optional[Dict[int, str]] = None,
    ts: Optional[float] = None,
    room: str = "",
    kp_conf: float = 0.3,
    highlight: Optional[int] = None,
    event_label: str = "",
    bed_motion: Optional[Dict[str, Dict]] = None,
    captions: bool = True,
) -> np.ndarray:
    """ภาพพื้นดำ + กรอบเตียง + เส้นแกน. ไม่รับภาพจริงเป็น input — ภาพจริงรั่วเข้ามาไม่ได้.

    ``captions=False`` → เหลือแค่เลขเตียงตัวใหญ่ (หน้าที่ย่อภาพเล็กจนอ่านตัวหนังสือไม่ออก และแสดงสถานะข้างภาพแทน)."""
    img = np.zeros((h, w, 3), np.uint8)
    texts: List[Tuple[Tuple[int, int], str, int, Tuple[int, int, int]]] = []

    if zones is not None:
        for b in zones.beds:
            pts = _poly_px(b.polygon, w, h)
            m = (bed_motion or {}).get(b.bed_id) or {}
            _draw_cells(img, m.get("cells") or [], w, h)
            cv2.polylines(img, [pts], True, BED_COLOR, 2 if captions else 3, cv2.LINE_AA)
            if not captions:
                _draw_bed_number(img, pts, b.bed_id)
                continue
            texts.append(((int(pts[0][0]) + 5, int(pts[0][1]) + 2), "เตียง %s" % b.bed_id, 16, BED_COLOR))
            if m.get("state") in ("moving", "shift", "blocked"):
                texts.append(((int(pts[0][0]) + 5, int(pts[0][1]) + 22), m.get("label", ""), 16, MOVE_COLOR))

    top = "outside"
    n_people = 0
    for d in dets:
        lvl = (levels or {}).get(d.track_id, "outside")
        if d.track_id == highlight and LEVEL_RANK[lvl] < LEVEL_RANK["urgent"] and event_label:
            lvl = "urgent"
        color = COLORS.get(lvl, COLORS["outside"])
        kps = d.keypoints
        drawn = False
        for a, b in BODY_LINES:
            if _ok(kps, a, kp_conf) and _ok(kps, b, kp_conf):
                cv2.line(img, (int(kps[a][0]), int(kps[a][1])), (int(kps[b][0]), int(kps[b][1])), color, 3, cv2.LINE_AA)
                drawn = True
        hc = _head_circle(d, kp_conf)
        if hc is not None and drawn:
            cv2.circle(img, hc[0], hc[1], color, 2, cv2.LINE_AA)
        if drawn:
            n_people += 1
            if LEVEL_RANK[lvl] > LEVEL_RANK[top]:
                top = lvl

    if not captions:
        return img
    stamp = datetime.fromtimestamp(ts).strftime("%H:%M:%S") if ts else ""
    head = ("ห้อง %s · " % room if room else "") + stamp
    texts.append(((8, 4), head.strip(" ·"), 18, (255, 255, 255)))
    if n_people == 0:
        texts.append(((8, 28), "มองไม่เห็นคน", 22, (170, 170, 170)))      # ห้ามขึ้นว่า "ปกติ"
    elif LEVEL_TH.get(top):
        texts.append(((8, 28), LEVEL_TH[top], 22, COLORS[top]))
    if event_label:
        texts.append(((8, 56), event_label, 18, (255, 255, 255)))
    texts.append(((8, h - 24), "โหมดเส้นแกน · ไม่แสดงภาพจริง", 14, (140, 140, 140)))
    return _draw_texts(img, texts)


def render_message(w: int, h: int, text: str, ts: Optional[float] = None) -> np.ndarray:
    """จอดำพร้อมข้อความ — ใช้เมื่อโหมดเส้นแกนขัดข้อง/ไม่มีข้อมูล (ห้ามสลับไปภาพจริง)."""
    img = np.zeros((h, w, 3), np.uint8)
    items = [((12, max(8, h // 2 - 16)), text, 24, (200, 200, 200))]
    if ts:
        items.append(((12, 6), datetime.fromtimestamp(ts).strftime("%H:%M:%S"), 16, (140, 140, 140)))
    return _draw_texts(img, items)


def fit_width(img: np.ndarray, width: int) -> np.ndarray:
    """ย่อภาพตามสัดส่วนให้กว้างไม่เกิน ``width`` (0 = ขนาดเดิม · ไม่ขยายภาพ)."""
    h, w = img.shape[:2]
    if width <= 0 or w <= width:
        return img
    return cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def encode_jpeg(img: np.ndarray, quality: int = 70) -> Optional[bytes]:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None
