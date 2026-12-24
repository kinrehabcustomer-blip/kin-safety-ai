"""โมเดลแยก "นอน" กับ "ยืน" จากโครงกระดูก (ต้นไม้ตัดสินใจ, Python ล้วน ไม่ต้องติดตั้งอะไรเพิ่ม).

เตียงที่วางแนวตั้งในภาพ: คนที่ตกลงมานอนข้างเตียงยังเป็นแนวตั้ง กฎมุมลำตัว/กรอบกว้างจึงมองเหมือนคนยืน
ไฟล์โมเดล config/lying_model.json เรียนจากข้อมูลของศูนย์ จึงไม่อยู่ใน git · ไม่มีไฟล์ = ข้ามส่วนนี้ กฎอื่นทำงานปกติ
"""
from __future__ import annotations

import json
import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from .types import Detection

log = logging.getLogger(__name__)

NAN = float("nan")
_POINTS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
N_FEATURES = 2 * len(_POINTS) + 11


def features(det: Detection, min_conf: float = 0.3) -> Optional[List[float]]:
    """ท่าทางเทียบกับขนาดตัว (ไม่มีตำแหน่งในภาพ) · None = เห็นไหล่/สะโพก/ขาไม่พอ."""
    k = [det.kp(i, min_conf) for i in range(17)]
    sh = [k[i] for i in (5, 6) if k[i]]
    hp = [k[i] for i in (11, 12) if k[i]]
    if not sh or not hp or not any(k[13:17]):
        return None
    sx, sy = sum(p[0] for p in sh) / len(sh), sum(p[1] for p in sh) / len(sh)
    hx, hy = sum(p[0] for p in hp) / len(hp), sum(p[1] for p in hp) / len(hp)
    torso, size = math.hypot(sx - hx, sy - hy), max(det.bbox_w, det.bbox_h)
    if torso < 12 or size <= 0:
        return None

    def dist(a: int, b: int) -> float:
        return math.hypot(k[a][0] - k[b][0], k[a][1] - k[b][1]) / size if k[a] and k[b] else NAN
    f: List[float] = []
    for i in _POINTS:
        f += [(k[i][0] - hx) / size, (k[i][1] - hy) / size] if k[i] else [NAN, NAN]
    f += [torso / size, dist(5, 6), dist(11, 12), dist(13, 14), dist(15, 16), dist(5, 6) * size / torso,
          dist(11, 13), dist(13, 15), dist(12, 14), dist(14, 16), det.bbox_w / max(det.bbox_h, 1e-6)]
    return f


class LyingModel:
    """trees: ต้นละรายการ node = [feature, threshold, ไปซ้ายเมื่อไม่มีค่า, ซ้าย, ขวา] หรือ [value] ถ้าเป็นปลาย."""

    def __init__(self, data: dict) -> None:
        self.base = float(data["base"])
        self.trees = data["trees"]
        if data.get("n_features") != N_FEATURES:
            raise ValueError("lying model: feature mismatch")

    def score(self, f: List[float]) -> float:
        """0–1 · ใกล้ 1 = นอน."""
        z = self.base
        for t in self.trees:
            n = t[0]
            while len(n) > 1:
                v = f[n[0]]
                n = t[n[3] if (n[2] if v != v else v <= n[1]) else n[4]]
            z += n[0]
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))


@lru_cache(maxsize=4)
def load_model(path: str) -> Optional[LyingModel]:
    p = Path(path)
    if not p.exists():
        log.warning("ไม่มีไฟล์ %s — ข้ามการตรวจคนนอนข้างเตียงแนวตั้ง", p.name)
        return None
    try:
        m = LyingModel(json.loads(p.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError, IndexError, OSError):
        log.exception("อ่านโมเดล %s ไม่ได้ — ข้าม", p.name)
        return None
    log.info("lying model loaded: %d trees", len(m.trees))
    return m
