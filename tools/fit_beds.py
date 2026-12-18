"""เสนอกรอบเตียงจาก "ที่ที่คนนอนอยู่จริง" ในไฟล์ poses (ไม่ใช้ภาพจริงเลย)

    python tools/fit_beds.py [--min-frac 0.12] [--grow 1.25]
อ่าน data/dataset/*/poses_<cam>.jsonl → เก็บจุดข้อต่อของคนที่นอนราบ (ลำตัวแนวนอน) → รวมเป็นกลุ่มด้วย density map
→ convex hull ขยายออกเล็กน้อย → data/zones_proposed/<cam>_fit.json + fit_compare.jpg (วาดบนพื้นดำ)
เตียงที่ไม่เคยมีคนนอนในข้อมูลจะไม่ถูกเสนอ (คงกรอบเดิม)
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from yamratri.config import DATA_DIR, load_zones  # noqa: E402

W, H = 160, 120
ASPECT = 704 / 576.0


def lying_points(path: str):
    pts = []
    for line in open(path, encoding="utf-8"):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        for t in rec.get("tracks", []):
            if t.get("role") == "caregiver" or "CAREGIVER" in t.get("flags", ""):
                continue
            kp = t["kp"]
            sh = [kp[i] for i in (5, 6) if kp[i][2] >= 0.5 and kp[i][0] > 0 and kp[i][1] > 0]
            hp = [kp[i] for i in (11, 12) if kp[i][2] >= 0.5 and kp[i][0] > 0 and kp[i][1] > 0]
            if not sh or not hp:
                continue
            sx, sy = np.mean([p[0] for p in sh]), np.mean([p[1] for p in sh])
            hx, hy = np.mean([p[0] for p in hp]), np.mean([p[1] for p in hp])
            if abs(hx - sx) * ASPECT < abs(hy - sy) * 1.2:      # ลำตัวยังตั้ง → ไม่นับ
                continue
            for x, y, c in kp:
                if c >= 0.4 and x > 0.005 and y > 0.005:
                    pts.append((x, y))
    return np.array(pts, np.float32).reshape(-1, 2)


def fit(pts: np.ndarray, min_frac: float, grow: float):
    if len(pts) < 300:
        return [], None
    dens = np.zeros((H, W), np.float32)
    ix = np.clip((pts[:, 0] * W).astype(int), 0, W - 1)
    iy = np.clip((pts[:, 1] * H).astype(int), 0, H - 1)
    np.add.at(dens, (iy, ix), 1.0)
    dens = cv2.GaussianBlur(dens, (0, 0), 2.0)
    mask = (dens >= dens.max() * min_frac).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    polys = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 25:
            continue
        cnt = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)
        hull = cv2.convexHull(cnt).reshape(-1, 2)
        c = hull.mean(axis=0)
        hull = (hull - c) * grow + c
        hull = hull / np.array([W, H], np.float32)
        hull = np.clip(hull, 0.0, 1.0)
        polys.append([[round(float(x), 4), round(float(y), 4)] for x, y in hull])
    return polys, dens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-frac", type=float, default=0.12)
    ap.add_argument("--grow", type=float, default=1.25)
    a = ap.parse_args()
    out = DATA_DIR / "zones_proposed"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for n in range(1, 10):
        cid = "cam%02d" % n
        pts = np.vstack([lying_points(f) for f in sorted(glob.glob(str(DATA_DIR / "dataset" / "*" / ("poses_%s.jsonl" % cid))))] or [np.zeros((0, 2), np.float32)])
        polys, dens = fit(pts, a.min_frac, a.grow)
        (out / ("%s_fit.json" % cid)).write_text(json.dumps(polys))
        print(cid, "lying pts:", len(pts), "→ proposed beds:", len(polys))
        cv = np.zeros((432, 528, 3), np.uint8)
        if dens is not None:
            d = cv2.resize((dens / dens.max() * 120).astype(np.uint8), (528, 432))
            cv[..., 0] = cv[..., 1] = cv[..., 2] = d // 2
        for bd in load_zones(cid).beds:
            cv2.polylines(cv, [np.array([[int(x * 528), int(y * 432)] for x, y in bd.polygon], np.int32)], True, (0, 190, 255), 2)
        for p in polys:
            cv2.polylines(cv, [np.array([[int(x * 528), int(y * 432)] for x, y in p], np.int32)], True, (255, 220, 0), 2)
        cv2.putText(cv, cid, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(cv)
    cv2.imwrite(str(out / "fit_compare.jpg"), np.vstack([np.hstack(tiles[r * 3:r * 3 + 3]) for r in range(3)]))


if __name__ == "__main__":
    main()
