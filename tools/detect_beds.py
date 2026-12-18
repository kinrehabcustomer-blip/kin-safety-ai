"""หาตำแหน่งเตียงอัตโนมัติ (COCO 'bed') บน Jetson — ไม่บันทึก/ส่งภาพจริงออกไปไหน

    python tools/detect_beds.py                # ทุกกล้อง → data/zones_proposed/<cam>.json + data/zones_proposed/compare.jpg
เอาภาพเฟรมมาตรวจในหน่วยความจำเท่านั้น; ภาพเปรียบเทียบวาดบนพื้นดำ (ไม่มีภาพจริง)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from yamratri.capture import grab_single_frame  # noqa: E402
from yamratri.config import DATA_DIR, load_cameras, load_env, load_zones  # noqa: E402

BED = 59


def main() -> None:
    load_env()
    model = YOLO(str(Path(__file__).resolve().parent.parent / "models" / "yolo11n-coco.pt"))
    out = DATA_DIR / "zones_proposed"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for cam in load_cameras():
        cid = cam.id
        try:
            url = cam.rtsp_url()
            frame = grab_single_frame(url) if url else None
            if frame is None:
                raise RuntimeError("no stream")
        except Exception as e:  # noqa: BLE001
            print(cid, "no frame:", type(e).__name__)
            tiles.append(np.zeros((432, 528, 3), np.uint8))
            continue
        h, w = frame.shape[:2]
        res = model.predict(frame, imgsz=960, conf=0.15, classes=[BED], device="cpu", verbose=False)[0]
        del frame
        boxes = [[float(v) for v in b.xyxyn[0]] + [float(b.conf[0])] for b in res.boxes]
        (out / f"{cid}.json").write_text(json.dumps(boxes))
        print(cid, "beds found:", len(boxes), [round(b[4], 2) for b in boxes])
        canvas = np.zeros((432, 528, 3), np.uint8)
        try:
            z = load_zones(cid)
            for bd in z.beds:
                pts = np.array([[int(x * 528), int(y * 432)] for x, y in bd.polygon], np.int32)
                cv2.polylines(canvas, [pts], True, (0, 190, 255), 2)
        except Exception:  # noqa: BLE001
            pass
        for x1, y1, x2, y2, c in boxes:
            cv2.rectangle(canvas, (int(x1 * 528), int(y1 * 432)), (int(x2 * 528), int(y2 * 432)), (255, 200, 0), 2)
            cv2.putText(canvas, "%.2f" % c, (int(x1 * 528) + 3, int(y1 * 432) + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        cv2.putText(canvas, cid, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(canvas)
    while len(tiles) % 3:
        tiles.append(np.zeros((432, 528, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[r * 3:r * 3 + 3]) for r in range(len(tiles) // 3)])
    cv2.imwrite(str(out / "compare.jpg"), grid)
    print("saved", out / "compare.jpg")


if __name__ == "__main__":
    main()
