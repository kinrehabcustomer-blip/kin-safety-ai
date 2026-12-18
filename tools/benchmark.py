"""ประมาณจำนวนกล้องต่อเครื่อง: รัน N instance (จำลอง N กล้อง) วนรอบเดียวเหมือน main loop แล้ววัด fps ต่อกล้อง.

    python tools/benchmark.py --max-cams 8 --seconds 20 [--source video.mp4]

ไม่ใส่ --source = ใช้ภาพ bus.jpg ของ Ultralytics (มีคน) · ตัวเลขนี้เป็นเพดาน inference ไม่รวม decode RTSP
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from yamratri.config import load_rules  # noqa: E402
from yamratri.inference import PoseEstimator  # noqa: E402


def _frames(source):
    if source:
        cap = cv2.VideoCapture(source)
        frames = []
        while len(frames) < 200:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        return frames
    from ultralytics.utils import ASSETS

    img = cv2.imread(str(ASSETS / "bus.jpg"))
    img = cv2.resize(img, (640, 480))
    return [img]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cams", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--source", default=None)
    ap.add_argument("--target-fps", type=float, default=5.0)
    args = ap.parse_args()
    rules = load_rules()
    frames = _frames(args.source)
    ests = []
    best = 0
    print("cams | fps/cam | ms/frame | backend")
    for n in range(1, args.max_cams + 1):
        ests.append(PoseEstimator(rules.inference, "bench%d" % n))
        for e in ests:  # warmup
            e.infer(frames[0])
        t0 = time.time()
        count = 0
        i = 0
        while time.time() - t0 < args.seconds:
            f = frames[i % len(frames)]
            for e in ests:
                e.infer(f)
                count += 1
            i += 1
        wall = time.time() - t0
        fps_cam = count / wall / n
        print("%4d | %7.1f | %8.1f | %s" % (n, fps_cam, 1000 * wall / count, ests[0].backend))
        if fps_cam >= args.target_fps:
            best = n
        else:
            break
    print("กล้องสูงสุดที่ยังได้ ≥ %.0f fps/กล้อง (วัดจริง inference-only): %d" % (args.target_fps, best))
    return 0


if __name__ == "__main__":
    sys.exit(main())
