"""ตรวจรับ Milestone 1: capture + inference กล้อง 1 ตัว → overlay keypoints + fps จริง.

    python tools/m1_check.py --camera cam01 --seconds 30
    python tools/m1_check.py --source some_video.mp4 --seconds 30

ผลลัพธ์: data/m1/<camera>.mp4 (วิดีโอมี skeleton) + data/m1/<camera>.jpg + สรุป fps
(ผ่าน Remote-SSH ไม่มีจอ — เปิดไฟล์ดูใน VS Code หรือ scp มาดู)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from yamratri.capture import CameraCapture, FileSource  # noqa: E402
from yamratri.config import DATA_DIR, load_cameras, load_env, load_rules, load_zones, mask_url  # noqa: E402
from yamratri.inference import PoseEstimator  # noqa: E402
from yamratri.overlay import annotate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=None)
    ap.add_argument("--source", default=None, help="ไฟล์วิดีโอแทน RTSP")
    ap.add_argument("--seconds", type=float, default=30)
    args = ap.parse_args()
    load_env()
    rules = load_rules()
    cams = {c.id: c for c in load_cameras()}
    cam_id = args.camera or (next(iter(cams)) if cams else "cam01")
    out_dir = DATA_DIR / "m1"
    out_dir.mkdir(parents=True, exist_ok=True)

    est = PoseEstimator(rules.inference, cam_id)
    zones = load_zones(cam_id)
    kconf = float(rules.tracking.keypoint_conf)
    print("model backend:", est.backend)

    if args.source:
        frames = iter(FileSource(args.source, 30.0))
        cap = None
    else:
        cam = cams.get(cam_id)
        if cam is None or not cam.rtsp_url():
            print("ERROR: ไม่พบกล้อง %s หรือยังไม่ได้ใส่ RTSP URL ใน .env" % cam_id)
            return 1
        print("stream:", mask_url(cam.rtsp_url() or ""))
        cap = CameraCapture(cam_id, cam.rtsp_url(), fps_target=30.0)  # ไม่จำกัด เพื่อวัดเพดาน
        cap.start()
        frames = None

    writer = None
    n, people, infer_total = 0, 0, 0.0
    t_start = time.time()
    last_seq = -1
    while time.time() - t_start < args.seconds:
        if cap is not None:
            pkt = cap.latest(last_seq)
            if pkt is None:
                if not cap.online and time.time() - t_start > 20 and n == 0:
                    print("ERROR: ไม่ได้รับเฟรมจากกล้อง (ดู logs)")
                    return 1
                time.sleep(0.005)
                continue
            last_seq = pkt.seq
        else:
            pkt = next(frames, None)  # type: ignore[arg-type]
            if pkt is None:
                break
        t0 = time.perf_counter()
        dets = est.infer(pkt.frame)
        infer_total += time.perf_counter() - t0
        n += 1
        people += len(dets)
        img = annotate(pkt.frame, dets, zones, header="M1 %s %s" % (cam_id, est.backend), ts=pkt.ts, kp_conf=kconf)
        if writer is None:
            h, w = img.shape[:2]
            writer = cv2.VideoWriter(str(out_dir / ("%s.mp4" % cam_id)), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (w, h))
            print("frame size: %dx%d" % (w, h))
        writer.write(img)
        if dets:
            cv2.imwrite(str(out_dir / ("%s.jpg" % cam_id)), img)
    wall = time.time() - t_start
    if cap is not None:
        cap.stop()
        print("decode backend:", cap.backend)
    if writer is not None:
        writer.release()
    if n == 0:
        print("ERROR: ไม่มีเฟรม")
        return 1
    fps_pipeline = n / wall
    fps_infer = n / infer_total if infer_total else 0
    print("frames=%d wall=%.1fs  pipeline fps=%.1f  inference-only fps=%.1f (%.1f ms/frame)  avg people/frame=%.2f"
          % (n, wall, fps_pipeline, fps_infer, 1000 * infer_total / n, people / n))
    print("ผ่านเกณฑ์ M1 (fps ≥ 5):", "YES" if fps_pipeline >= 5 else "NO")
    print("ไฟล์:", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
