"""Export YOLO pose → TensorRT engine FP16 (รันบน Jetson ครั้งเดียว — main จะใช้ไฟล์ที่ cache ไว้).

    python tools/export_engine.py            # ใช้ค่าจาก config/rules.yaml (inference.*)
    python tools/export_engine.py --force    # export ใหม่ (เช่น หลังอัปเกรด JetPack/TensorRT)
    python tools/export_engine.py --model yolo11s-pose.pt
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from yamratri.config import load_rules  # noqa: E402
from yamratri.inference import cuda_available, engine_path, export_engine, tensorrt_available  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default=None, help="override inference.model")
    ap.add_argument("--imgsz", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    inf = load_rules().inference
    if args.model:
        inf["model"] = args.model
    if args.imgsz:
        inf["imgsz"] = args.imgsz
    if not cuda_available():
        print("ERROR: torch.cuda.is_available() == False — ติดตั้ง torch ของ NVIDIA สำหรับ JetPack ก่อน (ดู README)")
        return 1
    if not tensorrt_available():
        print("ERROR: import tensorrt ไม่ได้ — ใช้ venv แบบ --system-site-packages เพื่อเข้าถึง TensorRT ของ JetPack")
        return 1
    out = export_engine(inf, force=args.force)
    print("OK engine:", out)
    if engine_path(inf) != out:
        print("WARNING: engine path mismatch")
    return 0


if __name__ == "__main__":
    sys.exit(main())
