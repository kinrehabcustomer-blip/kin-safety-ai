"""Inference — Ultralytics YOLO pose + ByteTrack (REQUIREMENTS ข้อ 4.3).

ลำดับการโหลดโมเดล:
1. ``models/<name>.engine`` (TensorRT FP16 ที่ export ไว้แล้ว — cache)
2. ถ้ายังไม่มี engine และมี CUDA + TensorRT → export ครั้งเดียวแล้ว cache
3. fallback: ใช้ .pt ตรงๆ (ช้ากว่า — log เตือน)

1 instance ต่อกล้อง เพราะ tracker (ByteTrack) ของ Ultralytics เก็บ state ไว้ใน model object
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np

from .config import PROJECT_ROOT, Section
from .types import Detection

log = logging.getLogger(__name__)


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def tensorrt_available() -> bool:
    try:
        import tensorrt  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def engine_path(inf: Section) -> Path:
    engine_dir = Path(inf.get("engine_dir", "models"))
    if not engine_dir.is_absolute():
        engine_dir = PROJECT_ROOT / engine_dir
    stem = Path(str(inf.model)).stem
    suffix = "-fp16" if inf.get("half", True) else "-fp32"
    return engine_dir / ("%s-%d%s.engine" % (stem, int(inf.get("imgsz", 640)), suffix))


def pt_path(inf: Section) -> Path:
    p = Path(str(inf.model))
    if p.is_absolute():
        return p
    engine_dir = Path(inf.get("engine_dir", "models"))
    if not engine_dir.is_absolute():
        engine_dir = PROJECT_ROOT / engine_dir
    return engine_dir / p.name


def export_engine(inf: Section, force: bool = False) -> Path:
    """export .pt → TensorRT engine FP16 แล้วเก็บไว้ที่ engine_path() (ใช้ซ้ำทุกครั้งที่เปิด)."""
    from ultralytics import YOLO

    out = engine_path(inf)
    if out.exists() and not force:
        log.info("TensorRT engine cached: %s", out)
        return out
    pt = pt_path(inf)
    pt.parent.mkdir(parents=True, exist_ok=True)
    log.info("Exporting %s → TensorRT (half=%s imgsz=%s) — ใช้เวลาหลายนาทีบน Jetson", pt, inf.get("half", True),
             inf.get("imgsz", 640))
    model = YOLO(str(pt))  # ดาวน์โหลดอัตโนมัติถ้าเป็นชื่อโมเดลมาตรฐาน
    produced = model.export(format="engine", half=bool(inf.get("half", True)), imgsz=int(inf.get("imgsz", 640)),
                            device=0, batch=1, dynamic=False)
    produced = Path(str(produced))
    out.parent.mkdir(parents=True, exist_ok=True)
    if produced.resolve() != out.resolve():
        shutil.move(str(produced), str(out))
    log.info("TensorRT engine saved: %s", out)
    return out


class PoseEstimator:
    """ห่อ YOLO pose + tracker ของกล้อง 1 ตัว."""

    def __init__(self, inf: Section, camera_id: str = "", allow_export: bool = True) -> None:
        from ultralytics import YOLO

        self.inf = inf
        self.camera_id = camera_id
        self.cuda = cuda_available()
        eng = engine_path(inf)
        if eng.exists():
            src, self.backend = eng, "tensorrt-fp16" if inf.get("half", True) else "tensorrt-fp32"
        else:
            src = None
            if allow_export and self.cuda and tensorrt_available():
                try:
                    src = export_engine(inf)
                    self.backend = "tensorrt-fp16" if inf.get("half", True) else "tensorrt-fp32"
                except Exception as ex:  # noqa: BLE001 — export พัง (เช่น ไม่มี onnx) → ใช้ .pt ต่อ ไม่หยุดระบบ
                    log.warning("[%s] TensorRT export failed (%s: %s) — falling back to PyTorch",
                                camera_id, type(ex).__name__, ex)
        if src is None:
            src = pt_path(inf)
            src.parent.mkdir(parents=True, exist_ok=True)
            self.backend = "pytorch-%s" % ("cuda" if self.cuda else "cpu")
            log.warning("[%s] TensorRT engine not available — using %s (%s). Run tools/export_engine.py on Jetson.",
                        camera_id, src.name, self.backend)
        self.model = YOLO(str(src), task="pose")
        self.device = 0 if self.cuda else "cpu"
        log.info("[%s] pose model loaded: %s (%s)", camera_id, Path(str(src)).name, self.backend)

    def infer(self, frame: np.ndarray) -> List[Detection]:
        inf = self.inf
        results = self.model.track(
            frame,
            persist=True,
            tracker=str(inf.get("tracker", "bytetrack.yaml")),
            conf=float(inf.get("det_conf", 0.35)),
            iou=float(inf.get("iou", 0.5)),
            imgsz=int(inf.get("imgsz", 640)),
            half=bool(inf.get("half", True)) and self.cuda,
            device=self.device,
            classes=[0],
            verbose=False,
        )
        return results_to_detections(results[0], frame.shape[1], frame.shape[0])


def results_to_detections(r, frame_w: int, frame_h: int) -> List[Detection]:
    """แปลงผล Ultralytics → Detection · ข้ามกล่องที่ tracker ยังไม่ให้ id."""
    out: List[Detection] = []
    boxes = getattr(r, "boxes", None)
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int)
    kps: Optional[np.ndarray] = None
    if getattr(r, "keypoints", None) is not None and r.keypoints.data is not None:
        kps = r.keypoints.data.cpu().numpy()  # (N, 17, 3)
    for i in range(len(ids)):
        if kps is not None and i < len(kps) and kps.shape[-1] == 3:
            kp = [tuple(map(float, k)) for k in kps[i]]
        else:
            kp = [(0.0, 0.0, 0.0)] * 17
        out.append(Detection(
            track_id=int(ids[i]),
            bbox=tuple(map(float, xyxy[i])),  # type: ignore[arg-type]
            conf=float(confs[i]),
            keypoints=kp,
            frame_w=frame_w,
            frame_h=frame_h,
        ))
    return out
