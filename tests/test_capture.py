import cv2
import numpy as np

from yamratri.capture import CameraCapture, FileSource, gst_pipeline, to_bgr


def _video(path, n=40, fps=20.0, gray=False):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120), not gray)
    for i in range(n):
        f = np.full((120, 160) if gray else (120, 160, 3), i * 5 % 255, np.uint8)
        w.write(f)
    w.release()


def test_to_bgr_handles_ir_grayscale():
    g = np.zeros((10, 20), np.uint8)
    assert to_bgr(g).shape == (10, 20, 3)
    assert to_bgr(np.zeros((10, 20, 4), np.uint8)).shape == (10, 20, 3)


def test_gst_pipeline_uses_hw_decoder_and_drops():
    p = gst_pipeline("rtsp://***@1.2.3.4/x", "h264")
    assert "nvv4l2decoder" in p and "drop=true" in p and "max-buffers=1" in p and "rtph264depay" in p
    assert "rtph265depay" in gst_pipeline("rtsp://h/x", "h265")


def test_file_source_downsamples_fps(tmp_path):
    p = tmp_path / "v.mp4"
    _video(p, n=40, fps=20.0)
    pkts = list(FileSource(str(p), fps_target=5.0, start_ts=1000.0))
    assert 9 <= len(pkts) <= 11  # 2 วินาที × 5 fps
    assert pkts[0].ts == 1000.0
    assert abs((pkts[1].ts - pkts[0].ts) - 0.2) < 1e-6
    assert all(pk.frame.shape == (120, 160, 3) for pk in pkts)


def test_file_source_grayscale_video(tmp_path):
    p = tmp_path / "ir.mp4"
    _video(p, n=10, gray=True)
    pkts = list(FileSource(str(p), fps_target=20.0, start_ts=0.0))
    assert pkts and pkts[0].frame.ndim == 3


def test_capture_without_url_does_not_crash():
    cap = CameraCapture("x", None)
    cap.run()  # คืนทันที (log error)
    assert not cap.online and cap.latest() is None
