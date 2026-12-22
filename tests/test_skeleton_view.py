"""โหมดเส้นแกน: พื้นดำ ไม่มีภาพจริง ไม่วาดใบหน้า ขึ้น "มองไม่เห็นคน" เมื่อไม่มีคน."""
import numpy as np

from synth import person
from yamratri.config import load_rules, parse_zones
from yamratri.pipeline import CameraPipeline
from yamratri.capture import FramePacket
from yamratri.skeleton_view import COLORS, render_message, render_skeleton

ZONES = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.3, 0.35], [0.65, 0.35], [0.65, 0.7], [0.3, 0.7]]}]}, "t")


def _colored(img, bgr):
    return int(np.all(img == np.array(bgr, np.uint8), axis=-1).sum())


def test_background_is_black_and_independent_of_any_frame():
    img = render_skeleton(640, 480, [], ZONES, ts=1_800_000_000.0, room="101")
    assert img.shape == (480, 640, 3)
    # ไม่มีคน → ไม่มีเส้นสีใดนอกจากกรอบเตียง/ตัวอักษร · พื้นหลังดำเกือบทั้งภาพ
    assert (img.sum(axis=-1) == 0).mean() > 0.95


def test_no_person_says_cannot_see_person_not_normal():
    import yamratri.skeleton_view as sv

    seen = []
    orig = sv._draw_texts
    sv._draw_texts = lambda img, items: (seen.extend(t[1] for t in items), orig(img, items))[1]
    try:
        render_skeleton(640, 480, [], ZONES, ts=1_800_000_000.0)
    finally:
        sv._draw_texts = orig
    assert "มองไม่เห็นคน" in seen and "ปกติ" not in seen


def test_skeleton_uses_level_color_and_draws_no_face_points():
    d = person(1, (0.47, 0.52), "lying")
    img = render_skeleton(640, 480, [d], ZONES, levels={1: "urgent"}, ts=1_800_000_000.0)
    assert _colored(img, COLORS["urgent"]) > 50
    # จุดใบหน้า (index 0 = จมูก) ต้องไม่ถูกวาดเป็นจุดเดี่ยว: ลองตัดทุก keypoint ลำตัวออก → ไม่เหลือเส้น/วงกลม
    d2 = person(1, (0.47, 0.52), "lying")
    d2.keypoints = [k if i < 5 else (0.0, 0.0, 0.0) for i, k in enumerate(d2.keypoints)]
    img2 = render_skeleton(640, 480, [d2], ZONES, levels={1: "urgent"}, ts=1_800_000_000.0)
    assert _colored(img2, COLORS["urgent"]) == 0


def test_low_confidence_joints_are_not_drawn():
    d = person(1, (0.47, 0.52), "standing", kp_conf=0.1)
    img = render_skeleton(640, 480, [d], ZONES, levels={1: "urgent"}, ts=1_800_000_000.0, kp_conf=0.3)
    assert _colored(img, COLORS["urgent"]) == 0


def test_message_screen_is_black_with_text():
    img = render_message(640, 480, "โหมดเส้นแกนขัดข้อง", 1_800_000_000.0)
    assert (img.sum(axis=-1) == 0).mean() > 0.95 and img.sum() > 0


class _Est:
    backend = "fake"

    def __init__(self, dets):
        self.dets = dets

    def infer(self, frame):
        return self.dets


def test_pipeline_preview_is_skeleton_and_failure_never_shows_real(monkeypatch):
    rules = load_rules()
    frame = np.full((480, 640, 3), 200, np.uint8)                    # "ภาพจริง" สีสว่าง
    pipe = CameraPipeline("cam01", "101", ZONES, rules, _Est([person(1, (0.47, 0.52), "lying")]))
    pipe.step(FramePacket(frame=frame, ts=1_800_000_000.0, seq=1))
    import cv2

    jpg = pipe.preview_jpeg()
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert img.mean() < 20                                            # พื้นดำ ไม่ใช่ภาพ 200
    real = cv2.imdecode(np.frombuffer(pipe.preview_jpeg(real=True), np.uint8), cv2.IMREAD_COLOR)
    assert real.mean() > 150                                          # ภาพจริงมีเฉพาะเมื่อขอ real=True (dashboard เช็คการปลดล็อก)

    import yamratri.pipeline as pl

    monkeypatch.setattr(pl, "render_skeleton", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    pipe.step(FramePacket(frame=frame, ts=1_800_000_001.0, seq=2))
    img = cv2.imdecode(np.frombuffer(pipe.preview_jpeg(), np.uint8), cv2.IMREAD_COLOR)
    assert img.mean() < 20                                            # ขัดข้อง → จอดำ ไม่สลับเป็นภาพจริง


def test_joint_at_origin_is_treated_as_missing():
    """โมเดลคืนจุดที่หาไม่เจอเป็น (0,0) ด้วย conf สูงได้ → ต้องไม่ลากเส้นจากมุมซ้ายบน."""
    d = person(1, (0.47, 0.52), "standing")
    kps = [list(k) for k in d.keypoints]
    kps[13] = [0.0, 0.0, 0.9]
    d.keypoints = [tuple(k) for k in kps]
    img = render_skeleton(640, 480, [d], ZONES, levels={1: "urgent"}, ts=1_800_000_000.0)
    body = img[70:-30]                                   # ตัดแถบข้อความด้านบน/ล่างออก
    ys, xs = np.where(np.all(body == np.array(COLORS["urgent"], np.uint8), axis=-1))
    assert len(xs) > 0 and xs.min() > 100              # ไม่มีเส้นลากไปมุมซ้ายบน


def test_preview_width_shrinks_but_keeps_mode():
    import cv2

    frame = np.full((1080, 1920, 3), 200, np.uint8)
    pipe = CameraPipeline("cam01", "101", ZONES, load_rules(), _Est([]))
    assert pipe.preview_jpeg(real=True, width=640) is None        # ยังไม่มีเฟรม
    pipe.step(FramePacket(frame=frame, ts=1_800_000_000.0, seq=1))
    dec = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)  # noqa: E731
    small, real = dec(pipe.preview_jpeg(width=640)), dec(pipe.preview_jpeg(real=True, width=640))
    assert small.shape == real.shape == (360, 640, 3)
    assert small.mean() < 20 and real.mean() > 150
    assert dec(pipe.preview_jpeg(width=4000)).shape == (1080, 1920, 3)   # ไม่ขยายภาพ


def test_plain_real_preview_has_no_overlay():
    import cv2

    frame = np.full((480, 640, 3), 120, np.uint8)
    pipe = CameraPipeline("cam01", "101", ZONES, load_rules(), _Est([]))
    pipe.step(FramePacket(frame=frame, ts=1_800_000_000.0, seq=1))
    dec = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR).astype(int)  # noqa: E731
    plain, real = dec(pipe.preview_jpeg(real=True, plain=True)), dec(pipe.preview_jpeg(real=True))
    assert abs(plain - 120).max() <= 3                       # ภาพล้วน ไม่มีหัวข้อความ/กรอบเตียง
    assert abs(real - 120).max() > 50                        # แบบเดิมยังวาดทับ


def test_bare_view_keeps_body_and_bed_number_but_no_captions():
    zones = parse_zones({"beds": [{"bed_id": "1", "polygon": [[0.3, 0.02], [0.6, 0.02], [0.6, 0.8], [0.3, 0.8]]},
                                  {"bed_id": "ก", "polygon": [[0.7, 0.4], [0.9, 0.4], [0.9, 0.8]]}]}, "c")
    img = render_skeleton(640, 480, [person(1, (0.45, 0.5), "lying")], zones, levels={1: "normal"}, ts=1.0,
                          room="101", captions=False)
    assert img[:60, :150].max() == 0 and img[450:].max() == 0      # ไม่มีชื่อห้อง เวลา หรือข้อความท้ายภาพ
    assert (img == COLORS["normal"]).all(axis=2).any()             # ยังมีเส้นแกน
    assert img[14:36, 192:300].any()                               # เลขเตียงอยู่ในภาพแม้กรอบชิดขอบบน
