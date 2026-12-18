# สภาพแวดล้อม (Environment)

## สถานะ ณ 14 ธ.ค. 2569

โค้ดพัฒนาและทดสอบบน**เครื่อง Windows (เครื่องพัฒนา)** แล้วจึงนำไปติดตั้งบน Jetson
ผลตรวจของ Jetson จริง (JetPack, CUDA, TensorRT, GStreamer) **ยังไม่มี** ให้รันคำสั่งนี้บน Jetson หลังติดตั้งตาม README ข้อ 1:

```bash
bash tools/check_env.sh     # เขียนผลต่อท้ายไฟล์นี้โดยอัตโนมัติ
```

### เครื่องพัฒนา (ไม่ใช่ Jetson — ใช้เขียนโค้ดและรัน test เท่านั้น)

| รายการ | ผล |
|---|---|
| OS | Windows 11 (10.0.26300), Intel x86-64 |
| Python | 3.14.3 (venv `--system-site-packages`) |
| torch | 2.10.0+cpu · `cuda.is_available()` = **False** (ไม่มี GPU NVIDIA) |
| ultralytics | 8.4.19 · โมเดล `yolo11n-pose.pt` |
| OpenCV | 4.13.0 (pip) · GStreamer: **NO** → ใช้ FFmpeg |
| TensorRT | ไม่มี |
| `nv_tegra_release`, `nvv4l2decoder`, `tegrastats` | ไม่มี (ไม่ใช่ Jetson) |
| fastapi / uvicorn | ติดตั้งใน `.venv` |
| ผล test | 75 passed, 1 skipped (`test_replay_videos` ข้ามเพราะยังไม่มีคลิปจริง) |
| fps (CPU, yolo11n-pose .pt, ภาพ 640×360) | ประมาณ 13 fps สำหรับกล้องเดียว (m1_check) · benchmark: 1 กล้อง 9.0 fps, 2 กล้อง 4.7 fps/กล้อง |

## Fallback ที่ระบบรองรับ (และบันทึกใน log ว่าใช้ตัวไหน)

| ทางหลัก | Fallback | เกิดเมื่อ | ผลกระทบ |
|---|---|---|---|
| GStreamer `nvv4l2decoder` (H.264 → H.265) | OpenCV FFmpeg (CPU decode, RTSP over TCP) | OpenCV ไม่มี GStreamer หรือ pipeline เปิดไม่ได้ | ใช้ CPU มากขึ้น รองรับกล้องได้น้อยลง |
| TensorRT engine FP16 (`models/*.engine`) | ไฟล์ `.pt` (PyTorch CUDA หรือ CPU) | ยังไม่ได้ export, ไม่มี CUDA หรือไม่มี TensorRT | ช้ากว่า 2–5 เท่า |
| คลิป H.264 (`avc1`) | `mp4v` แล้วแปลงเป็น H.264 ด้วย `ffmpeg` CLI (ถ้ามี) | OpenCV ไม่มี H.264 encoder (Orin Nano ไม่มี hardware encoder) | ใช้ CPU ชั่วครู่หลังเกิด event |
| `tegrastats` ลง log ทุก 5 นาที | ข้าม (log ครั้งเดียว) | ไม่ใช่ Jetson | — |
| systemd watchdog (sd_notify) | watchdog ภายในโปรเซส: ออกจากโปรแกรมเมื่อ loop ค้างเกิน 120 วินาที | รันนอก systemd | — |

## หมายเหตุสำหรับ Jetson

- ห้าม `pip install torch` จาก PyPI บน JetPack 5/6 (ดู README ข้อ 1.4) และตรวจว่า `torch.cuda.is_available()` ได้ `True`
- หลัง `pip install ultralytics` ให้ `pip uninstall opencv-python` เพื่อกลับไปใช้ cv2 ของ JetPack ที่มี GStreamer
- Engine ผูกกับเครื่องและเวอร์ชัน TensorRT ถ้าอัปเกรด JetPack ให้ export ใหม่ด้วย `--force`
- Orin Nano ไม่มี DLA และไม่มี hardware video encoder (มีแต่ตัว decode)
- ตั้ง timezone เป็น `Asia/Bangkok` เพราะช่วงเวลาแจ้งลุกจากเตียงใช้เวลาของเครื่อง

<!-- ผลจาก tools/check_env.sh จะถูกเขียนต่อท้ายบรรทัดนี้ -->
