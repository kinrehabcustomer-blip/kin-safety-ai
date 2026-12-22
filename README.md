# ยามราตรี (YamRatri) · kin-safety-ai

ระบบ AI บนกล้องวงจรปิด แจ้งเตือนพยาบาลเวรเมื่อ
1. **ผู้สูงอายุลุกออกจากเตียง** ในช่วงกลางคืน (20:00–06:00)
2. **ผู้สูงอายุล้ม หรือนอนอยู่บนพื้น** ตลอด 24 ชั่วโมง

ทุกอย่างประมวลผลบน NVIDIA Jetson Orin Nano ภาพไม่ออกนอกเครือข่าย สิ่งที่ส่งออกมีเฉพาะข้อความแจ้งเตือน (LINE) ซึ่งมีลิงก์กลับมาที่ dashboard ใน LAN
สเปกฉบับเต็มอยู่ใน [REQUIREMENTS.md](REQUIREMENTS.md)

```
[กล้อง RTSP] → capture (thread/กล้อง, HW decode, เฟรมล่าสุด)
             → inference (YOLO-pose TensorRT FP16 + ByteTrack)
             → rules engine (state machine ต่อเตียง/ต่อคน)
             → recorder (คลิป ±10s) · SQLite · alerter (shadow/LINE) · dashboard (FastAPI, LAN)
```

## โครงสร้าง

```
config/            cameras.yaml · rules.yaml (threshold ทุกตัว) · zones/<camera_id>.yaml
yamratri/          capture · inference · rules · pipeline · recorder · db · alerter · health · main
yamratri/dashboard FastAPI + templates (ภาษาไทย)
tools/             draw_zones · export_engine · m1_check · benchmark · check_env.sh
tests/             unit test (keypoint สังเคราะห์) + integration (replay) · tests/videos/README.md
deploy/            yamratri.service (systemd) · install.sh
docs/              environment · field_test_checklist · shadow_mode_guide
data/              (gitignore) events.db · events/YYYY-MM-DD/<id>.jpg|mp4 · status.json
```

---

## 1. ติดตั้งบน Jetson

> ใช้ VS Code + Remote-SSH เข้า Jetson แล้วเปิด terminal ที่โฟลเดอร์ `kin-safety-ai`

### 1.1 คัดลอกโปรเจกต์ไป Jetson
```bash
# จากเครื่องที่มีโค้ด (git bundle หรือ scp ทั้งโฟลเดอร์ ยกเว้น .venv / data / logs)
scp -r YamRatri/ <user>@<jetson-ip>:~/kin-safety-ai
# หรือใช้ git: git clone <repo> ~/kin-safety-ai
```

### 1.2 ตรวจ JetPack ก่อนติดตั้งอะไร
```bash
cat /etc/nv_tegra_release          # R36.x = JetPack 6 · R35.x = JetPack 5 · R39 = JetPack 7
python3 --version
sudo timedatectl set-timezone Asia/Bangkok   # ช่วงเวลาแจ้งลุกจากเตียงใช้เวลาเครื่อง
```

### 1.3 สร้าง venv ที่เห็น package ของ JetPack (OpenCV+GStreamer, TensorRT)
```bash
cd ~/kin-safety-ai
sudo apt update && sudo apt install -y python3-pip python3-venv ffmpeg
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -U pip
```

### 1.4 ติดตั้ง torch ที่มี CUDA (**ห้าม** `pip install torch` จาก PyPI บน JetPack 5/6)
ทำตาม [คู่มือ Ultralytics หน้า NVIDIA Jetson](https://docs.ultralytics.com/guides/nvidia-jetson/) ให้ตรงกับเวอร์ชัน JetPack
คำสั่งด้านล่างคัดมาจากคู่มือ ณ วันที่ 14 ธ.ค. 2569 **ถ้าลิงก์ใช้ไม่ได้ ให้ยึดตามคู่มือฉบับล่าสุด**

**JetPack 6.x (Python 3.10)**
```bash
pip install ultralytics
pip uninstall -y torch torchvision          # ตัวที่ ultralytics ดึงมาจาก PyPI ใช้กับ Jetson ไม่ได้
pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.10.0-cp310-cp310-linux_aarch64.whl
pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.25.0-cp310-cp310-linux_aarch64.whl
# torch 2.10 ต้องมี cuDSS (ตามคู่มือ):
wget https://developer.download.nvidia.com/compute/cudss/0.7.1/local_installers/cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb
sudo dpkg -i cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb
sudo cp /var/cudss-local-tegra-repo-ubuntu2204-0.7.1/cudss-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update && sudo apt-get -y install cudss
```

**JetPack 5.1.2 (Python 3.8)**
```bash
pip install ultralytics
pip uninstall -y torch torchvision
pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
pip install https://github.com/ultralytics/assets/releases/download/v0.0.0/torchvision-0.16.2+c6f3977-cp38-cp38-linux_aarch64.whl
pip install numpy==1.23.5
```

**JetPack 7.x** — ใน venv ใช้แค่ `pip install ultralytics` ก็พอ เพราะคู่มือระบุว่า wheel บน PyPI รองรับ CUDA 13 บน Orin แล้ว

ตรวจว่าใช้ CUDA ได้ (**ต้องได้ `True`**):
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 1.5 ติดตั้ง package ที่เหลือ และใช้ OpenCV ของ JetPack (มี GStreamer)
```bash
pip install -r requirements.txt
pip uninstall -y opencv-python opencv-python-headless   # ultralytics ดึงมา → บัง cv2 ของ JetPack ที่มี GStreamer
python -c "import cv2; print(cv2.__file__); print([l for l in cv2.getBuildInformation().splitlines() if 'GStreamer' in l])"
#   ต้องเห็น GStreamer: YES  (ถ้า NO → ระบบยังทำงานได้ แต่ decode ด้วย CPU — ดูหัวข้อแก้ปัญหา)
gst-inspect-1.0 nvv4l2decoder | head -3
```

### 1.6 บันทึกสภาพแวดล้อม + export TensorRT engine
```bash
bash tools/check_env.sh               # เขียนผลต่อท้าย docs/environment.md
python tools/export_engine.py         # yolo11n-pose → models/yolo11n-pose-640-fp16.engine (ใช้เวลาประมาณ 5–10 นาที ทำครั้งเดียว)
python -m pytest tests -q             # ต้องผ่านทั้งหมด
```
Engine ผูกกับเครื่องและเวอร์ชัน TensorRT ถ้าอัปเกรด JetPack ให้รัน `python tools/export_engine.py --force` ใหม่

ถ้าต้องการให้ GPU ทำงานเต็มที่ (Orin Nano Super ใช้โหมด `2` = MAXN_SUPER ส่วนรุ่นอื่นดูรายชื่อโหมดด้วย `grep "POWER_MODEL ID" /etc/nvpmodel.conf`):
```bash
sudo nvpmodel -m 2 && sudo jetson_clocks
```

---

## 2. ตั้งค่า

### 2.1 `.env` (secrets — ห้าม commit)
```bash
cp .env.example .env && chmod 600 .env && nano .env
```
| ตัวแปร | ใช้ทำอะไร |
|---|---|
| `MODE` | `shadow` (ค่าเริ่มต้น: บันทึกอย่างเดียว) / `live` (ส่ง LINE) |
| `RTSP_CAM01`… | RTSP URL ของ **substream** แต่ละกล้อง ชื่อตัวแปรต้องตรงกับ `rtsp_url_env` ใน `config/cameras.yaml` |
| `LINE_CHANNEL_ACCESS_TOKEN`, `LINE_GROUP_ID` | ใช้เฉพาะ live mode |
| `DASHBOARD_USER`, `DASHBOARD_PASSWORD` | Basic auth ถ้าไม่ใส่รหัส dashboard จะไม่เปิด |
| `DASHBOARD_HOST`, `DASHBOARD_PORT` | IP วง LAN ของ Jetson (เว้นว่าง = ตรวจหาอัตโนมัติ) ระบบไม่ยอม bind กับ 0.0.0.0 หรือ public IP |
| `DASHBOARD_PUBLIC_URL` | URL ที่ใส่ในข้อความ LINE ต้องเป็น URL ที่มือถือพยาบาลใน Wi-Fi ของหน่วยงานเปิดได้ |

### 2.2 `config/cameras.yaml`
ใส่ `id`, `room_name`, `rtsp_url_env`, `enabled`, `fps_target` (ค่าเริ่มต้น 8)

### 2.3 วาด zone ต่อกล้อง
```bash
# Jetson ไม่มีจอ (Remote-SSH): ดึงภาพจากกล้องเก็บไว้ก่อน
python tools/draw_zones.py --camera cam01 --save-frame      # → data/zones/cam01.jpg
# คัดลอกภาพมาโน้ตบุ๊กที่มี Python+OpenCV แล้ววาด:
python tools/draw_zones.py --camera cam01 --image cam01.jpg # → config/zones/cam01.yaml → copy กลับไป Jetson
```
ปุ่มที่ใช้: `b` เตียง / `f` พื้น / `d` ประตู · คลิกซ้าย = เพิ่มจุด · คลิกขวาหรือ Enter = ปิด polygon · `s` = บันทึก
แนะนำให้ดึงภาพตอนเปิดไฟ และวาด polygon เตียงให้คลุมทั้งที่นอน ถ้ามีหลายเตียงในภาพเดียว ระบบตั้ง `bed_id` เป็น 1, 2, … (แก้ชื่อในไฟล์ yaml ได้)

### 2.4 `config/rules.yaml`
threshold ทุกตัวอยู่ในไฟล์นี้ เมื่อแก้แล้วให้ `sudo systemctl restart yamratri`

---

## 3. รัน

| งาน | คำสั่ง |
|---|---|
| ตรวจ M1 (skeleton + fps) | `python tools/m1_check.py --camera cam01 --seconds 30` → `data/m1/cam01.mp4` |
| Replay คลิป (ปรับ threshold) | `python -m yamratri.main --source clip.mp4 --camera cam01 --start-time 02:00` → `data/replay/<clip>/events.csv`, `overlay.mp4` |
| รันจริง (หน้าจอ terminal) | `python -m yamratri.main` |
| วัดจำนวนกล้องที่รับได้ | `python tools/benchmark.py --max-cams 8` |
| Dashboard แยกโปรเซส | `python -m yamratri.dashboard` (ปกติ main เปิด dashboard ให้เองอยู่แล้ว) |
| ติดตั้ง service | `sudo bash deploy/install.sh` → `systemctl status yamratri` · `journalctl -u yamratri -f` |
| Unit test | `python -m pytest tests -q` |
| ดูหน้า dashboard ด้วยข้อมูลจำลอง (ไม่ต้องมีกล้อง) | `python tools/demo_dashboard.py` → http://127.0.0.1:8099 (user `demo` รหัส `demo`) · เพิ่ม `--fall` เพื่อดูตอนมีเหตุล้ม |

Dashboard: `http://<IP Jetson>:8080` มีหน้าสถานะกล้อง (ภาพสดพร้อม skeleton), หน้ารายการเหตุการณ์ (ภาพ + คลิป + ปุ่ม **แจ้งถูก/แจ้งผิด**) และหน้าสรุปพร้อมดาวน์โหลด CSV

### LINE Messaging API (สำหรับ live)
1. สร้าง LINE Official Account ใหม่สำหรับระบบนี้ → เปิด Messaging API ใน LINE Official Account Manager → ออก Channel access token (long-lived) ใน LINE Developers Console
2. บน Jetson รัน `.venv/bin/python tools/line_setup.py` → วาง token เลือกผู้รับ (คนเดียวหรือกลุ่ม) ส่งข้อความทดสอบ แล้วเลือกว่าจะเปิด live หรือยัง (ตัวช่วยหา Group ID และแก้ `.env` ให้)
3. ดูสถานะและโควตา: `tools/line_setup.py --check` · หยุดส่ง LINE ทันที: `tools/line_setup.py --off`

ข้อความที่ส่งมีรูปแบบ `[CRITICAL] ล้ม · ห้อง 101 · เตียง 1 · 02:14:33` ตามด้วยลิงก์ไปหน้า event **ระบบไม่ส่งรูปภาพออกนอกเครือข่าย**

---

## 4. การตีความสเปกที่ใช้ในโค้ด (ปรับได้ใน `rules.yaml`)

- **ตำแหน่งสะโพก** = กึ่งกลาง keypoint 11 และ 12 (ถ้าเห็นข้างเดียวใช้ข้างนั้น) ถ้า confidence < 0.3 จะใช้กึ่งกลางขอบล่างของ bbox แทน
- **"ออกนอกเตียง"** = สะโพกออกห่างขอบเตียงเกิน `bed_edge_margin` (0.05) ทำหน้าที่เป็น hysteresis กันสะโพกสั่นที่ขอบเตียง และกันกรณีนั่งขอบเตียง
- **track ใหม่ที่ขอบเตียง**: ถ้าเกิดห่างขอบเตียงไม่เกิน 0.05 ขณะเตียงอยู่ในสถานะ OCCUPIED, ไม่ได้มาจาก door และไม่มีใครอยู่บนเตียงนั้นให้เห็น ระบบจะถือว่าเป็นผู้ป่วยที่ลุกจากใต้ผ้าห่ม แล้ว**ใช้เกณฑ์ออกนอกเตียงต่อเนื่อง ≥ 5 วินาทีเหมือนกัน** (ไม่แจ้งทันที) เพื่อกันกรณีนั่งขอบเตียงแล้วนอนกลับ
- ผู้ป่วยลุกแล้วเดินพ้นกล้องก่อนครบ 5 วินาที → ยังนับเวลาต่อจากตำแหน่งสุดท้าย และยังแจ้ง เว้นแต่มีคนกลับขึ้นไปนอนบนเตียง
- **assisted** = มีคนอื่นอยู่ในภาพขณะยืนยันการลุก (ไม่นับกล่องที่ซ้อนกับคนเดิมเกิน IoU 0.5 ซึ่งเกิดเมื่อ track id สลับ)
- **การตกของสะโพก** วัดเทียบกับ "ขนาดตัว" = ด้านยาวของ bbox ก่อนตก (คนยืนคือความสูง bbox ตามสเปก) เพื่อไม่ให้คนที่นอนอยู่บนเตียงซึ่ง bbox เตี้ย ขยับนิดเดียวแล้วกลายเป็นการตก และจะจำว่า "เพิ่งตก" ไว้ `drop_latch_s` (5 วินาที)
- เวลาค้างของ FALL_SUSPECT และของการนอนนับ**เฉพาะตอนอยู่นอกเตียงหรืออยู่ใน floor** การนอนบนเตียงนานๆ จึงไม่สะสมเวลา
- คนที่นอนบนพื้นอยู่แล้วและเห็น keypoint ชัด จะเข้าเกณฑ์ 2 ใน 3 (มุมลำตัว + aspect) จึงได้ `FALL` ส่วน `ON_FLOOR` จะเกิดเมื่อเห็นเฉพาะรูปร่างนอน (เช่น keypoint ไม่ชัดใน IR)
- เมื่อแจ้ง FALL/ON_FLOOR ไปแล้ว ระบบจะส่งซ้ำทุก 2 นาทีพร้อมข้อความ "ยังอยู่บนพื้น" จนกว่าคนนั้นจะไม่อยู่ในท่านอนต่อเนื่อง `recover_seconds` (5 วินาที)
- ล้มขณะมีคนอื่นในห้อง **ยังแจ้งเสมอ** (ติด tag `others_present` ไว้เพื่อทราบ)
- กล้องดับเกิน 2 นาที → `CAMERA_OFFLINE` (ระดับ SYSTEM) และเมื่อกลับมา → `CAMERA_ONLINE` · ดับหลายตัวภายใน `alert.camera_group_seconds` รวมเป็นข้อความเดียว
- **ลุกแล้วไม่กลับเตียง** (`NOT_RETURNED`): ลุกในช่วง 20:00–06:00 แล้วไม่เห็นคนกลับมาบนเตียงเกิน `not_returned.minutes` (15 นาที) และผู้ป่วยไม่อยู่ในภาพ → แจ้งครั้งเดียว · ถ้ามีผู้ช่วยพาไปจะบันทึกแต่ไม่แจ้ง · สถานะนี้เริ่มใหม่เมื่อรีสตาร์ทหรือบันทึกกรอบใหม่
- **โซฟา/เก้าอี้** (`rest` ใน zones): สะโพกอยู่ในกรอบนี้ไม่นับว่าล้ม วาดเฉพาะเบาะที่นั่ง · ไม่แนะนำให้วาด floor เพราะล้มนอกกรอบ floor จะไม่ถูกแจ้ง
- **ตรวจซ้ำก่อนส่งเสียง** (`fall.sure_conf`): เห็นไหล่+สะโพกและโมเดลมั่นใจ → แจ้งทันที · หลักฐานอ่อน → ขึ้น "กำลังตรวจซ้ำ" ถ้ายังอยู่ในท่านั้นครบ `on_floor_seconds` หรือตัวหายจากภาพจึงแจ้ง ถ้าลุกเองก่อนจะบันทึกแบบไม่ส่งเสียง (tag `unsure`)
- **ตรวจกฎกับข้อมูลที่บันทึกไว้**: `nice -n 19 .venv/bin/python tools/replay_poses.py` เทียบกับที่กดแจ้งถูก/แจ้งผิด (อ่านอย่างเดียว)
- **ชนิดที่ส่ง LINE** เลือกที่ `alert.line_types` · `FALL` และ `ON_FLOOR` ส่งเสมอ · ชนิดอื่นยังบันทึกใน dashboard
- **การขยับใต้ผ้าห่ม** (`bed_motion`, ไฟล์ `yamratri/bed_motion.py`): YOLO หาคน ส่วน OpenCV ดูผิวผ้าในกรอบเตียง ขยับรวมครบ `body_seconds` (5) ใน `window_seconds` (20) = ร่างกายขยับ สั้นกว่านั้น = ผ้าเลื่อนหรือขยับสั้น ๆ · ถ้ามีคนนอนอยู่ การขยับแบบนี้ช่วยยืนยันว่ายังอยู่บนเตียงด้วย
- **มีสิ่งพ้นขอบเตียง** (`COVERED_EDGE`): มีสิ่งที่ต่อจากขอบเตียงออกมาค้างครบ `over_seconds` (20) ช่วง 20:00–06:00 · tag `over_moving` = ยังขยับ อาจเป็นขา · `over_still` = นิ่ง อาจเป็นชายผ้าห่ม · **บันทึกและขึ้น dashboard เท่านั้น ไม่มีเสียงและไม่เข้า LINE** จนกว่าจะทดสอบกับห้องจริง
- **ชื่อห้อง** แก้ที่เมนู "ชื่อห้อง/วาดกรอบ" เก็บใน `data/room_names.json` ไม่ขึ้น git

---

## 5. แก้ปัญหา

| อาการ | สาเหตุ / วิธีแก้ |
|---|---|
| `torch.cuda.is_available()` = False | ได้ torch จาก PyPI มา → `pip uninstall torch torchvision` แล้วติดตั้งตามข้อ 1.4 |
| log: `OpenCV built without GStreamer` | `opencv-python` จาก pip บัง cv2 ของ JetPack → `pip uninstall opencv-python opencv-python-headless` (ระบบยังทำงานได้ด้วย FFmpeg/CPU แต่ใช้ CPU มากขึ้น) |
| log: `GStreamer HW decode failed` | กล้องส่ง codec อื่น (เช่น MJPEG) หรือ URL ผิด ระบบจะ fallback เป็น FFmpeg ให้เอง ลองตั้งกล้องเป็น H.264 |
| log: `TensorRT engine not available` | ยังไม่ได้ export → `python tools/export_engine.py` (ถ้าไม่ export ระบบใช้ .pt ซึ่งช้ากว่า) |
| กล้อง offline ตลอด | ทดสอบ `ffprobe "rtsp://..."` บน Jetson, ตรวจ VLAN/รหัส, ต้องใช้ substream |
| fps < 5 | ลด `fps_target` ไม่ได้ช่วย ให้ใช้โมเดล `n`, ลด `inference.imgsz` เป็น 480, เปิด `nvpmodel` MAXN หรือลดจำนวนกล้อง |
| คลิปเล่นในเบราว์เซอร์ไม่ได้ | OpenCV ไม่มี H.264 encoder → ติดตั้ง `ffmpeg` (`sudo apt install ffmpeg`) ระบบจะแปลงเป็น H.264 ให้อัตโนมัติ หรือกดดาวน์โหลดคลิปไปดู |
| Dashboard เปิดไม่ได้ | ยังไม่ได้ใส่ `DASHBOARD_PASSWORD`, `DASHBOARD_HOST` ไม่ใช่ IP วง LAN หรือ firewall (`sudo ufw allow from 192.168.0.0/16 to any port 8080`) |
| แจ้งลุกจากเตียงไม่ทำงาน | ยังไม่ได้วาด zone เตียง, เวลาเครื่องผิด (`timedatectl`), อยู่นอกช่วง 20:00–06:00 หรือยังนอนบนเตียงไม่ถึง 10 วินาทีจึงยังไม่ OCCUPIED |
| service ไม่ขึ้นหลัง reboot | `systemctl status yamratri`, `journalctl -u yamratri -b` |

ความปลอดภัย / PDPA: ภาพทั้งหมดอยู่ในเครื่อง, secrets อยู่ใน `.env` (chmod 600), ใน log จะ mask รหัสใน RTSP URL เป็น `***`, dashboard เปิดเฉพาะ LAN และต้องใส่รหัส, คลิปลบอัตโนมัติเมื่อเกิน 30 วัน (ยกเว้น event ที่ติด label แล้ว) และควรแยก Jetson กับกล้องไว้ใน VLAN ที่แยกจาก Wi-Fi ผู้มาเยี่ยม

---

## 6. รายงานผลการพัฒนา (14 ธ.ค. 2569)

### 6.1 Milestone และ test
| Milestone | สถานะ | test |
|---|---|---|
| M1 Capture + inference + overlay | ✅ โค้ดครบ · ทดสอบ smoke กับโมเดลจริง (CPU) เห็น skeleton และ track id | `test_capture`, `test_config`, `test_geometry` + `tools/m1_check.py` |
| M2 Zone tool + rules engine + replay + unit tests | ✅ | `test_rules` 25 กรณี (ลุกจากเตียง, เดินผ่านเตียง, นั่งขอบเตียงแล้วนอนกลับ, ห่มผ้าแล้วลุก, ล้ม, นั่งลงพื้นช้าๆ, ก้มเก็บของ, พยาบาลพยุงลุก, cooldown, ส่งซ้ำ ฯลฯ), `test_replay` (คลิป IR สังเคราะห์) |
| M3 Recorder + SQLite + Alerter | ✅ | `test_recorder`, `test_db`, `test_alerter`, `test_pipeline` (event → คลิป + แถวใน DB, shadow ไม่ส่ง / live ส่ง LINE ผ่าน mock) |
| M4 Dashboard + label + หลายกล้อง + systemd + watchdog | ✅ โค้ดครบ · ทดสอบ smoke live loop + dashboard บนเครื่องพัฒนา | `test_dashboard`, `test_health` |
| M5 Shadow 14 คืน | ⏳ คนเป็นผู้ทำ | ดู [docs/shadow_mode_guide.md](docs/shadow_mode_guide.md) |

ผลล่าสุด (22 ธ.ค. 2569 บน Windows): **199 passed, 1 failed, 1 skipped** · ข้อที่ไม่ผ่านคือ `test_update_env_touches_only_named_keys` ซึ่งตรวจสิทธิ์ไฟล์แบบ Linux (chmod 600) จึงผ่านบน Windows ไม่ได้
ผลรอบ 14 ธ.ค.: **75 passed, 1 skipped** (ข้าม `test_replay_videos` เพราะยังไม่มีคลิปจริงใน `tests/videos/`)
**ยังไม่ได้ทดสอบบน Jetson จริง**: งานพัฒนาทำบนเครื่อง Windows ที่ไม่มี GPU NVIDIA ดังนั้น GStreamer HW decode, การ export TensorRT, systemd และ tegrastats ยังไม่ได้รันจริง

### 6.2 fps และจำนวนกล้อง
| ที่มา | ผล |
|---|---|
| **วัดจริง** บนเครื่องพัฒนา (CPU Intel, PyTorch, yolo11n-pose) | 1 กล้อง ประมาณ 9–13 fps · 2 กล้อง 4.7 fps/กล้อง (ใช้เป็นตัวเทียบเท่านั้น ไม่ใช่ตัวเลขของ Jetson) |
| **ประมาณการ** บน Orin Nano (TensorRT FP16 + HW decode) | ยังไม่ได้วัด คาดว่าอยู่ในช่วง 4–8 กล้องที่ 5–8 fps/กล้องตามสเปก **ต้องยืนยันด้วย** `python tools/benchmark.py --max-cams 8` และ `tools/m1_check.py` บน Jetson |

### 6.3 สิ่งที่ต้องทำต่อบน Jetson (checklist)
- [ ] คัดลอกโปรเจกต์ไป Jetson (`git clone` หรือ `git archive`) **อย่าคัดลอก `.venv` จาก Windows**
- [ ] ติดตั้งตามข้อ 1 → `torch.cuda.is_available()` = True, cv2 มี GStreamer
- [ ] `bash tools/check_env.sh` → ผลจะถูกบันทึกใน `docs/environment.md`
- [ ] `python tools/export_engine.py` → ได้ไฟล์ `.engine`
- [ ] `cp .env.example .env` แล้วใส่ **RTSP URL** (substream) ของทุกกล้อง และ `DASHBOARD_PASSWORD`
- [ ] แก้ `config/cameras.yaml` ให้ตรงกับห้องจริง
- [ ] `python tools/m1_check.py --camera cam01` → ต้องเห็น skeleton และ fps ≥ 5 (ตรวจรับ M1 บนเครื่องจริง)
- [ ] วาด zone ด้วย `tools/draw_zones.py` ครบทุกกล้อง
- [ ] `python tools/benchmark.py` → บันทึกจำนวนกล้องที่รับได้จริง
- [ ] ใส่ **LINE token / Group ID** ใน `.env` (ใช้ตอนเปิด live)
- [ ] `sudo bash deploy/install.sh` → ติดตั้ง **systemd service** แล้ว reboot เพื่อทดสอบว่าระบบขึ้นเอง
- [ ] ทดสอบหน้างานตาม [docs/field_test_checklist.md](docs/field_test_checklist.md)
- [ ] ถ่ายคลิปทดสอบลง `tests/videos/` ตาม [tests/videos/README.md](tests/videos/README.md)
- [ ] เริ่ม Shadow 14 คืนตาม [docs/shadow_mode_guide.md](docs/shadow_mode_guide.md)

### 6.4 ปัญหา ข้อจำกัด และ fallback
- **ไม่ได้พัฒนาบน Jetson**: ขั้นตอนตรวจ JetPack/CUDA/TensorRT/GStreamer ในขั้นที่ 0 จึงทำเป็นสคริปต์ `tools/check_env.sh` ไว้รันบน Jetson แทน
- ไม่มีโค้ดเดิมให้ต่อยอด (โฟลเดอร์ว่าง) จึงสร้างใหม่ทั้งหมดตามโครงสร้างในสเปก
- ทุก fallback ทำตามสเปกและบันทึกใน log ดูรายละเอียดใน [docs/environment.md](docs/environment.md): GStreamer → FFmpeg, TensorRT → .pt, H.264 → mp4v + ffmpeg
- โค้ดเขียนให้รองรับ Python 3.8 ขึ้นไป (JetPack 5) แต่ test รันบน Python 3.14 เท่านั้น ยังไม่ได้รันบน 3.8 หรือ 3.10 จริง
- Rules engine เป็น rule-based ที่ทดสอบด้วย keypoint สังเคราะห์ ค่า threshold จึงต้องปรับด้วยคลิปจริงและผล shadow mode (เช่น มุมกล้องสูงหรือต่ำมากจะทำให้มุมลำตัวและ aspect ratio เพี้ยน)
- 1 กล้องใช้ 1 instance ของโมเดล (เพราะ ByteTrack เก็บ state ในตัวโมเดล) จึงกิน RAM เพิ่มตามจำนวนกล้อง ให้วัดด้วย benchmark
- **ผ้าห่ม**: กล้องมองทะลุผ้าไม่ได้ `bed_motion` ทดสอบกับภาพจำลองเท่านั้น ค่าใน `rules.yaml` ยังไม่ได้ปรับกับห้องจริง และยังไม่ได้วัดความเร็วบน Jetson · ยังแยกไม่ได้: ขาที่นิ่งสนิทใต้ผ้ากับชายผ้าห่ม, ผ้าที่พัดลมเป่ากับคนขยับ · "ไม่เห็นการขยับ" ไม่ได้แปลว่าปลอดภัย และระบบไม่ได้วัดการหายใจ
- กรณีกล้องมองไม่เห็นประตู พยาบาลที่ "โผล่" ข้างเตียงขณะผู้ป่วยห่มผ้ามิด (มองไม่เห็นผู้ป่วย) แล้วเดินออก อาจถูกนับเป็นการลุกจากเตียงได้ จึงควรวาด zone `door` ทุกครั้งที่กล้องเห็นประตู
