# REQUIREMENTS — ยามราตรี (YamRatri) · kin-safety-ai

เวอร์ชัน 1.0 · 14 ธ.ค. 2569 · เจ้าของ: ดร.ธงชัย โชคถนอมทรัพย์

---

## 1. เป้าหมาย

ระบบ AI บนกล้องวงจรปิด แจ้งเตือนพยาบาลเวรเมื่อ
1. **ผู้สูงอายุลุกออกจากเตียง** ในช่วงกลางคืน (bed-exit)
2. **ผู้สูงอายุล้ม** หรือนอนอยู่บนพื้น (fall / on-floor) ตลอด 24 ชม.

ประมวลผลทั้งหมดในเครื่อง (on-device) ภาพไม่ออกนอกเครือข่าย ส่งออกเฉพาะข้อความแจ้งเตือน

### เฟส 1 (เอกสารนี้)
- โมเดล pretrained + กฎ (rule-based) — **ไม่เทรนโมเดลใหม่**
- รัน **Shadow mode** 2 สัปดาห์ใน 1–2 ห้อง (บันทึกอย่างเดียว ไม่ส่งแจ้งเตือนจริง) แล้วจึงเปิด Live mode
- เก็บคลิปทุกเหตุการณ์ + ผลยืนยันถูก/ผิดจากพยาบาล = dataset สำหรับ fine-tune เฟส 2

### นอกขอบเขตเฟส 1
- เทรน / fine-tune โมเดล
- จดจำใบหน้า หรือระบุตัวตนผู้ป่วย
- ระบบกดรับเคส (acknowledge) ผ่าน LINE
- เชื่อมต่อ ERP / Workforce Platform

---

## 2. ฮาร์ดแวร์และสภาพแวดล้อม

| รายการ | รายละเอียด |
|---|---|
| เครื่องประมวลผล | NVIDIA Jetson Orin Nano (ตรวจเวอร์ชัน JetPack ด้วย `cat /etc/nv_tegra_release` ก่อนติดตั้งอะไร) |
| กล้อง | กล้อง IP / NVR / DVR ในวง LAN ที่รองรับ RTSP · ใช้ **substream** (640×480 ถึง 1280×720) |
| ภาษา | Python (ใช้เวอร์ชันที่มากับ JetPack) |
| Editor | VS Code + Remote-SSH เข้า Jetson |
| โฟลเดอร์โปรเจกต์ | `kin-safety-ai` (มีโค้ดเดิมอยู่แล้ว — ต่อยอด ห้ามเขียนทับ) |

**ข้อควรระวัง Jetson:** ห้าม `pip install torch` ตรงจาก PyPI — จะได้ torch ที่ไม่มี CUDA ให้ใช้ wheel ของ NVIDIA สำหรับ JetPack ตามคู่มือ Ultralytics หน้า NVIDIA Jetson ตรวจด้วย `python -c "import torch; print(torch.cuda.is_available())"` ต้องได้ `True`

---

## 3. สถาปัตยกรรม

```
[กล้อง RTSP] ──► capture (1 thread/กล้อง, HW decode, เก็บเฉพาะเฟรมล่าสุด)
                    │
                    ▼
              inference (YOLO-pose TensorRT FP16 + tracker)
                    │  bbox + 17 keypoints + track_id
                    ▼
              rules engine (state machine ต่อเตียง / ต่อคน)
                    │  event
          ┌─────────┼──────────────┬──────────────┐
          ▼         ▼              ▼              ▼
      recorder   event DB      alerter        dashboard
     (คลิป ±10s)  (SQLite)   (LINE / shadow)   (FastAPI, LAN)
```

---

## 4. Requirement รายโมดูล

### 4.1 Config
- `config/cameras.yaml` — รายการกล้อง: `id`, `room_name`, `rtsp_url_env` (ชื่อตัวแปรใน .env ไม่ใช่ URL จริง), `enabled`, `fps_target`
- `config/zones/<camera_id>.yaml` — polygon พิกัดแบบ normalized (0–1): `bed` (ได้หลายเตียง มี `bed_id`), `floor`, `door`
- `config/rules.yaml` — threshold ทุกตัวในข้อ 4.4 แก้ได้โดยไม่ต้องแก้โค้ด + ช่วงเวลา bed-exit (default 20:00–06:00)
- `.env` — RTSP credentials, LINE Channel Access Token, LINE Group ID, รหัส dashboard · มี `.env.example` (ค่าว่าง) · `.env` อยู่ใน `.gitignore`
- `MODE=shadow|live` (default **shadow**)

### 4.2 Capture
- 1 thread (หรือ process) ต่อกล้อง
- ลำดับการถอดรหัส: GStreamer hardware decode (`nvv4l2decoder`) → fallback OpenCV FFmpeg ถ้า GStreamer ใช้ไม่ได้ (log ให้รู้ว่าใช้ตัวไหน)
- เก็บเฉพาะเฟรมล่าสุด (ทิ้งเฟรมค้าง) ไม่ให้ latency สะสม
- จำกัด fps ตาม `fps_target` (default 8)
- หลุดการเชื่อมต่อ → reconnect อัตโนมัติ แบบ backoff (2s → 4s → … สูงสุด 60s)
- กล้องดับเกิน 2 นาที → event `CAMERA_OFFLINE` (แจ้งเตือนแยกประเภท)
- **ห้าม** log RTSP URL ที่มีรหัสผ่าน (mask เป็น `***`)

### 4.3 Inference
- Ultralytics YOLO pose ขนาดเล็ก (n หรือ s) export เป็น **TensorRT engine FP16** · cache engine ไว้ ไม่ export ใหม่ทุกครั้งที่เปิด
- Tracking ด้วย ByteTrack (ผ่าน `model.track`) ให้ได้ `track_id` คงที่
- ใช้ keypoint ที่ confidence ≥ 0.3 · ต่ำกว่านั้นให้ fallback ใช้จุดกึ่งกลางขอบล่างของ bbox แทนตำแหน่งสะโพก
- ภาพ IR กลางคืน (ขาวดำ) ต้องรองรับ — ไม่มี preprocessing ที่สมมติว่าเป็นภาพสี

### 4.4 Rules engine
ทุกค่าตัวเลขด้านล่างเป็น **default** อยู่ใน `config/rules.yaml`

**A. Bed occupancy (ต่อเตียง)**
- `OCCUPIED` เมื่อมีคนที่จุดกึ่งกลางสะโพก (keypoint 11, 12) อยู่ใน polygon `bed` ต่อเนื่อง ≥ `occupy_seconds` (10s)
- คงสถานะ `OCCUPIED` ไว้แม้ตรวจไม่เจอคน (เช่น ห่มผ้ามิด) นานสูงสุด `occupancy_hold_minutes` (30 นาที)

**B. Bed-exit** (เฉพาะช่วงเวลาที่กำหนด)
- เงื่อนไข: เตียง `OCCUPIED` และ
  - track ที่เคยอยู่ในเตียง มีสะโพกออกนอก polygon `bed` ต่อเนื่อง ≥ `bed_exit_seconds` (5s) **หรือ**
  - เกิด track ใหม่ที่จุดเริ่มต้นติดขอบเตียง (ระยะ ≤ `bed_edge_margin` 0.05) และไม่ได้มาจาก zone `door`
- คนที่เดินผ่านเตียงแต่ไม่เคยอยู่ในเตียง → **ไม่นับ**
- มีคนอื่นอยู่ในห้องขณะลุก (เช่น พยาบาลพยุง) → ติด tag `assisted` · config `suppress_assisted: true` = ไม่ส่งแจ้งเตือน แต่บันทึก
- ระดับ: `WARNING`

**C. Fall / On-floor** (24 ชม.)
- `FALL_SUSPECT` เมื่อเข้าอย่างน้อย 2 ใน 3 ข้อ:
  1. มุมลำตัว (เส้นจากกึ่งกลางไหล่ → กึ่งกลางสะโพก) เอียงจากแนวดิ่ง > `torso_angle_deg` (60°)
  2. สะโพกตกลง > `drop_ratio` (0.4 × ความสูง bbox ก่อนตก) ภายใน `drop_window_s` (1.0s)
  3. bbox กว้าง/สูง > `aspect_ratio` (1.2)
- `FALL_CONFIRMED` เมื่อ `FALL_SUSPECT` ค้าง ≥ `fall_confirm_seconds` (3s) **และ** ตำแหน่งอยู่นอก `bed` (อยู่ใน `floor` ถ้ากำหนดไว้)
- `ON_FLOOR`: ไม่เห็นจังหวะตก แต่พบคนนอนในพื้นที่ `floor` ต่อเนื่อง ≥ `on_floor_seconds` (10s)
- ระดับ: `CRITICAL`

**D. ป้องกันแจ้งซ้ำ**
- cooldown ต่อ (กล้อง, ประเภท event) = `cooldown_seconds` (60s)
- `FALL_CONFIRMED` / `ON_FLOOR` ยังค้างอยู่ทุก `repeat_minutes` (2 นาที) → ส่งซ้ำพร้อมข้อความ "ยังอยู่บนพื้น"

### 4.5 Alerter
- **Shadow mode:** บันทึก event ลง DB + log อย่างเดียว ไม่ส่งออก
- **Live mode:** LINE Messaging API push เข้ากลุ่มพยาบาลเวร
- รูปแบบข้อความ: `[CRITICAL] ล้ม · ห้อง <room_name> · เตียง <bed_id> · 02:14:33`
- **ไม่ส่งรูปภาพออกนอกเครือข่ายใน default** (LINE image message ต้องใช้ HTTPS URL สาธารณะ = ต้องอัปภาพผู้ป่วยขึ้น cloud — ขัดหลัก on-device / PDPA) · ใส่ลิงก์ไปหน้า event บน dashboard ใน LAN แทน
- ออกแบบ `Alerter` เป็น interface (ต่อช่องทางอื่นภายหลังได้) · retry 3 ครั้งเมื่อส่งไม่สำเร็จ แล้ว log error

### 4.6 Recorder
- Ring buffer ต่อกล้อง บันทึกคลิป **10s ก่อน + 10s หลัง** เหตุการณ์ (MP4) + snapshot (JPG มีกรอบ bbox/keypoints)
- เก็บที่ `data/events/YYYY-MM-DD/<event_id>.*`
- ลบอัตโนมัติเมื่อเกิน `retention_days` (30) หรือดิสก์เหลือน้อยกว่า `min_free_gb` (5) — ลบเก่าสุดก่อน
- event ที่ถูกติด label แล้ว (ข้อ 4.8) **ไม่ลบอัตโนมัติ** (เป็น dataset)

### 4.7 Event database (SQLite)
ตาราง `events`: `id`, `ts`, `camera_id`, `room_name`, `bed_id`, `type`, `severity`, `confidence`, `tags`, `mode`, `snapshot_path`, `clip_path`, `sent` (bool), `label` (`true_positive` / `false_positive` / null), `labeled_by`, `labeled_at`, `note`

### 4.8 Dashboard (FastAPI, LAN เท่านั้น)
- หน้าสถานะ: กล้องทุกตัว (online/offline, fps จริง, สถานะเตียง)
- หน้ารายการ event: ดู snapshot + เล่นคลิป, กรองตามวัน/ห้อง/ประเภท
- ปุ่ม **"แจ้งถูก" / "แจ้งผิด"** ต่อ event → เขียน `label` ลง DB
- หน้า export: ดาวน์โหลด CSV สรุปรายวัน (จำนวน event, แยกถูก/ผิด, ต่อห้อง)
- Basic auth (รหัสจาก .env) · bind เฉพาะ IP วง LAN · ไม่เปิด port ออกอินเทอร์เน็ต

### 4.9 เครื่องมือวาด zone
- `tools/draw_zones.py --camera <id>` ดึง 1 เฟรมจากกล้อง → คลิกวาด polygon (bed / floor / door) → บันทึกเป็น `config/zones/<id>.yaml`

### 4.10 Replay mode
- รัน pipeline เดียวกันกับไฟล์วิดีโอ (`--source path/to/video.mp4`) แทน RTSP
- ใช้สำหรับปรับ threshold และทดสอบซ้ำ · ผลลัพธ์ = รายการ event + วิดีโอที่วาด overlay

### 4.11 Deployment & Health
- `systemd` service: เริ่มเองตอนเปิดเครื่อง, restart อัตโนมัติเมื่อ crash
- heartbeat ทุก 60s ลง log · ถ้า main loop ค้าง > 2 นาที → watchdog restart
- เก็บอุณหภูมิ/การใช้ GPU จาก `tegrastats` ลง log ทุก 5 นาที
- log แบบ rotate (ไม่ให้ดิสก์เต็ม)

---

## 5. เป้าหมายประสิทธิภาพ

| ตัววัด | เป้าหมาย |
|---|---|
| fps ประมวลผลจริงต่อกล้อง | ≥ 5 fps |
| เวลาตั้งแต่เกิดเหตุถึงส่งแจ้งเตือน | ≤ threshold ของกฎ + 3 วินาที |
| จำนวนกล้องต่อเครื่อง | วัดจริงแล้วรายงาน (คาดการณ์ 4–8 ตัว — ไม่ยืนยัน) |
| ทำงานต่อเนื่อง | ≥ 7 วันไม่ต้องรีสตาร์ทด้วยมือ |

## 6. เกณฑ์ผ่าน (Acceptance) ก่อนเปิด Live mode

| ตัววัด | เกณฑ์ (ปรับได้หลัง shadow) |
|---|---|
| จับการล้มจากการทดสอบจำลอง (ล้มลงเบาะ ≥ 20 ครั้ง หลายมุม หลายท่า) | ≥ 95% |
| จับการลุกจากเตียงจากการทดสอบจำลอง (≥ 20 ครั้ง กลางวัน + IR กลางคืน) | ≥ 95% |
| แจ้งเตือนผิด | ≤ 1 ครั้ง / ห้อง / คืน |
| Shadow mode | ครบ 14 คืน เทียบกับบันทึกพยาบาลเวร |

## 7. การทดสอบ

- **Unit test** rules engine ด้วยลำดับ keypoint สังเคราะห์: ลุกจากเตียง, เดินผ่านเตียง, นั่งขอบเตียงแล้วนอนกลับ, ล้ม, นั่งลงพื้นช้าๆ, ก้มเก็บของ, พยาบาลพยุงลุก
- **Integration test** ด้วย replay mode กับคลิปจริงที่เก็บไว้ใน `tests/videos/`
- **Checklist ทดสอบหน้างาน** (`docs/field_test_checklist.md`): ไฟเปิด/ปิด, IR, ห่มผ้า, รถเข็น, 2 คนในห้อง, กล้องหลุดแล้วกลับมา

## 8. ความปลอดภัยและ PDPA

- ภาพประมวลผลในเครื่องเท่านั้น ไม่อัปขึ้น cloud
- Secrets อยู่ใน `.env` เท่านั้น · ไม่ commit · ไม่พิมพ์ลง log
- Dashboard เฉพาะ LAN + รหัสผ่าน
- คลิปลบอัตโนมัติตาม retention (ยกเว้นที่ติด label เป็น dataset)
- Jetson และกล้องควรอยู่ VLAN แยกจาก Wi-Fi ผู้มาเยี่ยม

## 9. โครงสร้างโฟลเดอร์ (เป้าหมาย — ปรับให้เข้ากับโค้ดเดิม)

```
kin-safety-ai/
├── REQUIREMENTS.md
├── README.md                # วิธีติดตั้ง / ตั้งค่า / รัน / แก้ปัญหา
├── .env.example
├── config/
│   ├── cameras.yaml
│   ├── rules.yaml
│   └── zones/
├── yamratri/
│   ├── capture.py
│   ├── inference.py
│   ├── rules.py
│   ├── alerter.py
│   ├── recorder.py
│   ├── db.py
│   ├── dashboard/
│   └── main.py
├── tools/
│   ├── draw_zones.py
│   └── export_engine.py
├── tests/
├── deploy/yamratri.service
├── docs/field_test_checklist.md
└── data/                    # อยู่ใน .gitignore
```

## 10. Milestones

| # | ผลลัพธ์ | ตรวจรับ |
|---|---|---|
| M1 | Capture + inference กล้อง 1 ตัว แสดงภาพ overlay keypoints | เห็น skeleton บนภาพจริง, fps ≥ 5 |
| M2 | Zone tool + rules engine + replay mode + unit tests | test ผ่านครบ, replay คลิปแล้วได้ event ถูก |
| M3 | Recorder + SQLite + Alerter (shadow/live) | เกิด event แล้วมีคลิป + แถวใน DB, live ส่ง LINE ได้ |
| M4 | Dashboard + label + หลายกล้อง + systemd + watchdog | รีบูตเครื่องแล้วระบบขึ้นเอง, กด label ได้ |
| M5 | Shadow mode 14 คืน + รายงานสรุป | ผ่านเกณฑ์ข้อ 6 → เปิด live |
