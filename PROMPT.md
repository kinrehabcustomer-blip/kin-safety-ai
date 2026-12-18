# PROMPT — วางใน Claude Code (VS Code) ที่โฟลเดอร์ kin-safety-ai

> ก่อนใช้: วางไฟล์ `REQUIREMENTS.md` ไว้ที่ root ของ `kin-safety-ai` แล้วคัดลอกข้อความในกรอบด้านล่างทั้งหมดไปวาง

---

```
ทำเสร็จเลยไม่ต้องถามยืนยัน จบรอบเดียว

โปรเจกต์: ยามราตรี (YamRatri) — ระบบ AI บนกล้องวงจรปิด แจ้งเตือนผู้สูงอายุลุกจากเตียงกลางคืน และล้ม
เครื่อง: NVIDIA Jetson Orin Nano · Python · โฟลเดอร์ kin-safety-ai
สเปกฉบับเต็มอยู่ใน REQUIREMENTS.md — เป็น source of truth ทำตามทุกข้อ

## ขั้นที่ 0 — สำรวจก่อนแตะโค้ด (ห้ามข้าม)
1. อ่าน REQUIREMENTS.md ทั้งไฟล์
2. อ่านโค้ดเดิมทุกไฟล์ในโฟลเดอร์นี้ (cat ก่อนแก้เสมอ) สรุปว่าอะไรทำงานได้แล้ว อะไรยังไม่มี
3. ตรวจสภาพแวดล้อม แล้วบันทึกผลลง docs/environment.md:
   - cat /etc/nv_tegra_release (เวอร์ชัน JetPack)
   - python3 --version
   - python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   - ultralytics, opencv (มี GStreamer ไหม: cv2.getBuildInformation()), tensorrt ติดตั้งแล้วหรือยัง
   - gst-inspect-1.0 nvv4l2decoder
   - df -h, free -h
4. ถ้ายังไม่ได้ git init ให้ init + สร้าง .gitignore (.env, data/, *.engine, __pycache__, .venv) แล้ว commit สถานะเดิมก่อนแก้อะไร = backup

## กฎการทำงาน
- ต่อยอดโค้ดเดิม ห้ามลบหรือเขียนทับส่วนที่ทำงานได้แล้ว ถ้าต้อง refactor ให้ย้ายแบบรักษาพฤติกรรมเดิม
- แก้เฉพาะจุดที่เกี่ยวข้อง ไม่แตะไฟล์ที่ไม่เกี่ยว
- ห้าม pip install torch / torchvision จาก PyPI ตรงๆ บน Jetson (จะได้ตัวที่ไม่มี CUDA) ถ้า torch.cuda.is_available() เป็น False ให้ทำตามคู่มือ Ultralytics หน้า NVIDIA Jetson สำหรับ JetPack เวอร์ชันที่ตรวจได้ แล้วยืนยันว่าได้ True
- ใช้ virtualenv ที่เข้าถึง system packages ได้ (--system-site-packages) เพื่อใช้ OpenCV/TensorRT ของ JetPack
- ทุกตัวเลข threshold อยู่ใน config/rules.yaml ห้าม hardcode
- Secrets อยู่ใน .env เท่านั้น สร้าง .env.example ค่าว่าง ห้ามแต่งค่า RTSP URL, LINE token, Group ID ขึ้นมาเอง
- ห้ามพิมพ์ RTSP URL ที่มีรหัสผ่านลง log
- MODE default = shadow
- ชื่อไฟล์/ตัวแปร/ฟังก์ชันเป็นภาษาอังกฤษ คอมเมนต์ภาษาไทยได้
- ใช้ type hints + docstring สั้นๆ

## ลำดับงาน (ทำตาม Milestone ใน REQUIREMENTS.md ข้อ 10)
M1 → M2 → M3 → M4 ทำต่อเนื่องจนจบ ไม่ต้องหยุดถามระหว่าง milestone
- จบแต่ละ milestone: รัน test ที่เกี่ยวข้องให้ผ่าน แล้ว git commit ข้อความระบุ milestone และสิ่งที่ทำ
- ถ้ายังไม่มีกล้องจริงหรือ .env ยังว่าง ให้ทดสอบด้วย replay mode กับไฟล์วิดีโอตัวอย่าง (สร้าง tests/videos/README.md บอกว่าต้องเอาคลิปแบบไหนมาใส่) และเขียน unit test ด้วย keypoint สังเคราะห์ตาม REQUIREMENTS.md ข้อ 7
- ถ้าทางหลัก (เช่น GStreamer HW decode, TensorRT export) ใช้ไม่ได้ ให้ทำ fallback ตามสเปก บันทึกเหตุผลใน docs/environment.md แล้วทำต่อ ไม่หยุดรอ
- M5 (shadow 14 คืน) ทำโดยคน ให้เตรียม docs/shadow_mode_guide.md: วิธีเปิด shadow, วิธีให้พยาบาลกด label, วิธีดู CSV สรุป, เกณฑ์ผ่านก่อนเปิด live

## LINE Messaging API
- ส่งเป็นข้อความ (text) + ลิงก์ไปหน้า event บน dashboard ใน LAN
- ห้ามอัปโหลดภาพผู้ป่วยขึ้น cloud ใดๆ (on-device / PDPA)
- ทำ Alerter เป็น interface ให้เพิ่มช่องทางอื่นภายหลังได้

## เมื่อเสร็จ ส่งรายงานสั้นใน README.md ส่วนท้าย + ตอบในแชท:
1. Milestone ไหนเสร็จ ผ่าน test อะไรบ้าง
2. fps จริงต่อกล้อง และประมาณการจำนวนกล้องที่เครื่องรับได้ (ระบุว่าวัดจริงหรือประมาณ)
3. สิ่งที่คนต้องทำต่อ (checklist): ใส่ RTSP URL ใน .env, วาด zone ด้วย tools/draw_zones.py, ใส่ LINE token/Group ID, ติดตั้ง systemd service, ทดสอบหน้างานตาม docs/field_test_checklist.md
4. ปัญหาหรือข้อจำกัดที่เจอ และ fallback ที่ใช้
```
