#!/usr/bin/env bash
# ติดตั้ง systemd service: เริ่มเองตอนเปิดเครื่อง + restart อัตโนมัติเมื่อ crash/ค้าง
#   sudo bash deploy/install.sh
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="${SUDO_USER:-$USER}"

if [ ! -x "$DIR/.venv/bin/python" ]; then
  echo "ไม่พบ $DIR/.venv — สร้าง venv ตาม README ก่อน" >&2
  exit 1
fi
if [ ! -f "$DIR/.env" ]; then
  echo "ไม่พบ $DIR/.env — cp .env.example .env แล้วใส่ค่าก่อน" >&2
  exit 1
fi
chmod 600 "$DIR/.env"

sed -e "s|__DIR__|$DIR|g" -e "s|__USER__|$USER_NAME|g" "$DIR/deploy/yamratri.service" \
  > /etc/systemd/system/yamratri.service
systemctl daemon-reload
systemctl enable yamratri
systemctl restart yamratri
echo "ติดตั้งแล้ว · ดูสถานะ: systemctl status yamratri · ดู log: journalctl -u yamratri -f  หรือ  tail -f $DIR/logs/yamratri.log"
