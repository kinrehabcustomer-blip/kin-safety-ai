#!/usr/bin/env bash
# ตรวจสภาพแวดล้อม Jetson แล้วเขียนผลต่อท้าย docs/environment.md
#   bash tools/check_env.sh            (ใช้ python ของ .venv ถ้ามี)
set -u
cd "$(dirname "$0")/.."
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
OUT=docs/environment.md

run() {  # run "<title>" <cmd...>
  local title="$1"; shift
  echo "### $title"
  echo '```'
  echo "\$ $*"
  "$@" 2>&1 | head -40
  echo '```'
  echo
}

{
  echo
  echo "## ผลตรวจบน $(hostname) — $(date '+%Y-%m-%d %H:%M:%S')"
  echo
  run "JetPack / L4T" cat /etc/nv_tegra_release
  run "dpkg nvidia-jetpack" bash -c "dpkg-query --show nvidia-jetpack 2>/dev/null || apt-cache show nvidia-jetpack 2>/dev/null | grep -m1 Version"
  run "Python" "$PY" --version
  run "torch + CUDA" "$PY" -c "import torch; print(torch.__version__, 'cuda=', torch.cuda.is_available())"
  run "ultralytics" "$PY" -c "import ultralytics; print(ultralytics.__version__)"
  run "tensorrt" "$PY" -c "import tensorrt; print(tensorrt.__version__)"
  run "OpenCV + GStreamer" "$PY" -c "import cv2; print(cv2.__version__, cv2.__file__); print('\n'.join(l for l in cv2.getBuildInformation().splitlines() if 'GStreamer' in l or 'FFMPEG' in l or 'CUDA' in l))"
  run "nvv4l2decoder" bash -c "gst-inspect-1.0 nvv4l2decoder | head -15"
  run "fastapi / uvicorn" "$PY" -c "import fastapi, uvicorn; print(fastapi.__version__, uvicorn.__version__)"
  run "Disk" df -h /
  run "Memory" free -h
  run "tegrastats (1 บรรทัด)" timeout 3 tegrastats --interval 1000
  run "Timezone" timedatectl show -p Timezone --value
} >> "$OUT"

echo "เขียนผลต่อท้าย $OUT แล้ว"
tail -n 80 "$OUT"
