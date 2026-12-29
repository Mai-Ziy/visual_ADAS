#!/usr/bin/env bash
# Run visual_ADAS on Rockchip NPU using the shared virtual environment from adassys.
# Usage:
#   ./run_npu.sh                                 # NPU + live window + loop on dashcam2.mp4
#   ./run_npu.sh --no-display --max-frames 200    # headless test
#   ./run_npu.sh --backend yolo                  # fall back to PyTorch/Ultralytics
set -e
cd "$(dirname "$0")"
VENV_DIR="${VENV_DIR:-/home/orangepi/Desktop/adassys/.venv}"
source "$VENV_DIR/bin/activate"

UID_NUM="$(id -u)"
export DISPLAY="${DISPLAY:-:0.0}"
export XAUTHORITY="${XAUTHORITY:-/home/orangepi/.Xauthority}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$UID_NUM}"
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ] && [ -S "$XDG_RUNTIME_DIR/bus" ]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
fi
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export QT_ACCESSIBILITY=0
export NO_AT_BRIDGE=1
export RKNN_RUNTIME_LIB="${RKNN_RUNTIME_LIB:-/home/orangepi/.local/lib/rknn/librknnrt.so}"

has_source=0
for a in "$@"; do
  if [ "$a" = "--source" ]; then has_source=1; fi
done
if [ "$has_source" -eq 0 ]; then
  set -- --source dashcam2.mp4 "$@"
fi
if [ "$#" -eq 1 ]; then
  # only the default --source dashcam2.mp4 pair -> apply demo defaults
  set -- "$@" --backend rknn --loop --yolo-interval 2
fi
exec python -u main.py "$@"
