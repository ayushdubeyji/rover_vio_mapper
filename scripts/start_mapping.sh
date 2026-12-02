#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ROVER_PROFILE="2wd"
WIRELESS_ADB=0
HTTP_PORT="8443"
HTTPS_PORT="8444"
TOF_SOURCE="sim"
ADB_SERIAL=""
BIND_HOST="0.0.0.0"
LAUNCH_CHROME=1
USE_ADB=1

usage() {
  cat <<'EOF'
Usage: start_mapping.sh [OPTIONS]

Launch the Rover VIO + ToF Mapping server with ADB reverse tunneling and Chrome ARCore.

Options:
  --rover <2wd|mecanum>     Rover kinematics/extrinsics profile (default: 2wd)
  --wireless-adb            Switch USB-connected phone to Wireless ADB (tcpip 5555)
  --port <port>             Primary HTTP/WS server & adb reverse port (default: 8443)
  --https-port <port>       Optional HTTPS port to reverse-tunnel (default: 8444)
  --tof-source <source>     ToF ingestor source, e.g. sim, udp:14551, serial:COM5 (default: sim)
  --serial <adb_serial>     Explicit ADB device serial
  --host <bind_host>        Uvicorn bind host (default: 0.0.0.0)
  --no-chrome               Do not auto-launch Chrome on Android
  --no-adb                  Skip ADB tunnel / stayon / Chrome automation
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rover)
      [[ $# -ge 2 ]] || { echo "Error: --rover requires an argument" >&2; exit 2; }
      ROVER_PROFILE="$2"
      shift 2
      ;;
    --wireless-adb)
      WIRELESS_ADB=1
      shift
      ;;
    --port)
      [[ $# -ge 2 ]] || { echo "Error: --port requires an argument" >&2; exit 2; }
      HTTP_PORT="$2"
      shift 2
      ;;
    --https-port)
      [[ $# -ge 2 ]] || { echo "Error: --https-port requires an argument" >&2; exit 2; }
      HTTPS_PORT="$2"
      shift 2
      ;;
    --tof-source)
      [[ $# -ge 2 ]] || { echo "Error: --tof-source requires an argument" >&2; exit 2; }
      TOF_SOURCE="$2"
      shift 2
      ;;
    --serial)
      [[ $# -ge 2 ]] || { echo "Error: --serial requires an argument" >&2; exit 2; }
      ADB_SERIAL="$2"
      shift 2
      ;;
    --host)
      [[ $# -ge 2 ]] || { echo "Error: --host requires an argument" >&2; exit 2; }
      BIND_HOST="$2"
      shift 2
      ;;
    --no-chrome)
      LAUNCH_CHROME=0
      shift
      ;;
    --no-adb)
      USE_ADB=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$ROVER_PROFILE" in
  2wd|mecanum) ;;
  *)
    echo "Error: --rover must be '2wd' or 'mecanum' (got '${ROVER_PROFILE}')" >&2
    exit 2
    ;;
esac

if command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  echo "Error: python/python3 not found on PATH" >&2
  exit 1
fi

UVICORN_PID=""
STAYON_ACTIVE=0
ACTIVE_SERIAL="$ADB_SERIAL"

cleanup() {
  local exit_code=$?
  if [[ -n "$UVICORN_PID" ]] && kill -0 "$UVICORN_PID" 2>/dev/null; then
    kill "$UVICORN_PID" 2>/dev/null || true
    wait "$UVICORN_PID" 2>/dev/null || true
  fi
  if [[ "$USE_ADB" -eq 1 && "$STAYON_ACTIVE" -eq 1 ]]; then
    local stayoff_cmd=("$PYTHON_BIN" -m adb_tools.adb_manager)
    if [[ -n "$ACTIVE_SERIAL" ]]; then
      stayoff_cmd+=(--serial "$ACTIVE_SERIAL")
    fi
    stayoff_cmd+=(stayon off)
    "${stayoff_cmd[@]}" >/dev/null 2>&1 || true
    echo "[start_mapping] Restored device screen stayon=false"
  fi
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

cd "$REPO_ROOT"

export ROVER_PROFILE
export ROVER_HTTP_PORT="$HTTP_PORT"
export ROVER_HTTPS_PORT="$HTTPS_PORT"
export ROVER_TOF_SOURCE="$TOF_SOURCE"

ADB_READY=0
if [[ "$USE_ADB" -eq 1 ]]; then
  prep_args=("$PYTHON_BIN" -m adb_tools.adb_manager)
  if [[ -n "$ADB_SERIAL" ]]; then
    prep_args+=(--serial "$ADB_SERIAL")
  fi
  prep_args+=(--json prepare --port "$HTTP_PORT" --https-port "$HTTPS_PORT" --no-launch)
  if [[ "$WIRELESS_ADB" -eq 1 ]]; then
    prep_args+=(--wireless)
  fi

  if PREP_OUT="$("${prep_args[@]}" 2>&1)"; then
    ADB_READY=1
    STAYON_ACTIVE=1
    PARSED_SERIAL="$("$PYTHON_BIN" -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("serial") or "")' "$PREP_OUT" 2>/dev/null || true)"
    if [[ -n "$PARSED_SERIAL" ]]; then
      ACTIVE_SERIAL="$PARSED_SERIAL"
    fi
    echo "[start_mapping] ADB prepared on serial='${ACTIVE_SERIAL}' (reverse tcp:${HTTP_PORT}, tcp:${HTTPS_PORT})"
  else
    echo "[start_mapping] Warning: ADB setup skipped/failed: ${PREP_OUT}" >&2
  fi
fi

echo "[start_mapping] Starting uvicorn server.app:app (rover=${ROVER_PROFILE}, port=${HTTP_PORT}, tof=${TOF_SOURCE})"
"$PYTHON_BIN" -m uvicorn server.app:app --host "$BIND_HOST" --port "$HTTP_PORT" &
UVICORN_PID=$!

# Wait briefly for server socket before launching mobile Chrome
for _ in $(seq 1 25); do
  if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
    echo "[start_mapping] Error: uvicorn exited early" >&2
    exit 1
  fi
  if "$PYTHON_BIN" -c "import socket; s=socket.create_connection(('127.0.0.1', int('${HTTP_PORT}')), 0.25); s.close()" 2>/dev/null; then
    break
  fi
  sleep 0.2
done

if [[ "$USE_ADB" -eq 1 && "$ADB_READY" -eq 1 && "$LAUNCH_CHROME" -eq 1 ]]; then
  launch_cmd=("$PYTHON_BIN" -m adb_tools.adb_manager)
  if [[ -n "$ACTIVE_SERIAL" ]]; then
    launch_cmd+=(--serial "$ACTIVE_SERIAL")
  fi
  launch_cmd+=(launch --url "http://localhost:${HTTP_PORT}/arcore")
  "${launch_cmd[@]}" || echo "[start_mapping] Warning: Failed to launch Chrome automatically" >&2
fi

wait "$UVICORN_PID"
