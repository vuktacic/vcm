#!/usr/bin/env bash
# Launch a Colab SFT training job as a standalone systemd --user service outside app-t3code.slice.
# Survives T3 server restarts, cgroup teardowns, and task cancellations.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <session-name> <bundle> <config-json> [gpu=L4] [resume-ckpt-in-hf]" >&2
  exit 2
fi

SESSION="$1"
BUNDLE="$2"
CONFIG="$3"
GPU="${4:-L4}"
RESUME_CKPT="${5:-}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="$REPO_ROOT/training/colab_train_runner.py"
LOG_DIR="$REPO_ROOT/runs/sft/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${SESSION}.log"
PID_FILE="$LOG_DIR/${SESSION}.pid"
TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"
WEBHOOK_URL="${WEBHOOK_URL:-}"
UNIT_NAME="${SESSION}"

if [[ ! -r "$TOKEN_FILE" ]]; then
  echo "ERROR: HF token file not found at $TOKEN_FILE" >&2
  exit 1
fi

if systemctl --user is-active --quiet "${UNIT_NAME}.service" 2>/dev/null; then
  echo "ERROR: systemd user unit ${UNIT_NAME}.service is already active" >&2
  exit 1
fi
# Clear any previous failed/stopped transient unit with the same name.
systemctl --user reset-failed "${UNIT_NAME}.service" 2>/dev/null || true

WORKER_SCRIPT="$LOG_DIR/${SESSION}.worker.sh"
cat > "$WORKER_SCRIPT" <<'EOF'
#!/usr/bin/env bash
set -u
SESSION="$1"; BUNDLE="$2"; CONFIG="$3"; GPU="$4"; RESUME_CKPT="$5"; RUNNER="$6"; TOKEN_FILE="$7"; PID_FILE="$8"
echo "$$" > "$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT

HF_TOKEN="$(tr -d '\r\n' < "$TOKEN_FILE")"
export HF_TOKEN

echo "[detached $(date -Iseconds)] cgroup: $(cat /proc/self/cgroup)"
MAX_WAVES=120
for wave in $(seq 1 "$MAX_WAVES"); do
  WAVE_START=$(date +%s)
  echo "[detached $(date -Iseconds)] wave $wave/$MAX_WAVES: launching $SESSION ($GPU, bundle=$BUNDLE, config=$CONFIG)"
  ATTEMPT_LOG="$(mktemp)"
  ENV_ARGS=(--env "VCM_BUNDLE=$BUNDLE" --env "VCM_CONFIG=$CONFIG" --env "HF_TOKEN=$HF_TOKEN")
  if [[ -n "$RESUME_CKPT" ]]; then
    ENV_ARGS+=(--env "VCM_RESUME_CKPT=$RESUME_CKPT")
  fi

  COLAB_CLI_ASSIGN_RETRIES=1 COLAB_CLI_RETRY_BACKOFF=25 \
    colab run --gpu "$GPU" -s "$SESSION" --timeout 0 "${ENV_ARGS[@]}" "$RUNNER" \
    2>&1 | tee "$ATTEMPT_LOG"
  RC="${PIPESTATUS[0]}"

  if [[ "$RC" -eq 0 ]]; then
    rm -f "$ATTEMPT_LOG"
    echo "[detached $(date -Iseconds)] $SESSION completed cleanly (exit 0)."
    colab status || true
    colab usage || true
    if [[ -n "${WEBHOOK_URL:-}" ]]; then
      curl -fsS -X POST -H "Content-Type: application/json" \
        -d "{\"event\":\"colab_finished\",\"session\":\"$SESSION\",\"status\":\"ok\"}" \
        "$WEBHOOK_URL" || true
    fi
    exit 0
  fi

  if grep -qE "HTTP 503|temporarily unavailable|precondition failed" "$ATTEMPT_LOG"; then
    rm -f "$ATTEMPT_LOG"
    ELAPSED=$(( $(date +%s) - WAVE_START ))
    WAIT_S=$(( 300 - ELAPSED ))
    (( WAIT_S < 30 )) && WAIT_S=30
    echo "[detached $(date -Iseconds)] transient Colab allocation failure (wave $wave); checking sessions and sleeping ${WAIT_S}s for 5m cadence..."
    colab sessions || true
    sleep "$WAIT_S"
    continue
  fi

  rm -f "$ATTEMPT_LOG"
  echo "[detached $(date -Iseconds)] $SESSION failed with non-retryable exit $RC."
  colab status || true
  if [[ -n "${WEBHOOK_URL:-}" ]]; then
    curl -fsS -X POST -H "Content-Type: application/json" \
      -d "{\"event\":\"colab_finished\",\"session\":\"$SESSION\",\"status\":\"error\",\"rc\":$RC}" \
      "$WEBHOOK_URL" || true
  fi
  exit "$RC"
done
echo "[detached $(date -Iseconds)] exhausted $MAX_WAVES allocation waves."
if [[ -n "${WEBHOOK_URL:-}" ]]; then
  curl -fsS -X POST -H "Content-Type: application/json" \
    -d "{\"event\":\"colab_finished\",\"session\":\"$SESSION\",\"status\":\"exhausted\"}" \
    "$WEBHOOK_URL" || true
fi
exit 1
EOF
chmod 700 "$WORKER_SCRIPT"

if command -v systemd-run >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
  ENV_OPTS=(--setenv="PATH=$PATH" --setenv="HOME=$HOME")
  if [[ -n "$WEBHOOK_URL" ]]; then
    ENV_OPTS+=(--setenv="WEBHOOK_URL=$WEBHOOK_URL")
  fi
  systemd-run --user \
    --unit="$UNIT_NAME" \
    --description="VCM Colab training: $SESSION" \
    --working-directory="$REPO_ROOT" \
    --property="StandardOutput=append:$LOG_FILE" \
    --property="StandardError=append:$LOG_FILE" \
    "${ENV_OPTS[@]}" \
    "$WORKER_SCRIPT" "$SESSION" "$BUNDLE" "$CONFIG" "$GPU" "$RESUME_CKPT" "$RUNNER" "$TOKEN_FILE" "$PID_FILE"
  sleep 0.5
  echo "Systemd user service started (outside app-t3code.slice):"
  echo "  Unit: ${UNIT_NAME}.service"
  echo "  PID:  $(cat "$PID_FILE" 2>/dev/null || echo pending)"
  echo "  Log:  $LOG_FILE"
else
  setsid -f "$WORKER_SCRIPT" "$SESSION" "$BUNDLE" "$CONFIG" "$GPU" "$RESUME_CKPT" "$RUNNER" "$TOKEN_FILE" "$PID_FILE" \
    </dev/null >>"$LOG_FILE" 2>&1
  sleep 0.5
  echo "Detached setsid launcher started (systemd-run unavailable):"
  echo "  PID: $(cat "$PID_FILE" 2>/dev/null || echo pending)"
  echo "  Log: $LOG_FILE"
fi
