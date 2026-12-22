#!/usr/bin/env bash
# Launch a Colab SFT training job completely detached from T3 Code's process tree.
# Survives T3 server restarts and task cancellations. Logs to runs/sft/logs/<session>.log.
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

if [[ ! -r "$TOKEN_FILE" ]]; then
  echo "ERROR: HF token file not found at $TOKEN_FILE" >&2
  exit 1
fi

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "ERROR: session '$SESSION' launcher already running (PID $(cat "$PID_FILE"))" >&2
  exit 1
fi

# Inner loop script runs in its own session (setsid), fully decoupled from caller's process group.
setsid -f bash -c '
  set -u
  SESSION="$1"; BUNDLE="$2"; CONFIG="$3"; GPU="$4"; RESUME_CKPT="$5"; RUNNER="$6"; TOKEN_FILE="$7"; PID_FILE="$8"
  echo "$$" > "$PID_FILE"
  trap "rm -f \"$PID_FILE\"" EXIT

  HF_TOKEN="$(tr -d "\r\n" < "$TOKEN_FILE")"
  export HF_TOKEN

  MAX_WAVES=36
  for wave in $(seq 1 "$MAX_WAVES"); do
    echo "[detached $(date -Iseconds)] wave $wave/$MAX_WAVES: launching $SESSION ($GPU, bundle=$BUNDLE, config=$CONFIG)"
    ATTEMPT_LOG="$(mktemp)"
    ENV_ARGS=(--env "VCM_BUNDLE=$BUNDLE" --env "VCM_CONFIG=$CONFIG" --env "HF_TOKEN=$HF_TOKEN")
    if [[ -n "$RESUME_CKPT" ]]; then
      ENV_ARGS+=(--env "VCM_RESUME_CKPT=$RESUME_CKPT")
    fi

    COLAB_CLI_ASSIGN_RETRIES=3 COLAB_CLI_RETRY_BACKOFF=25 \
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
      echo "[detached $(date -Iseconds)] transient Colab allocation failure (wave $wave); checking sessions and sleeping 300s..."
      colab sessions || true
      sleep 300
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
  exit 1
' _ "$SESSION" "$BUNDLE" "$CONFIG" "$GPU" "$RESUME_CKPT" "$RUNNER" "$TOKEN_FILE" "$PID_FILE" \
  </dev/null >>"$LOG_FILE" 2>&1

sleep 0.5
echo "Detached launcher started:"
echo "  PID: $(cat "$PID_FILE" 2>/dev/null || echo pending)"
echo "  Log: $LOG_FILE"
