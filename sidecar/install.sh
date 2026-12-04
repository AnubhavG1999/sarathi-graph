#!/bin/zsh
# Install the sarathi-embed sidecar (macOS, launchd). See README.md "Install".
#
#   sidecar/install.sh [--model BAAI/bge-small-en-v1.5] [--download]
#
# - creates ~/.hermes/tools/sarathi-embed/{.venv,sarathi_embed,models}
# - installs the pinned requirements.lock (hash-checked) into a Python 3.12 venv made with uv
# - copies a local model cache (sidecar/models) if present; with --download it fetches the model from
#   HuggingFace instead (the only network step, one time)
# - renders the launchd plist, bootstraps it, and waits for a ping on the unix socket
set -euo pipefail

HERE="${0:A:h}"
MODEL="BAAI/bge-small-en-v1.5"
DOWNLOAD=0
while (( $# )); do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --download) DOWNLOAD=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# MODEL goes into a sed replacement and the plist XML: allow only plain HF repo ids.
if [[ ! "$MODEL" =~ '^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$' ]]; then
  echo "bad --model: expected an id like BAAI/bge-small-en-v1.5" >&2
  exit 2
fi

# Stop a running service BEFORE replacing its venv/code, so KeepAlive can't respawn it against a half-built venv.
launchctl bootout "gui/$UID/ai.sarathi.embed" 2>/dev/null || true

UV="${UV:-$HOME/.hermes/tools/uv-0.13.5-darwin-arm64/uv}"
DEST="$HOME/.hermes/tools/sarathi-embed"
RUN="$HOME/.hermes/run"
LOGS="$HOME/.hermes/logs"
PLIST="$HOME/Library/LaunchAgents/ai.sarathi.embed.plist"
SOCK="$RUN/sarathi-embed.sock"

mkdir -p "$DEST" "$LOGS"
mkdir -p -m 700 "$RUN"
chmod 700 "$RUN"

if [[ -x "$UV" ]]; then
  "$UV" venv --clear --python 3.12 "$DEST/.venv"
  "$UV" pip install --python "$DEST/.venv/bin/python" --require-hashes -r "$HERE/requirements.lock"
else
  python3.12 -m venv --clear "$DEST/.venv"
  "$DEST/.venv/bin/pip" install --require-hashes -r "$HERE/requirements.lock"
fi

rm -rf "$DEST/sarathi_embed"
cp -R "$HERE/sarathi_embed" "$DEST/sarathi_embed"
find "$DEST/sarathi_embed" -name '__pycache__' -prune -exec rm -rf {} +

if (( DOWNLOAD )); then
  "$DEST/.venv/bin/python" -I "$HERE/download_models.py" --cache-dir "$DEST/models" --model "$MODEL"
elif [[ -d "$HERE/models" ]]; then
  mkdir -p "$DEST/models"
  rsync -a "$HERE/models/" "$DEST/models/"
else
  echo "no model cache at $HERE/models; rerun with --download (one-time model download)" >&2
  exit 1
fi

sed -e "s|@HOME@|$HOME|g" -e "s|@MODEL@|$MODEL|g" "$HERE/ai.sarathi.embed.plist.template" > "$PLIST"
plutil -lint "$PLIST"
launchctl bootstrap "gui/$UID" "$PLIST"

# wait for a ping (model load + warm-up is well under a second once cached)
for i in {1..60}; do
  if "$DEST/.venv/bin/python" -I - "$SOCK" <<'EOF' 2>/dev/null; then
import json, socket, sys
s = socket.socket(socket.AF_UNIX); s.settimeout(1); s.connect(sys.argv[1])
s.sendall(b'{"op":"ping"}\n'); r = json.loads(s.makefile().readline()); print(r); sys.exit(0 if r.get("ok") else 1)
EOF
    echo "sarathi-embed is up"
    PID=$(pgrep -f "sarathi_embed/server.py" | head -1 || true)
    if [[ -n "$PID" ]]; then
      echo "network sockets (should be none):"; lsof -a -p "$PID" -i || true
    fi
    exit 0
  fi
  sleep 0.5
done
echo "sarathi-embed did not answer a ping; see $LOGS/sarathi-embed.launchd.log" >&2
exit 1
