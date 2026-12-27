#!/usr/bin/env bash
# Does the image work? Demo and API, under the hosting memory limit, as a non-root user.
# Usage: scripts/smoke_container.sh IMAGE. Needs docker, curl and python3 (standard library only).
set -euo pipefail
image="$1"
tmp="$(mktemp -d)"
ids=()
cleanup() {
  if ((${#ids[@]})); then docker rm -f "${ids[@]}" >/dev/null; fi
  rm -rf "$tmp"
}
trap cleanup EXIT

# A small green PNG, written without any image library.
python3 - "$tmp/leaf.png" <<'PY'
import struct, sys, zlib
def chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
rows = b"".join(b"\0" + bytes((40, 120, 30)) * 64 for _ in range(64))
open(sys.argv[1], "wb").write(
    b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
PY

start() {  # start NAME [COMMAND...]: sets $url once /health answers; PORT differs from the default
  local id
  id="$(docker run -d --memory=512m --memory-swap=512m --read-only --tmpfs /tmp \
    --cap-drop=ALL --security-opt=no-new-privileges -e PORT=8099 -p 127.0.0.1::8099 "$image" "${@:2}")"
  ids+=("$id")
  url="http://$(docker port "$id" 8099 | head -1)"
  for _ in $(seq 60); do
    if curl -sf "$url/health"; then echo "  <- $1 is up"; return; fi
    sleep 1
  done
  docker logs "$id"
  echo "$1 did not start"; exit 1
}

test "$(docker run --rm "$image" id -u)" != 0 || { echo "runs as root"; exit 1; }
if docker run --rm "$image" python -c "import torch" 2>/dev/null; then echo "torch found"; exit 1; fi

start demo
curl -sf "$url/" | grep -q LeafScan
path="$(curl -sf -F "files=@$tmp/leaf.png" "$url/gradio_api/upload" | python3 -c 'import json,sys; print(json.load(sys.stdin)[0])')"
event="$(curl -sf -H 'Content-Type: application/json' \
  -d "{\"data\":[{\"path\":\"$path\",\"meta\":{\"_type\":\"gradio.FileData\"}}]}" \
  "$url/gradio_api/call/analyze" | python3 -c 'import json,sys; print(json.load(sys.stdin)["event_id"])')"
curl -sfN --max-time 60 "$url/gradio_api/call/analyze/$event" > "$tmp/result"
grep -q "event: complete" "$tmp/result" || { cat "$tmp/result"; exit 1; }

start api python -m app.api
curl -sf -F "file=@$tmp/leaf.png;type=image/png" "$url/predict" | grep -q '"predictions"'
code="$(curl -s -o /dev/null -w '%{http_code}' -F "file=@$0;type=image/png" "$url/predict")"
test "$code" = 422 || { echo "a text file gave HTTP $code, expected 422"; exit 1; }
echo "smoke test passed: $image"
