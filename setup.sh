#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

build_only=false
smoke=false
profile=()
for arg in "$@"; do
  case "$arg" in
    --no-start) build_only=true ;;
    --recordings) profile=(--profile recordings) ;;
    --smoke-test) profile=(--profile recordings); smoke=true ;;
    *) echo "Usage: ./setup.sh [--no-start] [--recordings] [--smoke-test]" >&2; exit 2 ;;
  esac
done

docker compose version >/dev/null
if [[ ! -f .env ]]; then
  (umask 077 && cp .env.example .env)
fi
mkdir -p data/inbox models cache/huggingface
docker compose ${profile[@]+"${profile[@]}"} build
if [[ "$build_only" == false ]]; then
  docker compose ${profile[@]+"${profile[@]}"} up -d
  if [[ "$smoke" == true ]]; then
    docker compose exec -T web ffmpeg -hide_banner -loglevel error -y -f lavfi \
      -i sine=frequency=440:duration=2 -ar 16000 -ac 1 /app/data/inbox/smoke-test.wav
  fi
  echo "Atlas is running. The default address is http://127.0.0.1:8787/voice"
fi
