#!/usr/bin/env bash
# Wrapper around `sudo skydive-redirect disable`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN=""
for candidate in "$REPO_ROOT/skydive-redirect" "$(command -v skydive-redirect 2>/dev/null || true)"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
        BIN="$candidate"
        break
    fi
done

if [[ -z "$BIN" ]]; then
    echo "error: skydive-redirect binary not found (run 'make build' first)" >&2
    exit 1
fi

exec "$BIN" disable "$@"
