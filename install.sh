#!/usr/bin/env bash
#
# install.sh — download and install the latest macOS release of skydive-redirect.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/vcruz305/skydive-redirect/main/install.sh | bash
#   VERSION=v0.1.0 bash install.sh
#
set -euo pipefail

REPO="vcruz305/skydive-redirect"
BINARY="skydive-redirect"
INSTALL_DIR="${INSTALL_DIR:-/usr/local/bin}"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: ${BINARY} targets macOS (Darwin); detected $(uname -s)." >&2
    exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
    arm64|aarch64) GOARCH="arm64" ;;
    x86_64)        GOARCH="amd64" ;;
    *)
        echo "error: unsupported macOS architecture: ${ARCH}" >&2
        exit 1
        ;;
esac

if [[ -z "${VERSION:-}" ]]; then
    VERSION="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
        | sed -nE 's/.*"tag_name"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/p' | head -n 1)"
fi
if [[ -z "${VERSION:-}" ]]; then
    echo "error: could not determine latest release version for ${REPO}" >&2
    exit 1
fi

TARBALL="${BINARY}_${VERSION}_darwin_${GOARCH}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "${TMPDIR_WORK}"' EXIT

echo "Downloading ${BINARY} ${VERSION} (darwin/${GOARCH})..."
curl -fsSL "${BASE_URL}/${TARBALL}" -o "${TMPDIR_WORK}/${TARBALL}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMPDIR_WORK}/SHA256SUMS.txt"

echo "Verifying SHA-256 checksum..."
EXPECTED="$(awk -v f="${TARBALL}" '$2 == f || $2 == "*"f {print $1}' "${TMPDIR_WORK}/SHA256SUMS.txt")"
if [[ -z "${EXPECTED}" ]]; then
    echo "error: ${TARBALL} not listed in SHA256SUMS.txt" >&2
    exit 1
fi
ACTUAL="$(shasum -a 256 "${TMPDIR_WORK}/${TARBALL}" | awk '{print $1}')"
if [[ "${EXPECTED}" != "${ACTUAL}" ]]; then
    echo "error: checksum mismatch for ${TARBALL}" >&2
    echo "  expected: ${EXPECTED}" >&2
    echo "  actual  : ${ACTUAL}" >&2
    exit 1
fi

tar -C "${TMPDIR_WORK}" -xzf "${TMPDIR_WORK}/${TARBALL}"
BIN_PATH="${TMPDIR_WORK}/${BINARY}-darwin-${GOARCH}"
if [[ ! -x "${BIN_PATH}" ]]; then
    BIN_PATH="${TMPDIR_WORK}/${BINARY}"
fi

if [[ -w "${INSTALL_DIR}" ]]; then
    install -m 0755 "${BIN_PATH}" "${INSTALL_DIR}/${BINARY}"
else
    echo "Installing to ${INSTALL_DIR}/${BINARY} (requires sudo)..."
    sudo install -d "${INSTALL_DIR}"
    sudo install -m 0755 "${BIN_PATH}" "${INSTALL_DIR}/${BINARY}"
fi

echo ""
echo "Installed: $("${INSTALL_DIR}/${BINARY}" version)"
echo ""
echo "Next steps:"
echo "  1. brew install ffmpeg                     # required for H.264 -> JPEG frame decoding"
echo "  2. sudo ${BINARY} enable                   # trust local CA + configure /etc/hosts"
echo "  3. sudo ${BINARY} run --openai-base-url http://127.0.0.1:8890/v1"
echo "  4. sudo ${BINARY} disable                  # cleanly revert everything anytime"
