#!/usr/bin/env bash
set -euo pipefail

REPO="Franz-kingstein/AstroVQA-"
TAG="v0.1.0"
ASSET="dataset-v1.tar.gz"
SHA="dataset-v1.sha256"

mkdir -p dataset

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required" >&2
  exit 1
fi

URL_BASE="https://github.com/${REPO}/releases/download/${TAG}"

echo "Downloading ${ASSET}..."
curl -L -o "${ASSET}" "${URL_BASE}/${ASSET}"

if curl -f -L -o "${SHA}" "${URL_BASE}/${SHA}"; then
  echo "Verifying checksum..."
  sha256sum -c "${SHA}"
else
  echo "Checksum not found; skipping verification."
fi

echo "Extracting dataset..."
tar -xzf "${ASSET}" -C .

echo "Done. Dataset is available under ./dataset"
