#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT=${1:-"$(dirname -- "${ROOT_DIR}")/vllm_cscc_submission.tar.gz"}

if [[ ! -s "${ROOT_DIR}/artifacts/qwen35_gemm_smoke_0.csv" ]]; then
  echo "Copy the target-generated qwen35_gemm_smoke_0.csv into artifacts/ first." >&2
  exit 2
fi

staging=$(mktemp -d)
cleanup() {
  rm -rf -- "${staging}"
}
trap cleanup EXIT
mkdir -p "${staging}/vllm_cscc"

tar -C "${ROOT_DIR}" \
  --exclude='./.git' \
  --exclude='./.agents' \
  --exclude='./.deps' \
  --exclude='./.gemini' \
  --exclude='./build' \
  --exclude='./dist' \
  --exclude='./dist_cscc' \
  --exclude='./tmp' \
  --exclude='./vllm.egg-info' \
  --exclude='./docs/cscc_optimization_audit_2026-07-11.md' \
  --exclude='./_tmp_*.docx' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.so' \
  --exclude='*.whl' \
  --exclude='*.log' \
  --exclude='*.safetensors' \
  --exclude='*.pt' \
  --exclude='*.pth' \
  -cf - . | tar -C "${staging}/vllm_cscc" -xf -

CSCC_STRICT_ARCHIVE=1 CSCC_REQUIRE_TUNABLEOP=1 \
  bash "${staging}/vllm_cscc/scripts/cscc_verify_submission.sh" \
  "${staging}/vllm_cscc"

mkdir -p "$(dirname -- "${OUTPUT}")"
tar -C "${staging}" -czf "${OUTPUT}" vllm_cscc
sha256sum "${OUTPUT}" | tee "${OUTPUT}.sha256"
echo "submission_archive=${OUTPUT}"
