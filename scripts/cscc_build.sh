#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DIST_DIR=${CSCC_DIST_DIR:-"${ROOT_DIR}/dist_cscc"}
MAX_JOBS=${MAX_JOBS:-8}
CSCC_INSTALL_WHEEL=${CSCC_INSTALL_WHEEL:-1}

case "${DIST_DIR}" in
  "${ROOT_DIR}"/*) ;;
  *)
    echo "CSCC_DIST_DIR must be inside ${ROOT_DIR}: ${DIST_DIR}" >&2
    exit 2
    ;;
esac

cd "${ROOT_DIR}"
export VLLM_TARGET_DEVICE=${VLLM_TARGET_DEVICE:-rocm}
export MAX_JOBS

python - <<'PY'
import sys
import torch

print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"hip={torch.version.hip}")
if torch.version.hip is None:
    raise SystemExit("ROCm/HIP PyTorch is required for the target build")
PY

command -v cmake >/dev/null
command -v ninja >/dev/null

rm -rf -- "${ROOT_DIR}/build" "${DIST_DIR}"
mkdir -p "${DIST_DIR}"

if python -c "import build" >/dev/null 2>&1; then
  python -m build --wheel --no-isolation --outdir "${DIST_DIR}"
else
  python setup.py bdist_wheel --dist-dir "${DIST_DIR}"
fi

mapfile -t wheels < <(find "${DIST_DIR}" -maxdepth 1 -type f -name 'vllm-*.whl' -print)
if [[ ${#wheels[@]} -ne 1 ]]; then
  echo "Expected exactly one vLLM wheel, found ${#wheels[@]}" >&2
  exit 3
fi

wheel=${wheels[0]}
python -m zipfile -t "${wheel}"
sha256sum "${wheel}" | tee "${wheel}.sha256"

if [[ "${CSCC_INSTALL_WHEEL}" == "1" ]]; then
  python -m pip install --force-reinstall --no-deps "${wheel}"
fi

echo "build_status=PASS"
echo "wheel=${wheel}"
