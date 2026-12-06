#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd -- "${1:-$(dirname -- "${BASH_SOURCE[0]}")/..}" && pwd)
STRICT_ARCHIVE=${CSCC_STRICT_ARCHIVE:-0}
REQUIRE_TUNABLEOP=${CSCC_REQUIRE_TUNABLEOP:-1}

required_files=(
  build.sh
  run.sh
  scripts/cscc_build.sh
  scripts/cscc_env.sh
  scripts/cscc_serve.sh
  scripts/cscc_package.sh
  scripts/cscc_verify_submission.sh
  docs/cscc_environment_variables.md
  docs/cscc_environment_variables.docx
  docs/cscc_environment_variables.pdf
  docs/cscc_technical_report.md
  docs/cscc_technical_report.docx
  docs/cscc_technical_report.pdf
  docs/cscc_optimization_summary.csv
  SUBMISSION.md
  setup.py
  pyproject.toml
)

for path in "${required_files[@]}"; do
  if [[ ! -f "${ROOT_DIR}/${path}" ]]; then
    echo "Missing required file: ${path}" >&2
    exit 2
  fi
done

script_paths=("${ROOT_DIR}/build.sh" "${ROOT_DIR}/run.sh")
while IFS= read -r -d '' path; do
  script_paths+=("${path}")
done < <(find "${ROOT_DIR}/scripts" -maxdepth 1 -type f -name 'cscc_*.sh' -print0)
for path in "${script_paths[@]}"; do
  bash -n "${path}"
done

if [[ -n "${PYTHON_BIN:-}" ]]; then
  python_bin=${PYTHON_BIN}
elif command -v python >/dev/null 2>&1; then
  python_bin=python
elif command -v python3 >/dev/null 2>&1; then
  python_bin=python3
else
  echo "Python interpreter not found; set PYTHON_BIN explicitly." >&2
  exit 6
fi

syntax_files=(
  "${ROOT_DIR}/vllm/env_override.py"
  "${ROOT_DIR}/vllm/model_executor/models/qwen3_5.py"
  "${ROOT_DIR}/vllm/model_executor/models/qwen3_next.py"
  "${ROOT_DIR}/vllm/model_executor/layers/fla/ops/chunk_delta_h.py"
  "${ROOT_DIR}/vllm/v1/attention/backends/triton_attn.py"
  "${ROOT_DIR}/vllm/v1/attention/ops/triton_unified_attention.py"
)
"${python_bin}" - "${syntax_files[@]}" <<'PY'
from pathlib import Path
import sys

for filename in sys.argv[1:]:
    source = Path(filename).read_text(encoding="utf-8")
    compile(source, filename, "exec")
PY

mapfile -t switches < <(
  find "${ROOT_DIR}/vllm" -type f -name '*.py' -print0 \
    | xargs -0 grep -hoE 'VLLM_CSCC_[A-Z0-9_]+' \
    | sort -u
)
for switch in "${switches[@]}"; do
  if ! grep -q "${switch}" "${ROOT_DIR}/docs/cscc_environment_variables.md"; then
    echo "Undocumented custom environment variable: ${switch}" >&2
    exit 3
  fi
done

tunable_cache="${ROOT_DIR}/artifacts/qwen35_gemm_smoke_0.csv"
packaged_tunable_cache="${ROOT_DIR}/vllm/qwen35_gemm_smoke_0.csv"
if [[ "${REQUIRE_TUNABLEOP}" == "1" ]]; then
  if [[ ! -s "${tunable_cache}" || ! -s "${packaged_tunable_cache}" ]]; then
    echo "Missing target-generated TunableOp table in artifacts/ or vllm/." >&2
    exit 4
  fi
  if ! cmp -s "${tunable_cache}" "${packaged_tunable_cache}"; then
    echo "TunableOp table copies differ." >&2
    exit 4
  fi
fi

if [[ "${STRICT_ARCHIVE}" == "1" ]]; then
  forbidden=$(find "${ROOT_DIR}" -type f \( \
    -name '*.whl' -o -name '*.so' -o -name '*.pyc' -o -name '*.log' \
    -o -name '*.safetensors' -o -name '*.pt' -o -name '*.pth' \
    \) -print -quit)
  if [[ -n "${forbidden}" ]]; then
    echo "Forbidden generated/binary file in submission: ${forbidden}" >&2
    exit 5
  fi
fi

echo "documented_switches=${#switches[@]}"
echo "submission_verify=PASS"
