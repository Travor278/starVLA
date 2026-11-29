#!/usr/bin/env bash
# Evaluate a StarVLA checkpoint on LIBERO via RoboScope Kit (requires Python 3.11+).
#
# Required env vars:
#   BENCHMARK_MANIFEST  Path to RoboScope Kit's built LIBERO benchmark-manifest.json
#   OUTPUT_DIR          New or empty output directory
#
# Checkpoint selection (choose one):
#   CKPT                Local StarVLA run dir or checkpoints/*.pt file
#   HF_REPO             Hugging Face repo ID (default: StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1)
#   HF_REVISION         Optional commit revision for HF_REPO
#
# Optional env vars:
#   SUITE               libero_10 (default) | libero_spatial | libero_object | libero_goal
#   DTYPE               bfloat16 (default) | float16 | float32
#   QUICK_TEST          Set to 1 to run RoboScope Kit --quick-test
#   EPISODES            Optional common episode prefix per task
#   CONCURRENCY         Optional RoboScope Kit --concurrency K
#   REPLICAS            Optional RoboScope Kit --replicas G
#   CUDA_MPS            Set to 1 to pass --cuda-mps
#   POLICY_PYTHON       Python 3.11+ executable with StarVLA + roboscope-kit (default: python)
#   KIT_PYTHON          Python 3.11+ executable running roboscope-kit CLI (default: POLICY_PYTHON)
#   DRY_RUN             Set to 1 to print contract and command without executing
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd -P)"

BENCHMARK_MANIFEST="${BENCHMARK_MANIFEST:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
SUITE="${SUITE:-libero_10}"
CKPT="${CKPT:-}"
HF_REPO="${HF_REPO:-StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1}"
HF_REVISION="${HF_REVISION:-a60fff4173dc3732796df370a15a9a2db7bd7e5e}"
HF_CACHE_DIR="${HF_CACHE_DIR:-}"
DTYPE="${DTYPE:-bfloat16}"
POLICY_PYTHON="${POLICY_PYTHON:-$(command -v python || command -v python3)}"
KIT_PYTHON="${KIT_PYTHON:-${POLICY_PYTHON}}"

if [[ -z "${BENCHMARK_MANIFEST}" || -z "${OUTPUT_DIR}" ]]; then
  cat >&2 <<'USAGE'
Usage:
  BENCHMARK_MANIFEST=/sim/libero/benchmark-manifest.json \
  OUTPUT_DIR=/runs/starvla-libero \
  [SUITE=libero_10|libero_spatial|libero_object|libero_goal] \
  [CKPT=/path/to/run_dir | HF_REPO=StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1] \
  [QUICK_TEST=1] [CONCURRENCY=12] [REPLICAS=3] [CUDA_MPS=1] \
    bash examples/simBenchmarks/LIBERO/eval_files/run_roboscope_eval.sh
USAGE
  exit 2
fi

cmd=(
  "${KIT_PYTHON}" -m deployment.roboscope.eval_launcher
  --benchmark libero
  --suite "${SUITE}"
  --benchmark-manifest "${BENCHMARK_MANIFEST}"
  --output-dir "${OUTPUT_DIR}"
  --policy-python "${POLICY_PYTHON}"
  --kit-python "${KIT_PYTHON}"
  --dtype "${DTYPE}"
)

if [[ -n "${CKPT}" ]]; then
  cmd+=(--checkpoint-source "${CKPT}")
else
  cmd+=(--hf-repo "${HF_REPO}")
  [[ -n "${HF_REVISION}" ]] && cmd+=(--hf-revision "${HF_REVISION}")
  [[ -n "${HF_CACHE_DIR}" ]] && cmd+=(--hf-cache-dir "${HF_CACHE_DIR}")
fi

[[ "${QUICK_TEST:-0}" == "1" ]] && cmd+=(--quick-test)
[[ -n "${EPISODES:-}" ]] && cmd+=(--episodes "${EPISODES}")
[[ -n "${CONCURRENCY:-}" ]] && cmd+=(--concurrency "${CONCURRENCY}")
[[ -n "${REPLICAS:-}" ]] && cmd+=(--replicas "${REPLICAS}")
[[ "${CUDA_MPS:-0}" == "1" ]] && cmd+=(--cuda-mps)
[[ -n "${SEED:-}" ]] && cmd+=(--seed "${SEED}")
[[ "${DRY_RUN:-0}" == "1" ]] && cmd+=(--dry-run)

cd "${REPO_ROOT}"
exec "${cmd[@]}" "$@"
