#!/usr/bin/env bash
# Evaluate a StarVLA checkpoint on RoboDojo via RoboScope Kit.
#
# Required env vars:
#   BENCHMARK_MANIFEST  Path to RoboScope Kit's built RoboDojo benchmark-manifest.json
#   OUTPUT_DIR          New or empty output directory
#
# Checkpoint selection (choose one):
#   CKPT                Local StarVLA run dir or checkpoints/*.pt file
#   VARIANT             Released HF variant: oft (default) | groot | pi_v3 | vlact
#   HF_REPO             Explicit Hugging Face repo ID (overrides VARIANT)
#   HF_REVISION         Optional commit revision for HF_REPO
#
# Optional env vars:
#   SUITE               arx_x5 (default) | arx_x5_randomized
#   EXECUTE_HORIZON     Actions executed per chunk (default: 16)
#   DTYPE               bfloat16 (default) | float16 | float32
#   QUICK_TEST          Set to 1 to run RoboScope Kit --quick-test
#   EPISODES            Optional common episode prefix per task
#   CONCURRENCY         Optional RoboScope Kit --concurrency K
#   REPLICAS            Optional RoboScope Kit --replicas G
#   CUDA_MPS            Set to 1 to pass --cuda-mps
#   POLICY_PYTHON       Python executable with StarVLA + roboscope-kit (default: python)
#   KIT_PYTHON          Python executable running roboscope-kit CLI (default: POLICY_PYTHON)
#   DRY_RUN             Set to 1 to print contract and command without executing
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd -P)"

BENCHMARK_MANIFEST="${BENCHMARK_MANIFEST:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
SUITE="${SUITE:-arx_x5}"
VARIANT="${VARIANT:-oft}"
CKPT="${CKPT:-}"
HF_REPO="${HF_REPO:-}"
HF_REVISION="${HF_REVISION:-}"
HF_CACHE_DIR="${HF_CACHE_DIR:-}"
EXECUTE_HORIZON="${EXECUTE_HORIZON:-16}"
DTYPE="${DTYPE:-bfloat16}"
POLICY_PYTHON="${POLICY_PYTHON:-$(command -v python || command -v python3)}"
KIT_PYTHON="${KIT_PYTHON:-${POLICY_PYTHON}}"

if [[ -z "${BENCHMARK_MANIFEST}" || -z "${OUTPUT_DIR}" ]]; then
  cat >&2 <<'USAGE'
Usage:
  OMNI_KIT_ACCEPT_EULA=YES \
  BENCHMARK_MANIFEST=/sim/robodojo/benchmark-manifest.json \
  OUTPUT_DIR=/runs/starvla-robodojo \
  [VARIANT=oft|groot|pi_v3|vlact | CKPT=/path/to/run_dir] \
  [QUICK_TEST=1] [EPISODES=3] [CONCURRENCY=1] [REPLICAS=1] \
    bash examples/simBenchmarks/RoboDojo/eval_files/run_roboscope_eval.sh
USAGE
  exit 2
fi

cmd=(
  "${KIT_PYTHON}" -m deployment.roboscope.eval_launcher
  --benchmark robodojo
  --suite "${SUITE}"
  --benchmark-manifest "${BENCHMARK_MANIFEST}"
  --output-dir "${OUTPUT_DIR}"
  --policy-python "${POLICY_PYTHON}"
  --kit-python "${KIT_PYTHON}"
  --dtype "${DTYPE}"
  --execute-horizon "${EXECUTE_HORIZON}"
)

if [[ -n "${CKPT}" ]]; then
  cmd+=(--checkpoint-source "${CKPT}")
else
  if [[ -z "${HF_REPO}" ]]; then
    case "${VARIANT}" in
      oft)
        HF_REPO="StarVLA/Qwen3vl4b-OFT-RoboDojo"
        HF_REVISION="${HF_REVISION:-97123d6ef9f88b99801d07f3ad0720ca7c539777}"
        ;;
      groot)
        HF_REPO="StarVLA/Qwen3vl4b-GR00T-RoboDojo"
        HF_REVISION="${HF_REVISION:-82ef16c172863a2e0fd56ca333b378831b55d888}"
        ;;
      pi_v3)
        HF_REPO="StarVLA/StarVLA-Qwen3vl4b-PIv3-RoboDojo"
        HF_REVISION="${HF_REVISION:-c119685777cf17d27940b9f36fbc7a83663361e0}"
        ;;
      vlact)
        HF_REPO="StarVLA/VLAct-Qwen3VL4B-OFT-RoboDojo"
        ;;
      *)
        echo "[RoboDojo][ERROR] Unknown VARIANT=${VARIANT}; choose oft, groot, pi_v3, or vlact" >&2
        exit 2
        ;;
    esac
  fi
  cmd+=(--hf-repo "${HF_REPO}")
  if [[ -n "${HF_REVISION}" ]]; then
    cmd+=(--hf-revision "${HF_REVISION}")
  fi
  if [[ -n "${HF_CACHE_DIR}" ]]; then
    cmd+=(--hf-cache-dir "${HF_CACHE_DIR}")
  fi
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
