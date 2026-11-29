# StarVLA × RoboScope Kit Evaluation (Optional)

`deployment/roboscope/` integrates [RoboScope Kit](https://github.com/MINT-SJTU/RoboScope-Kit) into StarVLA as an optional evaluation backend for benchmarks with measured RoboScope Kit performance evaluations: **LIBERO**, **RoboTwin**, **CALVIN**, and **RoboDojo**.

Existing WebSocket policy servers and official benchmark scripts remain completely unchanged.

## Why RoboScope Kit

- **Measured evaluation speedups**: worker/replica pooling, autotuning, CUDA MPS, and crash recovery accelerate multi-episode evaluation while keeping each benchmark's native simulator and scoring unchanged.
- **Single train/eval normalization contract**: state normalization (`PolicyNormProcessor.apply_state`) and action un-normalization (`PolicyNormProcessor.unapply_actions`) reuse the checkpoint's training-time `ComposedModalityTransform`.
- **Explicit horizon separation**: supports models whose predicted `action_horizon` (e.g. 50 on RoboDojo) differs from the executed chunk length (`execute_horizon`, e.g. 16 on RoboDojo).
- **Optional dependency**: `roboscope-kit` is not required by base StarVLA and is only imported when invoking the RoboScope Policy server or launcher.

## Measured Performance & Reference Parity

The table below summarizes published RoboScope Kit evaluation speedups and accuracy parity on the four benchmarks included here (from the [RoboScope Kit technical report v2](https://arxiv.org/abs/2611.03850v2), [`docs/results.md`](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/docs/results.md), and [`CALVIN_EVALUATION_PROTOCOL.md`](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/CALVIN_EVALUATION_PROTOCOL.md)):

| Benchmark | Suite / Workload | Model / Reference | Speedup | Accuracy Parity |
| --- | --- | --- | ---: | --- |
| `libero` | `libero_10` (500 ep., 1× RTX 4090) | `StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1` | **6.16×** vs. official StarVLA (`8.1 min` vs. `49.8 min`, `K16/G4` + MPS) | `89.9%` vs. `90.2%` official |
| `robotwin` | `demo_clean` (500 ep. 1× 4090 / 5,000 ep. 4× PRO 5000) | `StarVLA/Qwen3-VL-OFT-Robotwin2` | **13.2×** (1-GPU: `31.9 min` vs. `7.0 h`) / **15.8×** (4-GPU: `66.4 min` vs. `17.5 h`) | `232/500` & `2,313/5,000` exact match |
| `calvin` | `task_D_D` (1,000 sequences) | `StarVLA-QwenGR00T` (`task_D_D`, batched vs. unbatched) | **2.825×** end-to-end (`2.840×` throughput with batching) | Verified against native CALVIN evaluator |
| `robodojo` | `arx_x5` (126 ep. speedup; 4×50 StarVLA eval) | `Simate_beta` (126 ep.) / `StarVLA/Qwen3vl4b-OFT-RoboDojo` (200 ep.) | **1.51×** vs. official (`4.4 h` vs. `6.6 h`, `K2/G1` on 1× 4090) | StarVLA 4×50 mean `25.50%` (score `37.68`) vs. official `29.00%` (`41.03`) |

> Note: Reference figures above were measured using RoboScope Kit's StarVLA examples (`MINT-SJTU/RoboScope-Kit/examples/starvla/`). Additional benchmarks without cross-system performance evaluations are intentionally excluded from this package until measured.

## Supported Benchmarks

| Benchmark | Suites | Cameras | Resize | State | Action representation | Default `execute_horizon` | Helper script |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `libero` | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` | `images.primary`, `images.wrist` | PIL bilinear | `state.proprioception` (when `include_state: true`) | `libero.delta-eef-v1` (7D + gripper threshold) | checkpoint `action_horizon` | [`examples/simBenchmarks/LIBERO/eval_files/run_roboscope_eval.sh`](../../examples/simBenchmarks/LIBERO/eval_files/run_roboscope_eval.sh) |
| `robotwin` | `demo_clean`, `demo_randomized` | `images.head`, `images.left_wrist`, `images.right_wrist` | OpenCV `INTER_AREA` | omitted (matches `model2robotwin_interface.py`) | `robotwin.qpos-v1` (14D) | checkpoint `action_horizon` | [`examples/simBenchmarks/Robotwin/eval_files/run_roboscope_eval.sh`](../../examples/simBenchmarks/Robotwin/eval_files/run_roboscope_eval.sh) |
| `calvin` | `task_D_D` | `images.static`, `images.gripper` | `resize_with_pad` | `state.proprioception` (when `include_state: true`) | `calvin.relative-v1` (7D + gripper threshold) | checkpoint `action_horizon` | [`examples/simBenchmarks/calvin/eval_files/run_roboscope_eval.sh`](../../examples/simBenchmarks/calvin/eval_files/run_roboscope_eval.sh) |
| `robodojo` | `arx_x5`, `arx_x5_randomized` | `images.head`, `images.left_wrist`, `images.right_wrist` | OpenCV `INTER_AREA` | `state.joints` (14D, `q99`, when `include_state: true`) | `robodojo.x5-joint-v1` (14D) | 16 | [`examples/simBenchmarks/RoboDojo/eval_files/run_roboscope_eval.sh`](../../examples/simBenchmarks/RoboDojo/eval_files/run_roboscope_eval.sh) |

## Setup

> **Python version & pre-release note:** Base StarVLA supports Python `>= 3.10`, whereas `roboscope-kit` requires **Python >= 3.11** and is currently published as a `0.8.0b*` beta release on PyPI. Install the optional `roboscope` extra inside a **Python 3.11+** environment (passing `--pre` if needed):

```bash
# 1. Inside a Python 3.11+ StarVLA environment:
pip install --pre -e ".[roboscope]"
# or: pip install --pre "roboscope-kit>=0.8.0b97"

# 2. Build the target simulator runtime once using RoboScope Kit:
bash /path/to/RoboScope-Kit/benchmarks/<benchmark>/build-runtime.sh /sim/<benchmark>
```

## Usage

Run from the StarVLA repository root via the per-benchmark helper scripts or directly through `python -m deployment.roboscope.eval_launcher`:

### LIBERO

```bash
BENCHMARK_MANIFEST=/sim/libero/benchmark-manifest.json \
OUTPUT_DIR=/runs/starvla-libero-quick \
SUITE=libero_10 QUICK_TEST=1 \
  bash examples/simBenchmarks/LIBERO/eval_files/run_roboscope_eval.sh
```

### RoboTwin

```bash
BENCHMARK_MANIFEST=/sim/robotwin/benchmark-manifest.json \
OUTPUT_DIR=/runs/starvla-robotwin-quick \
SUITE=demo_clean QUICK_TEST=1 \
  bash examples/simBenchmarks/Robotwin/eval_files/run_roboscope_eval.sh
```

### CALVIN

```bash
BENCHMARK_MANIFEST=/sim/calvin/benchmark-manifest.json \
OUTPUT_DIR=/runs/starvla-calvin-quick \
SUITE=task_D_D QUICK_TEST=1 \
  bash examples/simBenchmarks/calvin/eval_files/run_roboscope_eval.sh
```

### RoboDojo

```bash
OMNI_KIT_ACCEPT_EULA=YES \
BENCHMARK_MANIFEST=/sim/robodojo/benchmark-manifest.json \
OUTPUT_DIR=/runs/starvla-robodojo-quick \
VARIANT=oft QUICK_TEST=1 \
  bash examples/simBenchmarks/RoboDojo/eval_files/run_roboscope_eval.sh
```

Set `CKPT=/path/to/run_dir` to evaluate a local training run instead of a released Hugging Face checkpoint, remove `QUICK_TEST=1` for full evaluation, and optionally pass `CONCURRENCY`, `REPLICAS`, `CUDA_MPS=1`, or `DRY_RUN=1`.
