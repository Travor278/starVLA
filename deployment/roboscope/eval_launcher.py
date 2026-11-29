# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""CLI launcher for evaluating StarVLA checkpoints with RoboScope Kit.

Generates a canonical RoboScope Kit ``roboscope-policy.json`` contract outside
``--output-dir``, optionally downloads a pinned Hugging Face StarVLA run
snapshot, and invokes ``python -m roboscope_kit.runtime.benchmark``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from deployment.roboscope.profiles import (
    get_benchmark_profile,
    list_supported_benchmarks,
)
from deployment.roboscope.starvla_policy import DTYPES, INCLUDE_STATE_MODES

REPO_ROOT = Path(__file__).resolve().parents[2]


def _abspath_preserve_symlink(path: str | Path) -> str:
    """Return an absolute path without resolving symlinks (preserves venv ``bin/python``)."""
    return os.path.abspath(os.path.expanduser(str(path)))


def build_policy_command(
    *,
    policy_python: str | Path,
    dtype: str = "bfloat16",
    device: str = "cuda",
    unnorm_key: str | None = None,
    execute_horizon: int | None = None,
    include_state: str = "auto",
    cameras: Sequence[str] | None = None,
    max_batch_size: int | None = None,
    image_size: tuple[int, int] | None = None,
    negotiate_image_size: bool = False,
    use_ddim: bool = True,
    num_ddim_steps: int = 10,
    do_sample: bool = False,
    seed: int | None = None,
    load_mode: str = "auto",
    config_overrides: Sequence[str] = (),
    allow_camera_mismatch: bool = False,
) -> list[str]:
    """Assemble the Policy Server command list for ``roboscope-policy.json``."""
    cmd = [
        _abspath_preserve_symlink(policy_python),
        "-m",
        "deployment.roboscope.starvla_policy",
        "--dtype",
        dtype,
        "--device",
        device,
        "--include-state",
        include_state,
        "--num-ddim-steps",
        str(num_ddim_steps),
        "--load-mode",
        load_mode,
    ]
    if not use_ddim:
        cmd.append("--no-ddim")
    if do_sample:
        cmd.append("--do-sample")
    if unnorm_key is not None:
        cmd.extend(["--unnorm-key", unnorm_key])
    if execute_horizon is not None:
        cmd.extend(["--execute-horizon", str(execute_horizon)])
    if cameras:
        cmd.extend(["--cameras", *cameras])
    if max_batch_size is not None:
        cmd.extend(["--max-batch-size", str(max_batch_size)])
    if image_size is not None:
        cmd.extend(["--image-size", str(image_size[0]), str(image_size[1])])
    if negotiate_image_size:
        cmd.append("--negotiate-image-size")
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    for override in config_overrides:
        cmd.extend(["--config-override", override])
    if allow_camera_mismatch:
        cmd.append("--allow-camera-mismatch")
    return cmd


def build_policy_contract(
    *,
    policy_python: str | Path,
    starvla_root: str | Path = REPO_ROOT,
    benchmark_config: dict[str, Any] | None = None,
    **policy_kwargs: Any,
) -> dict[str, Any]:
    """Build a schema v2 RoboScope Kit ``roboscope-policy.json`` payload."""
    contract: dict[str, Any] = {
        "schema_version": 2,
        "command": build_policy_command(policy_python=policy_python, **policy_kwargs),
        "cwd": str(Path(starvla_root).expanduser().resolve()),
    }
    if benchmark_config:
        contract["benchmark_config"] = dict(benchmark_config)
    return contract


def write_policy_contract(contract: dict[str, Any], output_path: Path | None = None) -> Path:
    """Write ``contract`` to *output_path* or a deterministic cache path."""
    encoded = json.dumps(contract, indent=2, sort_keys=True) + "\n"
    if output_path is None:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
        output_path = cache_root / "starvla" / "roboscope-policies" / f"starvla-policy-{digest}.json"
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(encoded, encoding="utf-8")
    return output_path


def download_hf_checkpoint(
    repo_id: str,
    *,
    revision: str | None = None,
    cache_root: str | Path | None = None,
) -> Path:
    """Download a StarVLA run directory (config, stats, checkpoint weights) from Hugging Face."""
    from huggingface_hub import snapshot_download

    base = (
        Path(cache_root).expanduser().resolve()
        if cache_root is not None
        else (REPO_ROOT / "playground" / "Checkpoints" / "roboscope_hf")
    )
    safe_name = repo_id.replace("/", "__")
    if revision:
        safe_name = f"{safe_name}__{revision[:12]}"
    local_dir = base / safe_name
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=["config.yaml", "config.full.yaml", "dataset_statistics.json", "checkpoints/*"],
    )
    return local_dir


def build_benchmark_command(
    *,
    kit_python: str | Path,
    benchmark: str,
    suite: str,
    checkpoint_source: str | Path,
    benchmark_manifest: str | Path,
    policy_config: str | Path,
    output_dir: str | Path,
    quick_test: bool = False,
    episodes: int | None = None,
    concurrency: int | None = None,
    replicas: int | None = None,
    cuda_mps: bool = False,
    eval_mode: str | None = None,
    extra_kit_args: Sequence[str] = (),
) -> list[str]:
    """Assemble the ``roboscope_kit.runtime.benchmark`` command line."""
    manifest = Path(benchmark_manifest).expanduser().resolve()
    if manifest.is_dir():
        manifest = manifest / "benchmark-manifest.json"
    cmd = [
        _abspath_preserve_symlink(kit_python),
        "-m",
        "roboscope_kit.runtime.benchmark",
        "--benchmark",
        benchmark,
        "--suite",
        suite,
        "--checkpoint-source",
        _abspath_preserve_symlink(checkpoint_source),
        "--benchmark-manifest",
        str(manifest),
        "--policy-config",
        str(Path(policy_config).expanduser().resolve()),
        "--output-dir",
        str(Path(output_dir).expanduser().resolve()),
    ]
    if quick_test:
        cmd.append("--quick-test")
    if episodes is not None:
        cmd.extend(["--episodes", str(episodes)])
    if concurrency is not None:
        cmd.extend(["--concurrency", str(concurrency)])
    if replicas is not None:
        cmd.extend(["--replicas", str(replicas)])
    if cuda_mps:
        cmd.append("--cuda-mps")
    if eval_mode is not None:
        cmd.extend(["--eval-mode", eval_mode])
    cmd.extend(extra_kit_args)
    return cmd


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a StarVLA checkpoint on a RoboScope Kit benchmark.")
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=list_supported_benchmarks(),
        help="Target RoboScope Kit benchmark.",
    )
    parser.add_argument(
        "--suite",
        required=True,
        help="Benchmark suite (e.g. libero_10, demo_clean, task_D_D, arx_x5).",
    )
    ckpt_group = parser.add_mutually_exclusive_group(required=True)
    ckpt_group.add_argument(
        "--checkpoint-source",
        type=Path,
        help="Local StarVLA run directory or .pt/.safetensors checkpoint file.",
    )
    ckpt_group.add_argument(
        "--hf-repo",
        help="Hugging Face StarVLA checkpoint repo ID (e.g. StarVLA/Qwen3vl4b-OFT-RoboDojo).",
    )
    parser.add_argument("--hf-revision", default=None, help="Optional HF revision/commit hash for --hf-repo.")
    parser.add_argument("--hf-cache-dir", type=Path, default=None, help="Local directory for --hf-repo downloads.")
    parser.add_argument(
        "--benchmark-manifest",
        type=Path,
        required=True,
        help="Path to the built RoboScope Kit benchmark-manifest.json or its runtime directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New or empty output directory for RoboScope Kit results.",
    )

    # Python environments (roboscope-kit requires Python >= 3.11)
    parser.add_argument(
        "--policy-python",
        type=Path,
        default=Path(sys.executable),
        help="Python 3.11+ executable for the StarVLA policy environment (default: current Python).",
    )
    parser.add_argument(
        "--kit-python",
        type=Path,
        default=None,
        help="Python 3.11+ executable with roboscope-kit installed (default: --policy-python).",
    )
    parser.add_argument(
        "--policy-config-out",
        type=Path,
        default=None,
        help="Optional explicit path for the generated roboscope-policy.json (must stay outside --output-dir).",
    )

    # StarVLA Policy options
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unnorm-key", default=None)
    parser.add_argument("--execute-horizon", type=int, default=None)
    parser.add_argument("--include-state", choices=sorted(INCLUDE_STATE_MODES), default="auto")
    parser.add_argument("--cameras", nargs="+", default=None)
    parser.add_argument("--max-batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), default=None)
    parser.add_argument("--negotiate-image-size", action="store_true")
    parser.add_argument("--no-ddim", dest="use_ddim", action="store_false")
    parser.set_defaults(use_ddim=True)
    parser.add_argument("--num-ddim-steps", type=int, default=10)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--load-mode", choices=("auto", "fast", "standard"), default="auto")
    parser.add_argument("--config-override", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--allow-camera-mismatch", action="store_true")

    # RoboScope Kit runtime options
    parser.add_argument("--quick-test", action="store_true")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--replicas", type=int, default=None)
    parser.add_argument("--cuda-mps", action="store_true")
    parser.add_argument("--eval-mode", choices=("strict", "fast"), default=None)
    parser.add_argument(
        "--extra-kit-arg",
        action="append",
        default=[],
        help="Additional argument forwarded verbatim to roboscope_kit.runtime.benchmark.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated policy contract and benchmark command without running.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    profile = get_benchmark_profile(args.benchmark)
    if args.suite not in profile.supported_suites:
        raise SystemExit(
            f"Unsupported suite {args.suite!r} for {profile.benchmark!r}; "
            f"choose from {', '.join(profile.supported_suites)}"
        )

    if args.checkpoint_source is not None:
        checkpoint_source = args.checkpoint_source
    elif args.dry_run:
        checkpoint_source = Path(f"<hf:{args.hf_repo}>")
    else:
        checkpoint_source = download_hf_checkpoint(
            args.hf_repo,
            revision=args.hf_revision,
            cache_root=args.hf_cache_dir,
        )

    contract = build_policy_contract(
        policy_python=args.policy_python,
        starvla_root=REPO_ROOT,
        dtype=args.dtype,
        device=args.device,
        unnorm_key=args.unnorm_key,
        execute_horizon=args.execute_horizon,
        include_state=args.include_state,
        cameras=args.cameras,
        max_batch_size=args.max_batch_size,
        image_size=tuple(args.image_size) if args.image_size else None,
        negotiate_image_size=args.negotiate_image_size,
        use_ddim=args.use_ddim,
        num_ddim_steps=args.num_ddim_steps,
        do_sample=args.do_sample,
        seed=args.seed,
        load_mode=args.load_mode,
        config_overrides=args.config_override,
        allow_camera_mismatch=args.allow_camera_mismatch,
    )
    policy_config_path = write_policy_contract(contract, args.policy_config_out)
    kit_python = args.kit_python or args.policy_python
    cmd = build_benchmark_command(
        kit_python=kit_python,
        benchmark=args.benchmark,
        suite=args.suite,
        checkpoint_source=checkpoint_source,
        benchmark_manifest=args.benchmark_manifest,
        policy_config=policy_config_path,
        output_dir=args.output_dir,
        quick_test=args.quick_test,
        episodes=args.episodes,
        concurrency=args.concurrency,
        replicas=args.replicas,
        cuda_mps=args.cuda_mps,
        eval_mode=args.eval_mode,
        extra_kit_args=args.extra_kit_arg,
    )

    if args.dry_run:
        print(f"Policy contract written to: {policy_config_path}")
        print(json.dumps(contract, indent=2, sort_keys=True))
        print("Benchmark command:")
        print(" ".join(cmd))
        return 0

    completed = subprocess.run(cmd, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
