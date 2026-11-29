# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Unified RoboScope Kit ``Policy`` adapter for StarVLA checkpoints.

Serves any StarVLA framework (``QwenOFT``, ``QwenGR00T``, ``QwenPI_v3``,
``VLAct``, etc.) inside a RoboScope Kit evaluation runtime. Both state
normalization (``PolicyNormProcessor.apply_state``) and action
un-normalization (``PolicyNormProcessor.unapply_actions``) reuse the exact
training-time ``ComposedModalityTransform``, eliminating client/server drift.

Typical invocation via a RoboScope Kit ``roboscope-policy.json`` contract::

    {
      "schema_version": 2,
      "command": [
        "/path/to/starvla-py311/bin/python",
        "-m", "deployment.roboscope.starvla_policy",
        "--dtype", "bfloat16"
      ],
      "cwd": "/path/to/starVLA"
    }
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from deployment.roboscope.profiles import (
    ActionTransformSpec,
    BenchmarkProfile,
    get_benchmark_profile,
)

logger = logging.getLogger(__name__)

DTYPES = frozenset({"bfloat16", "float16", "float32"})
INCLUDE_STATE_MODES = frozenset({"auto", "true", "false"})
MIN_ROBOSCOPE_PYTHON = (3, 11)


@dataclass(frozen=True)
class StarVLAPolicyOptions:
    """Runtime options for :class:`StarVLARoboScopePolicy`."""

    dtype: str = "bfloat16"
    device: str = "cuda"
    unnorm_key: str | None = None
    execute_horizon: int | None = None
    include_state: str = "auto"
    cameras: tuple[str, ...] | None = None
    max_batch_size: int | None = None
    image_size: tuple[int, int] | None = None
    negotiate_image_size: bool = False
    use_ddim: bool = True
    num_ddim_steps: int = 10
    do_sample: bool = False
    seed: int | None = None
    load_mode: str = "auto"
    config_overrides: tuple[str, ...] = ()
    allow_camera_mismatch: bool = False

    def __post_init__(self) -> None:
        if self.dtype not in DTYPES:
            raise ValueError(f"Unsupported dtype {self.dtype!r}; choose from {sorted(DTYPES)}")
        if self.include_state not in INCLUDE_STATE_MODES:
            raise ValueError(
                f"Unsupported include_state {self.include_state!r}; choose from {sorted(INCLUDE_STATE_MODES)}"
            )
        if self.execute_horizon is not None and self.execute_horizon < 1:
            raise ValueError(f"execute_horizon must be positive, got {self.execute_horizon}")
        if self.max_batch_size is not None and self.max_batch_size < 1:
            raise ValueError(f"max_batch_size must be positive, got {self.max_batch_size}")
        if self.image_size is not None and (
            len(self.image_size) != 2 or self.image_size[0] < 1 or self.image_size[1] < 1
        ):
            raise ValueError(f"image_size must be (height, width) with positive ints, got {self.image_size}")
        if self.cameras is not None and (not self.cameras or len(set(self.cameras)) != len(self.cameras)):
            raise ValueError(f"cameras must be a non-empty list of unique feature names, got {self.cameras}")


@dataclass(frozen=True)
class ResolvedInferenceContract:
    """Validated runtime contract resolved during ``Policy.load()``."""

    profile: BenchmarkProfile
    image_features: tuple[str, ...]
    state_features: tuple[str, ...]
    language_feature: str
    include_state: bool
    image_size: tuple[int, int]
    action_dim: int
    action_horizon: int
    execute_horizon: int
    max_batch_size: int
    unnorm_key: str | None
    predict_kwargs: dict[str, Any]
    action_transforms: tuple[ActionTransformSpec, ...]

    @property
    def required_features(self) -> tuple[str, ...]:
        names = (
            *self.image_features,
            self.language_feature,
            *(self.state_features if self.include_state else ()),
        )
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate RoboScope required_features: {names}")
        return names


def _parse_bool_flag(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def resolve_include_state(
    mode: str,
    model_config: Mapping[str, Any],
    full_config: Mapping[str, Any] | None = None,
) -> bool:
    """Resolve whether to send proprioceptive state from CLI mode + training config.

    When ``mode == "auto"``, checks ``config.yaml`` first (preserving any
    ``--config-override``) and falls back to sibling ``config.full.yaml`` if
    ``datasets.vla_data.include_state`` was omitted from the accessed-only
    snapshot.
    """
    normalized = mode.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    if normalized != "auto":
        raise ValueError(f"Unsupported include_state mode: {mode!r}")

    for cfg in (model_config, full_config):
        if not isinstance(cfg, Mapping):
            continue
        vla_data = cfg.get("datasets", {}).get("vla_data", {})
        if isinstance(vla_data, Mapping) and "include_state" in vla_data and vla_data["include_state"] is not None:
            return _parse_bool_flag(vla_data["include_state"])
    return False


def resolve_action_horizon(model_config: Mapping[str, Any]) -> int:
    """Read the model's predicted action chunk length from ``config.yaml``."""
    action_model = model_config.get("framework", {}).get("action_model", {})
    if "action_horizon" in action_model and action_model["action_horizon"] is not None:
        horizon = int(action_model["action_horizon"])
    elif "future_action_window_size" in action_model and action_model["future_action_window_size"] is not None:
        horizon = int(action_model["future_action_window_size"]) + 1
    else:
        raise ValueError("StarVLA config.yaml is missing framework.action_model.action_horizon")
    if horizon < 1:
        raise ValueError(f"StarVLA action_horizon must be positive, got {horizon}")
    return horizon


def resolve_action_dim(model_config: Mapping[str, Any]) -> int:
    """Read ``framework.action_model.action_dim`` from ``config.yaml``."""
    action_model = model_config.get("framework", {}).get("action_model", {})
    if "action_dim" not in action_model or action_model["action_dim"] is None:
        raise ValueError("StarVLA config.yaml is missing framework.action_model.action_dim")
    dim = int(action_model["action_dim"])
    if dim < 1:
        raise ValueError(f"StarVLA action_dim must be positive, got {dim}")
    return dim


def resolve_image_size(
    model_config: Mapping[str, Any],
    override: tuple[int, int] | None,
    profile: BenchmarkProfile,
    full_config: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    """Resolve ``(height, width)`` image size from override, training config, or profile."""
    if override is not None:
        return (int(override[0]), int(override[1]))
    for cfg in (model_config, full_config):
        if not isinstance(cfg, Mapping):
            continue
        vla_data = cfg.get("datasets", {}).get("vla_data", {})
        if not isinstance(vla_data, Mapping):
            continue
        size = vla_data.get("obs_image_size") or vla_data.get("image_size")
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return (int(size[0]), int(size[1]))
    return profile.image_size


def resolve_inference_contract(
    *,
    benchmark: str,
    suite: str,
    model_config: Mapping[str, Any],
    norm_processor: Any,
    options: StarVLAPolicyOptions,
    full_config: Mapping[str, Any] | None = None,
) -> ResolvedInferenceContract:
    """Validate and freeze the full train/eval contract for one session."""
    profile = get_benchmark_profile(benchmark)
    if suite not in profile.supported_suites:
        raise ValueError(
            f"Unsupported suite {suite!r} for benchmark {profile.benchmark!r}; "
            f"expected one of {profile.supported_suites}"
        )

    action_dim = resolve_action_dim(model_config)
    if action_dim != profile.action_dim:
        raise ValueError(
            f"Checkpoint action_dim={action_dim} does not match {profile.benchmark!r} "
            f"expected action_dim={profile.action_dim}"
        )

    proc_action_dim = sum(norm_processor.action_key_dims.get(k, 1) for k in norm_processor.action_keys)
    if proc_action_dim != action_dim:
        raise ValueError(f"PolicyNormProcessor action dim ({proc_action_dim}) != checkpoint action_dim ({action_dim})")

    action_horizon = resolve_action_horizon(model_config)
    execute_horizon = (
        options.execute_horizon
        if options.execute_horizon is not None
        else (profile.default_execute_horizon or action_horizon)
    )
    if execute_horizon > action_horizon:
        raise ValueError(f"execute_horizon={execute_horizon} exceeds checkpoint action_horizon={action_horizon}")
    if profile.fixed_action_chunk_size is not None and execute_horizon != profile.fixed_action_chunk_size:
        raise ValueError(
            f"Benchmark {profile.benchmark!r} requires fixed action chunk size "
            f"{profile.fixed_action_chunk_size}; got execute_horizon={execute_horizon}"
        )

    image_features = options.cameras if options.cameras is not None else profile.image_features
    data_config = getattr(norm_processor, "data_config", None)
    trained_video_keys = tuple(getattr(data_config, "video_keys", ()) or ())
    if trained_video_keys and len(image_features) != len(trained_video_keys):
        msg = (
            f"Camera count mismatch for {profile.benchmark!r}: eval sends {len(image_features)} "
            f"views {image_features}, while training DataConfig declares {len(trained_video_keys)} "
            f"video_keys {trained_video_keys}."
        )
        if not options.allow_camera_mismatch:
            raise ValueError(msg + " Pass --allow-camera-mismatch only if this checkpoint expects it.")
        logger.warning("%s Continuing because --allow-camera-mismatch was set.", msg)

    requested_state = resolve_include_state(options.include_state, model_config, full_config=full_config)
    if not profile.state_features:
        if options.include_state.strip().lower() == "true":
            raise ValueError(
                f"include_state=True requested, but profile {profile.benchmark!r} omits state "
                f"to match the official evaluator."
            )
        if requested_state:
            logger.warning(
                "Checkpoint config sets include_state=true for %r, but this profile omits state "
                "to match the official evaluator (e.g. model2robotwin_interface.py strips 'state').",
                profile.benchmark,
            )
        include_state = False
    else:
        include_state = requested_state
    if include_state and not getattr(norm_processor, "state_keys", None):
        raise ValueError("include_state=True requested, but checkpoint DataConfig declares no state_keys.")

    max_batch_size = options.max_batch_size if options.max_batch_size is not None else profile.default_max_batch_size
    if max_batch_size < profile.default_max_batch_size:
        raise ValueError(
            f"Benchmark {profile.benchmark!r} requires max_batch_size >= {profile.default_max_batch_size}; "
            f"got {max_batch_size}"
        )

    image_size = resolve_image_size(model_config, options.image_size, profile, full_config=full_config)
    unnorm_key = options.unnorm_key if options.unnorm_key is not None else profile.default_unnorm_key
    predict_kwargs: dict[str, Any] = {
        "do_sample": bool(options.do_sample),
        "use_ddim": bool(options.use_ddim),
        "num_ddim_steps": int(options.num_ddim_steps),
    }

    return ResolvedInferenceContract(
        profile=profile,
        image_features=image_features,
        state_features=profile.state_features,
        language_feature=profile.language_feature,
        include_state=include_state,
        image_size=image_size,
        action_dim=action_dim,
        action_horizon=action_horizon,
        execute_horizon=execute_horizon,
        max_batch_size=max_batch_size,
        unnorm_key=unnorm_key,
        predict_kwargs=predict_kwargs,
        action_transforms=profile.action_transforms,
    )


def extract_latest_image(value: Any, feature_name: str) -> np.ndarray:
    """Extract the most recent ``(H, W, 3)`` uint8 RGB frame from a Kit image feature.

    Handles both single-frame ``(H, W, 3)`` arrays and temporal history
    ``(T, H, W, 3)`` stacks.
    """
    arr = np.asarray(value)
    if arr.ndim == 4:
        arr = arr[-1]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Image feature {feature_name!r} must have shape (H, W, 3) or (T, H, W, 3); got {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def resize_image(image: np.ndarray, size: tuple[int, int], method: str) -> np.ndarray:
    """Resize an ``(H, W, 3)`` uint8 RGB image to ``size=(height, width)``."""
    height, width = size
    if image.shape[0] == height and image.shape[1] == width:
        return np.ascontiguousarray(image)
    if method == "opencv_area":
        return np.ascontiguousarray(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
    if method == "pil_bilinear":
        return np.ascontiguousarray(Image.fromarray(image).resize((width, height), Image.BILINEAR))
    if method == "resize_with_pad":
        from deployment.model_server.tools import image_tools

        resized = image_tools.resize_with_pad(image, height, width)
        return np.ascontiguousarray(image_tools.convert_to_uint8(resized))
    raise ValueError(f"Unsupported image resize method: {method!r}")


def extract_latest_state(features: Mapping[str, Any], state_features: Sequence[str]) -> np.ndarray:
    """Assemble a raw ``(1, D)`` float32 state vector from ordered Kit state features.

    Handles both single-vector ``(D,)`` features (e.g. RoboDojo's ``state.joints``)
    and temporal ``(T, D)`` stacks (taking the latest frame ``[-1]`` of each).
    """
    pieces: list[np.ndarray] = []
    for name in state_features:
        if name not in features:
            raise KeyError(f"Observation is missing required state feature {name!r}; available={sorted(features)}")
        arr = np.asarray(features[name], dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[-1]
        elif arr.ndim != 1:
            raise ValueError(f"State feature {name!r} must have shape (D,) or (T, D); got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"State feature {name!r} contains non-finite values")
        pieces.append(arr)
    flat = np.concatenate(pieces, axis=-1).astype(np.float32, copy=False)
    return np.ascontiguousarray(flat[np.newaxis, :])


def build_starvla_example(
    features: Mapping[str, Any],
    contract: ResolvedInferenceContract,
    norm_processor: Any,
) -> dict[str, Any]:
    """Convert one RoboScope Kit observation feature dict to a StarVLA ``example``."""
    images = [
        resize_image(
            extract_latest_image(features[name], name),
            contract.image_size,
            contract.profile.image_resize_method,
        )
        for name in contract.image_features
    ]
    instruction = features.get(contract.language_feature)
    if not isinstance(instruction, str) or not instruction.strip():
        raise TypeError(
            f"Language feature {contract.language_feature!r} must be a non-empty string; got {instruction!r}"
        )

    example: dict[str, Any] = {
        "image": images,
        "lang": instruction,
    }
    if contract.include_state:
        raw_state = extract_latest_state(features, contract.state_features)
        example["state"] = norm_processor.apply_state(raw_state)
    return example


def postprocess_action_chunk(
    normalized_row: np.ndarray,
    contract: ResolvedInferenceContract,
    norm_processor: Any,
) -> np.ndarray:
    """Unnormalize one ``(action_horizon, action_dim)`` prediction and slice to ``execute_horizon``."""
    expected = (contract.action_horizon, contract.action_dim)
    normalized_row = np.asarray(normalized_row)
    if normalized_row.shape != expected:
        raise ValueError(f"StarVLA returned normalized action shape {normalized_row.shape}; expected {expected}")
    unnormalized = np.asarray(norm_processor.unapply_actions(normalized_row), dtype=np.float32)
    if unnormalized.shape != expected:
        raise ValueError(f"PolicyNormProcessor returned unnormalized shape {unnormalized.shape}; expected {expected}")
    chunk = np.array(unnormalized[: contract.execute_horizon], dtype=np.float32, copy=True, order="C")
    for transform in contract.action_transforms:
        transform.apply(chunk)
    if not np.isfinite(chunk).all():
        raise ValueError("StarVLA produced non-finite actions after un-normalization")
    return chunk


def _require_roboscope_kit():
    if sys.version_info < MIN_ROBOSCOPE_PYTHON:
        ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise RuntimeError(
            f"RoboScope Kit requires Python >= 3.11 (current interpreter is Python {ver}). "
            "While StarVLA itself supports Python >= 3.10, please run deployment.roboscope "
            "in a Python 3.11+ environment with `pip install --pre -e '.[roboscope]'`."
        )
    try:
        import roboscope_kit
        from roboscope_kit.policy import (
            ActionChunk,
            EpisodeContext,
            Observation,
            Policy,
            PolicyCapabilities,
            SessionContext,
        )
        from roboscope_kit.server import run
    except ImportError as exc:
        raise ImportError(
            "roboscope-kit is required to run StarVLARoboScopePolicy (Python >= 3.11). "
            "Install it with: pip install --pre 'roboscope-kit>=0.8.0b97'"
        ) from exc
    return roboscope_kit, Policy, PolicyCapabilities, SessionContext, EpisodeContext, Observation, ActionChunk, run


class StarVLARoboScopePolicy:
    """RoboScope Kit ``Policy`` serving any StarVLA checkpoint."""

    def __init__(self, options: StarVLAPolicyOptions | None = None) -> None:
        self.options = options or StarVLAPolicyOptions()
        self.framework: Any = None
        self.norm_processor: Any = None
        self.contract: ResolvedInferenceContract | None = None

    def load(self, context: Any) -> Any:
        import torch

        from deployment.model_server.policy_norm_processor import PolicyNormProcessor
        from deployment.model_server.seed_utils import set_seed_everywhere
        from deployment.roboscope.checkpoint_loader import load_starvla_checkpoint

        _, _, PolicyCapabilities, _, _, _, _, _ = _require_roboscope_kit()

        if self.options.seed is not None:
            set_seed_everywhere(self.options.seed)

        profile = get_benchmark_profile(context.benchmark.name)
        loaded = load_starvla_checkpoint(
            context.checkpoint_path,
            config_overrides=self.options.config_overrides,
            load_mode=self.options.load_mode,
        )
        default_unnorm = profile.default_unnorm_key
        if self.options.unnorm_key is not None:
            unnorm_key = self.options.unnorm_key
        elif default_unnorm is not None and isinstance(loaded.norm_stats, Mapping):
            unnorm_key = default_unnorm if default_unnorm in loaded.norm_stats else None
        else:
            unnorm_key = default_unnorm

        try:
            norm_processor = PolicyNormProcessor(str(loaded.checkpoint_path), unnorm_key=unnorm_key)
            contract = resolve_inference_contract(
                benchmark=context.benchmark.name,
                suite=context.benchmark.suite,
                model_config=loaded.model_config,
                norm_processor=norm_processor,
                options=self.options,
                full_config=getattr(loaded, "full_config", None),
            )
            torch_dtype = getattr(torch, self.options.dtype)
            self.framework = loaded.framework.to(device=self.options.device, dtype=torch_dtype).eval()
            self.norm_processor = norm_processor
            self.contract = contract
        except Exception:
            self.unload()
            raise

        image_sizes = None
        if self.options.negotiate_image_size:
            from roboscope_kit.image_sizes import ANY_SIZE

            image_sizes = [contract.image_size, ANY_SIZE]

        logger.info(
            "StarVLARoboScopePolicy ready: benchmark=%s suite=%s ckpt=%s load_mode=%s "
            "cameras=%s include_state=%s horizon=%d execute=%d max_batch=%d unnorm_key=%s",
            contract.profile.benchmark,
            context.benchmark.suite,
            loaded.checkpoint_path,
            loaded.load_mode_used,
            contract.image_features,
            contract.include_state,
            contract.action_horizon,
            contract.execute_horizon,
            contract.max_batch_size,
            norm_processor.unnorm_key,
        )

        return PolicyCapabilities(
            supported_benchmarks=(contract.profile.benchmark,),
            supported_suites={contract.profile.benchmark: (context.benchmark.suite,)},
            required_features=contract.required_features,
            max_batch_size=contract.max_batch_size,
            supported_action_chunk_sizes=(contract.execute_horizon,),
            action_representations={contract.profile.benchmark: contract.profile.action_representation},
            observation_strides={contract.profile.benchmark: contract.execute_horizon},
            image_sizes=image_sizes,
        )

    def reset(self, context: Any) -> None:
        return None

    def act(self, observation: Any) -> Any:
        return self.act_batch((observation,))[0]

    def act_batch(self, observations: tuple[Any, ...]) -> tuple[Any, ...]:
        import torch

        _, _, _, _, _, _, ActionChunk, _ = _require_roboscope_kit()

        if self.framework is None or self.norm_processor is None or self.contract is None:
            raise RuntimeError("StarVLARoboScopePolicy is not loaded")
        if not observations or len(observations) > self.contract.max_batch_size:
            raise ValueError(
                f"Observation batch size {len(observations)} is outside [1, {self.contract.max_batch_size}]"
            )

        examples = [build_starvla_example(obs.features, self.contract, self.norm_processor) for obs in observations]
        with torch.inference_mode():
            output = self.framework.predict_action(examples=examples, **self.contract.predict_kwargs)

        if not isinstance(output, Mapping) or "normalized_actions" not in output:
            raise TypeError("StarVLA framework.predict_action() must return a mapping with 'normalized_actions'")

        normalized = np.asarray(output["normalized_actions"])
        expected = (len(observations), self.contract.action_horizon, self.contract.action_dim)
        if normalized.shape != expected:
            raise ValueError(f"StarVLA returned normalized_actions shape {normalized.shape}; expected {expected}")

        return tuple(
            ActionChunk(postprocess_action_chunk(row, self.contract, self.norm_processor)) for row in normalized
        )

    def end_episode(self, episode_id: str) -> None:
        return None

    def unload(self) -> None:
        self.framework = None
        self.norm_processor = None
        self.contract = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def _make_runtime_policy(options: StarVLAPolicyOptions) -> Any:
    """Wrap :class:`StarVLARoboScopePolicy` as a concrete ``roboscope_kit.Policy`` subclass."""
    _, Policy, _, _, _, _, _, _ = _require_roboscope_kit()

    class _BoundStarVLAPolicy(StarVLARoboScopePolicy, Policy):
        pass

    return _BoundStarVLAPolicy(options)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a StarVLA checkpoint as a RoboScope Kit Policy server.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unnorm-key", default=None)
    parser.add_argument("--execute-horizon", type=int, default=None)
    parser.add_argument("--include-state", choices=sorted(INCLUDE_STATE_MODES), default="auto")
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=None,
        help=(
            "Override ordered RoboScope Kit image feature names "
            "(e.g. images.head images.left_wrist images.right_wrist)."
        ),
    )
    parser.add_argument("--max-batch-size", type=int, default=None)
    parser.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=None,
        help="Override model image input resolution (default: training obs_image_size or 224 224).",
    )
    parser.add_argument(
        "--negotiate-image-size",
        action="store_true",
        help="Request native simulator rendering at model image_size instead of canonical size + resize.",
    )
    parser.add_argument("--no-ddim", dest="use_ddim", action="store_false")
    parser.set_defaults(use_ddim=True)
    parser.add_argument("--num-ddim-steps", type=int, default=10)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--load-mode", choices=("auto", "fast", "standard"), default="auto")
    parser.add_argument(
        "--config-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Repeatable OmegaConf dotlist override applied before model construction.",
    )
    parser.add_argument(
        "--allow-camera-mismatch",
        action="store_true",
        help="Allow camera count to differ from training DataConfig.video_keys.",
    )
    return parser


def options_from_args(args: argparse.Namespace) -> StarVLAPolicyOptions:
    return StarVLAPolicyOptions(
        dtype=args.dtype,
        device=args.device,
        unnorm_key=args.unnorm_key,
        execute_horizon=args.execute_horizon,
        include_state=args.include_state,
        cameras=tuple(args.cameras) if args.cameras else None,
        max_batch_size=args.max_batch_size,
        image_size=tuple(args.image_size) if args.image_size else None,
        negotiate_image_size=bool(args.negotiate_image_size),
        use_ddim=bool(args.use_ddim),
        num_ddim_steps=int(args.num_ddim_steps),
        do_sample=bool(args.do_sample),
        seed=args.seed,
        load_mode=args.load_mode,
        config_overrides=tuple(args.config_override or ()),
        allow_camera_mismatch=bool(args.allow_camera_mismatch),
    )


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = build_argparser().parse_args(argv)
    _, _, _, _, _, _, _, run = _require_roboscope_kit()
    run(_make_runtime_policy(options_from_args(args)))


if __name__ == "__main__":
    main()
