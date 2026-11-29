# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Declarative benchmark profiles mapping RoboScope Kit contracts to StarVLA.

Each :class:`BenchmarkProfile` captures the observation feature order, state
assembly order, image preprocessing, action representation, execution horizon,
and optional post-processing expected by one RoboScope Kit benchmark adapter.

Covers the benchmarks with measured RoboScope Kit performance evaluations:
``libero``, ``robotwin``, ``calvin``, and ``robodojo``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

ImageResizeMethod = Literal["opencv_area", "pil_bilinear", "resize_with_pad"]
ActionTransformOp = Literal["threshold", "affine"]

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


@dataclass(frozen=True)
class ActionTransformSpec:
    """Element-wise post-unnormalization transform applied to one action dim."""

    operation: ActionTransformOp
    index: int
    threshold: float | None = None
    below: float | None = None
    above: float | None = None
    scale: float | None = None
    offset: float | None = None

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"ActionTransformSpec.index must be >= 0, got {self.index}")
        if self.operation == "threshold":
            params = (self.threshold, self.below, self.above)
            if any(p is None or not math.isfinite(float(p)) for p in params):
                raise ValueError("threshold transform requires finite threshold, below, and above")
        elif self.operation == "affine":
            params = (self.scale, self.offset)
            if any(p is None or not math.isfinite(float(p)) for p in params):
                raise ValueError("affine transform requires finite scale and offset")
        else:
            raise ValueError(f"Unsupported action transform operation: {self.operation!r}")

    def apply(self, actions: np.ndarray) -> None:
        """Mutate ``actions`` of shape ``(T, D)`` in place."""
        if self.index >= actions.shape[-1]:
            raise ValueError(f"Action transform index {self.index} out of bounds for action_dim={actions.shape[-1]}")
        if self.operation == "threshold":
            assert self.threshold is not None and self.below is not None and self.above is not None
            actions[:, self.index] = np.where(
                actions[:, self.index] > self.threshold,
                self.above,
                self.below,
            )
        else:
            assert self.scale is not None and self.offset is not None
            actions[:, self.index] = actions[:, self.index] * self.scale + self.offset


@dataclass(frozen=True)
class BenchmarkProfile:
    """Contract bridge between one RoboScope Kit benchmark and StarVLA."""

    benchmark: str
    supported_suites: tuple[str, ...]
    action_representation: str
    action_dim: int
    image_features: tuple[str, ...]
    state_features: tuple[str, ...]
    language_feature: str = "language.instruction"
    image_size: tuple[int, int] = (224, 224)
    image_resize_method: ImageResizeMethod = "opencv_area"
    default_execute_horizon: int | None = None
    fixed_action_chunk_size: int | None = None
    default_max_batch_size: int = 1
    default_unnorm_key: str | None = None
    action_transforms: tuple[ActionTransformSpec, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.benchmark:
            raise ValueError("BenchmarkProfile.benchmark must be non-empty")
        if not self.supported_suites:
            raise ValueError("BenchmarkProfile.supported_suites must be non-empty")
        if self.action_dim < 1:
            raise ValueError("BenchmarkProfile.action_dim must be positive")
        if not self.image_features:
            raise ValueError("BenchmarkProfile.image_features must be non-empty")
        if self.default_max_batch_size < 1:
            raise ValueError("BenchmarkProfile.default_max_batch_size must be positive")
        if self.default_execute_horizon is not None and self.default_execute_horizon < 1:
            raise ValueError("BenchmarkProfile.default_execute_horizon must be positive")
        if self.fixed_action_chunk_size is not None and self.fixed_action_chunk_size < 1:
            raise ValueError("BenchmarkProfile.fixed_action_chunk_size must be positive")


# 1. LIBERO (Franka 7D delta-EEF, 2 RGB views, PIL bilinear resize, gripper sign flip).
LIBERO_PROFILE = BenchmarkProfile(
    benchmark="libero",
    supported_suites=LIBERO_SUITES,
    action_representation="libero.delta-eef-v1",
    action_dim=7,
    image_features=("images.primary", "images.wrist"),
    state_features=("state.proprioception",),
    language_feature="language.instruction",
    image_size=(224, 224),
    image_resize_method="pil_bilinear",
    default_execute_horizon=None,
    fixed_action_chunk_size=None,
    default_max_batch_size=1,
    default_unnorm_key="franka",
    action_transforms=(
        # StarVLA open_gripper (1 = open) -> LIBERO gripper command (-1 = open, 1 = close).
        ActionTransformSpec(operation="threshold", index=6, threshold=0.5, below=1.0, above=-1.0),
    ),
    description="LIBERO benchmark (2 RGB views, PIL bilinear 224x224, 7D delta-EEF + gripper threshold).",
)

# 2. RoboTwin 2.0 (dual-arm Aloha-AgileX, 14D absolute joint qpos, 3 RGB cameras, no state).
# Upstream model2robotwin_interface.py explicitly strips "state" before calling predict_action;
# passing proprioceptive state degrades released checkpoints, so state_features is empty here.
ROBOTWIN_PROFILE = BenchmarkProfile(
    benchmark="robotwin",
    supported_suites=("demo_clean", "demo_randomized"),
    action_representation="robotwin.qpos-v1",
    action_dim=14,
    image_features=("images.head", "images.left_wrist", "images.right_wrist"),
    state_features=(),
    language_feature="language.instruction",
    image_size=(224, 224),
    image_resize_method="opencv_area",
    default_execute_horizon=None,
    fixed_action_chunk_size=None,
    default_max_batch_size=1,
    default_unnorm_key="new_embodiment",
    description="RoboTwin 2.0 dual-arm benchmark (3 RGB views, 14D absolute qpos actions, no proprioceptive state).",
)

# 3. CALVIN (Franka 7D relative EEF, static + gripper RGB views, resize_with_pad, gripper threshold at 0).
CALVIN_PROFILE = BenchmarkProfile(
    benchmark="calvin",
    supported_suites=("task_D_D",),
    action_representation="calvin.relative-v1",
    action_dim=7,
    image_features=("images.static", "images.gripper"),
    state_features=("state.proprioception",),
    language_feature="language.instruction",
    image_size=(224, 224),
    image_resize_method="resize_with_pad",
    default_execute_horizon=None,
    fixed_action_chunk_size=None,
    default_max_batch_size=1,
    default_unnorm_key="franka",
    action_transforms=(
        # CALVIN gripper command: 1 = open, -1 = close.
        ActionTransformSpec(operation="threshold", index=6, threshold=0.0, below=-1.0, above=1.0),
    ),
    description="CALVIN task_D_D benchmark (static + gripper RGB views, resize_with_pad 224x224, 7D relative EEF).",
)

# 4. RoboDojo (ARX X5 dual-arm, 14D absolute joints, 3 RGB cameras, q99 norm).
ROBODOJO_PROFILE = BenchmarkProfile(
    benchmark="robodojo",
    supported_suites=("arx_x5", "arx_x5_randomized"),
    action_representation="robodojo.x5-joint-v1",
    action_dim=14,
    image_features=("images.head", "images.left_wrist", "images.right_wrist"),
    state_features=("state.joints",),
    language_feature="language.instruction",
    image_size=(224, 224),
    image_resize_method="opencv_area",
    default_execute_horizon=16,
    fixed_action_chunk_size=None,
    default_max_batch_size=1,
    default_unnorm_key="arx_x5",
    description=(
        "RoboDojo dual-arm ARX X5 benchmark (3 RGB views, 14D absolute joint state/action, "
        "training q99 normalization, execute 16 actions per chunk)."
    ),
)

BENCHMARK_PROFILES: dict[str, BenchmarkProfile] = {
    profile.benchmark: profile
    for profile in (
        LIBERO_PROFILE,
        ROBOTWIN_PROFILE,
        CALVIN_PROFILE,
        ROBODOJO_PROFILE,
    )
}


def get_benchmark_profile(benchmark: str) -> BenchmarkProfile:
    """Return the registered :class:`BenchmarkProfile` for *benchmark*."""
    key = benchmark.strip().lower()
    if key not in BENCHMARK_PROFILES:
        supported = ", ".join(sorted(BENCHMARK_PROFILES))
        raise ValueError(
            f"Unsupported RoboScope Kit benchmark {benchmark!r} for StarVLA; registered profiles: {supported}"
        )
    return BENCHMARK_PROFILES[key]


def list_supported_benchmarks() -> tuple[str, ...]:
    """Return sorted benchmark names registered for StarVLA RoboScope evaluation."""
    return tuple(sorted(BENCHMARK_PROFILES))
