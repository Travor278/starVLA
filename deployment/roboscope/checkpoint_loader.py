# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Checkpoint discovery and loading for StarVLA RoboScope Kit policies.

Supports both standard ``baseframework.from_pretrained`` loading and fast
metadata-only construction (avoiding loading multi-gigabyte base VLM weights
that are immediately overwritten by a full StarVLA checkpoint).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from starVLA.model.framework.base_framework import (
    baseframework,
    build_framework,
    merge_config_overrides,
)
from starVLA.model.framework.share_tools import dict_to_namespace, read_mode_config

logger = logging.getLogger(__name__)

CHECKPOINT_SUFFIXES = frozenset({".pt", ".safetensors"})
LOAD_MODES = frozenset({"auto", "fast", "standard"})

_TRANSFORMERS_LOAD_KWARGS = frozenset(
    {
        "cache_dir",
        "device_map",
        "dtype",
        "force_download",
        "ignore_mismatched_sizes",
        "local_files_only",
        "low_cpu_mem_usage",
        "proxies",
        "revision",
        "state_dict",
        "subfolder",
        "token",
        "torch_dtype",
        "trust_remote_code",
        "use_safetensors",
        "variant",
    }
)

_DIFFUSERS_LOAD_KWARGS = frozenset(
    {
        "cache_dir",
        "device_map",
        "force_download",
        "local_files_only",
        "low_cpu_mem_usage",
        "revision",
        "token",
        "torch_dtype",
        "use_safetensors",
        "variant",
    }
)


@dataclass(frozen=True)
class LoadedStarVLACheckpoint:
    """Resolved checkpoint, instantiated framework, and co-located metadata."""

    checkpoint_path: Path
    run_dir: Path
    framework: torch.nn.Module
    model_config: dict[str, Any]
    norm_stats: dict[str, Any]
    load_mode_used: str
    full_config: dict[str, Any] | None = None


def load_optional_full_config(run_dir: str | Path) -> dict[str, Any] | None:
    """Load sibling ``config.full.yaml`` when present.

    StarVLA training wraps the config in ``AccessTrackedConfig`` and writes an
    accessed-only snapshot to ``config.yaml`` plus the complete merged config
    to ``config.full.yaml``. Keys read inside DataLoader worker subprocesses
    (notably ``datasets.vla_data.include_state``) can therefore be absent from
    ``config.yaml`` while preserved in ``config.full.yaml``.
    """
    full_yaml = _abs_path(run_dir) / "config.full.yaml"
    if not full_yaml.is_file():
        return None
    try:
        from omegaconf import OmegaConf

        loaded = OmegaConf.to_container(OmegaConf.load(str(full_yaml)), resolve=True)
        return dict(loaded) if isinstance(loaded, Mapping) else None
    except Exception as exc:
        logger.warning("Could not parse optional %s (%s); ignoring.", full_yaml, exc)
        return None


def _abs_path(path: str | Path) -> Path:
    """Return an absolute path without resolving leaf symlinks (keeps HF cache layout intact)."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def resolve_checkpoint_path(source_path: str | Path) -> tuple[Path, Path]:
    """Resolve a StarVLA checkpoint file and its run directory.

    Accepts either:
      - a direct ``.pt`` or ``.safetensors`` file inside ``<run_dir>/checkpoints/``; or
      - a ``<run_dir>`` containing ``config.yaml``, ``dataset_statistics.json``,
        and ``checkpoints/`` with a single checkpoint file.
    """
    source = _abs_path(source_path)
    if not source.exists():
        raise FileNotFoundError(f"Checkpoint source does not exist: {source}")
    if source.is_file():
        return _validate_checkpoint_file(source)
    if (source / "config.yaml").is_file() and (source / "dataset_statistics.json").is_file():
        return _validate_run_dir(source)

    candidates = [
        cfg_path.parent
        for cfg_path in source.rglob("config.yaml")
        if cfg_path.is_file() and (cfg_path.parent / "dataset_statistics.json").is_file()
    ]
    if len(candidates) == 1:
        return _validate_run_dir(candidates[0])
    raise ValueError(
        f"Expected a StarVLA checkpoint file or run directory with config.yaml + "
        f"dataset_statistics.json under {source}; found {len(candidates)} candidate run dirs."
    )


def _validate_run_dir(run_dir: Path) -> tuple[Path, Path]:
    run_dir = _abs_path(run_dir)
    config_yaml = run_dir / "config.yaml"
    stats_json = run_dir / "dataset_statistics.json"
    ckpt_dir = run_dir / "checkpoints"
    if not config_yaml.is_file() or not stats_json.is_file() or not ckpt_dir.is_dir():
        raise ValueError(
            f"Incomplete StarVLA run directory {run_dir}: requires config.yaml, "
            "dataset_statistics.json, and checkpoints/."
        )
    checkpoints = sorted(
        _abs_path(path) for path in ckpt_dir.iterdir() if path.is_file() and path.suffix.lower() in CHECKPOINT_SUFFIXES
    )
    if not checkpoints:
        raise ValueError(f"No .pt or .safetensors checkpoints found under {ckpt_dir}")
    if len(checkpoints) > 1:
        names = ", ".join(p.name for p in checkpoints)
        raise ValueError(
            f"Multiple checkpoints found under {ckpt_dir} ({names}); pass the specific "
            "checkpoint file path via --checkpoint-source."
        )
    return checkpoints[0], run_dir


def _validate_checkpoint_file(checkpoint: Path) -> tuple[Path, Path]:
    checkpoint = _abs_path(checkpoint)
    if checkpoint.suffix.lower() not in CHECKPOINT_SUFFIXES:
        raise ValueError(f"Unsupported checkpoint suffix {checkpoint.suffix!r}: {checkpoint}")
    if checkpoint.parent.name != "checkpoints":
        raise ValueError(f"StarVLA checkpoint must live inside <run_dir>/checkpoints/: {checkpoint}")
    run_dir = checkpoint.parents[1]
    if not (run_dir / "config.yaml").is_file() or not (run_dir / "dataset_statistics.json").is_file():
        raise ValueError(
            f"Run directory {run_dir} for checkpoint {checkpoint.name} is missing "
            "config.yaml or dataset_statistics.json."
        )
    return checkpoint, run_dir


def _is_offline_env() -> bool:
    return any(
        os.environ.get(var, "").strip().lower() in {"1", "true", "yes"}
        for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def _metadata_only_transformers_from_pretrained(
    model_class: type,
    pretrained_model_name_or_path: str,
    *model_args: object,
    **kwargs: object,
):
    from transformers import AutoConfig

    if model_args:
        raise TypeError("Metadata-only Transformers loader does not accept positional model args")
    config = kwargs.pop("config", None)
    subfolder = str(kwargs.get("subfolder") or "")
    attention = kwargs.pop("attn_implementation", None)
    trust_remote_code = bool(kwargs.get("trust_remote_code", False))
    local_files_only = bool(kwargs.get("local_files_only", False)) or _is_offline_env()
    unsupported = set(kwargs) - _TRANSFORMERS_LOAD_KWARGS
    if unsupported:
        raise TypeError(f"Unsupported metadata-only Transformers kwargs: {sorted(unsupported)}")
    if config is None:
        config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path,
            subfolder=subfolder,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
    if attention is not None:
        config._attn_implementation = attention
    return model_class(config)


@contextmanager
def _metadata_only_transformers() -> Iterator[None]:
    from transformers import PreTrainedModel

    original = PreTrainedModel.__dict__["from_pretrained"]
    PreTrainedModel.from_pretrained = classmethod(_metadata_only_transformers_from_pretrained)
    try:
        yield
    finally:
        PreTrainedModel.from_pretrained = original


def _metadata_only_diffusers_from_pretrained(
    model_class: type,
    pretrained_model_name_or_path: str,
    *model_args: object,
    **kwargs: object,
):
    if model_args:
        raise TypeError("Metadata-only Diffusers loader does not accept positional model args")
    config = kwargs.pop("config", None)
    subfolder = str(kwargs.pop("subfolder", "") or "")
    local_files_only = bool(kwargs.get("local_files_only", False)) or _is_offline_env()
    for name in _DIFFUSERS_LOAD_KWARGS:
        kwargs.pop(name, None)
    if kwargs:
        raise TypeError(f"Unsupported metadata-only Diffusers kwargs: {sorted(kwargs)}")
    if config is None:
        config = model_class.load_config(
            pretrained_model_name_or_path,
            subfolder=subfolder,
            local_files_only=local_files_only,
        )
    return model_class.from_config(config)


@contextmanager
def _metadata_only_diffusers() -> Iterator[None]:
    try:
        from diffusers import ModelMixin
    except ImportError:
        yield
        return

    original = ModelMixin.__dict__["from_pretrained"]
    ModelMixin.from_pretrained = classmethod(_metadata_only_diffusers_from_pretrained)
    try:
        yield
    finally:
        ModelMixin.from_pretrained = original


def _load_state_dict_cpu(checkpoint: Path) -> Mapping[str, torch.Tensor]:
    if checkpoint.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(checkpoint), device="cpu")
    else:
        try:
            state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except Exception:
            # Some older checkpoints may store non-tensor metadata; fall back cleanly.
            state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise TypeError(f"Checkpoint must contain a non-empty state dict: {checkpoint}")
    return state_dict


def _meta_tensors(module: torch.nn.Module) -> list[str]:
    names = [name for name, param in module.named_parameters() if param.is_meta]
    names.extend(name for name, buf in module.named_buffers() if buf.is_meta)
    return names


def _load_fast_empty_weights(
    checkpoint: Path,
    model_config: dict[str, Any],
    norm_stats: dict[str, Any],
) -> torch.nn.Module:
    from accelerate import init_empty_weights

    cfg = dict_to_namespace(model_config)
    if hasattr(cfg, "trainer") and cfg.trainer is not None:
        cfg.trainer.pretrained_checkpoint = None

    with ExitStack() as stack:
        stack.enter_context(_metadata_only_transformers())
        stack.enter_context(_metadata_only_diffusers())
        stack.enter_context(init_empty_weights())
        framework = build_framework(cfg=cfg)

    if not isinstance(framework, torch.nn.Module):
        raise TypeError(f"build_framework() returned {type(framework).__name__}, expected torch.nn.Module")

    state_dict = _load_state_dict_cpu(checkpoint)
    framework.load_state_dict(state_dict, strict=True, assign=True)
    leftover_meta = _meta_tensors(framework)
    if leftover_meta:
        preview = ", ".join(leftover_meta[:8])
        raise RuntimeError(
            f"Fast empty-weight loading left {len(leftover_meta)} meta tensors uninitialized "
            f"(e.g. non-persistent buffers: {preview})"
        )
    framework.norm_stats = norm_stats
    return framework


def _resolve_snapshot_relative_base_vlm(
    model_config: dict[str, Any], run_dir: Path
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Resolve snapshot-relative ``framework.*.base_vlm`` paths against *run_dir* when present."""
    framework = model_config.get("framework")
    if not isinstance(framework, Mapping):
        return model_config, ()
    updated = dict(model_config)
    updated_fw = dict(framework)
    extra_overrides: list[str] = []
    for section_name, section in framework.items():
        if not isinstance(section, Mapping):
            continue
        base_vlm = section.get("base_vlm")
        if not isinstance(base_vlm, str) or not base_vlm.strip():
            continue
        candidate = Path(base_vlm)
        if candidate.is_absolute() or candidate.exists():
            continue
        in_run_dir = (run_dir / candidate).resolve()
        if in_run_dir.exists():
            new_section = dict(section)
            new_section["base_vlm"] = str(in_run_dir)
            updated_fw[section_name] = new_section
            extra_overrides.append(f"framework.{section_name}.base_vlm={in_run_dir}")
    if extra_overrides:
        updated["framework"] = updated_fw
    return updated, tuple(extra_overrides)


def load_starvla_checkpoint(
    source_path: str | Path,
    *,
    config_overrides: Sequence[str] | None = None,
    load_mode: str = "auto",
) -> LoadedStarVLACheckpoint:
    """Load a StarVLA checkpoint and its normalized configuration.

    Args:
        source_path: Path to a StarVLA ``.pt``/``.safetensors`` file or run directory.
        config_overrides: Optional OmegaConf dotlist overrides (``KEY=VALUE``).
        load_mode:
            - ``"auto"``: try fast metadata-only construction (skips loading base VLM
              weights before strict assignment), falling back to standard
              ``baseframework.from_pretrained`` if any non-persistent meta buffers remain
              or custom construction fails.
            - ``"fast"``: require fast metadata-only construction (no fallback).
            - ``"standard"``: use ``baseframework.from_pretrained`` directly.
    """
    if load_mode not in LOAD_MODES:
        raise ValueError(f"Unsupported load_mode {load_mode!r}; expected one of {sorted(LOAD_MODES)}")

    checkpoint, run_dir = resolve_checkpoint_path(source_path)
    model_config, norm_stats = read_mode_config(str(checkpoint))
    model_config = merge_config_overrides(model_config, config_overrides)
    model_config, vlm_overrides = _resolve_snapshot_relative_base_vlm(model_config, run_dir)
    full_config = load_optional_full_config(run_dir)

    if load_mode in {"auto", "fast"}:
        try:
            framework = _load_fast_empty_weights(checkpoint, model_config, norm_stats)
            logger.info("Loaded StarVLA checkpoint via fast metadata-only path: %s", checkpoint)
            return LoadedStarVLACheckpoint(
                checkpoint_path=checkpoint,
                run_dir=run_dir,
                framework=framework,
                model_config=model_config,
                norm_stats=norm_stats,
                load_mode_used="fast",
                full_config=full_config,
            )
        except Exception as exc:
            if load_mode == "fast":
                raise
            logger.warning(
                "Fast metadata-only StarVLA load unavailable (%s); falling back to standard from_pretrained.",
                exc,
            )

    effective_overrides = tuple(config_overrides or ()) + vlm_overrides
    framework = baseframework.from_pretrained(
        str(checkpoint),
        config_overrides=effective_overrides or None,
    )
    return LoadedStarVLACheckpoint(
        checkpoint_path=checkpoint,
        run_dir=run_dir,
        framework=framework,
        model_config=model_config,
        norm_stats=norm_stats,
        load_mode_used="standard",
        full_config=full_config,
    )
