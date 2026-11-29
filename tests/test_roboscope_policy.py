# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Unit and contract tests for StarVLA's optional RoboScope Kit integration.

Validates:
- ``PolicyNormProcessor.apply_state()`` parity with training transforms
  (``q99`` normalization and per-key ``StateActionSinCosTransform``).
- ``StarVLARoboScopePolicy`` observation preprocessing, temporal frame/state
  extraction, and ``execute_horizon`` chunk slicing across LIBERO, RoboTwin,
  CALVIN, and RoboDojo.
- RoboTwin state omission matching ``model2robotwin_interface.py`` (even when a
  checkpoint config sets ``include_state: true`` under ``include_state="auto"``).
- Train/eval contract guards (action_dim, camera count, execute_horizon,
  Python >= 3.11 version check).
- ``eval_launcher`` policy-contract JSON and benchmark argv generation.
- Full ``roboscope_kit`` spec validation when ``roboscope-kit`` is installed.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

from deployment.model_server.policy_norm_processor import PolicyNormProcessor
from deployment.roboscope.checkpoint_loader import (
    _resolve_snapshot_relative_base_vlm,
    load_optional_full_config,
    resolve_checkpoint_path,
)
from deployment.roboscope.eval_launcher import (
    build_benchmark_command,
    build_policy_contract,
    write_policy_contract,
)
from deployment.roboscope.profiles import (
    BENCHMARK_PROFILES,
    CALVIN_PROFILE,
    LIBERO_PROFILE,
    ROBODOJO_PROFILE,
    ROBOTWIN_PROFILE,
    get_benchmark_profile,
    list_supported_benchmarks,
)
from deployment.roboscope.starvla_policy import (
    StarVLAPolicyOptions,
    StarVLARoboScopePolicy,
    _require_roboscope_kit,
    build_starvla_example,
    extract_latest_image,
    extract_latest_state,
    postprocess_action_chunk,
    resolve_inference_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_fake_run_dir(
    root: Path,
    *,
    data_mix: str,
    unnorm_key: str,
    action_dim: int,
    state_dim: int,
    action_horizon: int,
    include_state: bool,
    q99_stats: bool = False,
) -> Path:
    run_dir = root / f"run_{data_mix}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "steps_100_pytorch_model.pt"
    torch.save({"dummy": torch.zeros(1)}, ckpt_path)

    cfg = {
        "framework": {
            "name": "QwenOFT",
            "action_model": {
                "action_dim": action_dim,
                "state_dim": state_dim,
                "action_horizon": action_horizon,
            },
        },
        "datasets": {
            "vla_data": {
                "data_mix": data_mix,
                "include_state": include_state,
                "obs_image_size": [224, 224],
            }
        },
        "trainer": {"pretrained_checkpoint": None},
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    if q99_stats:
        a_q01 = [float(-1.0 - 0.1 * i) for i in range(action_dim)]
        a_q99 = [float(1.0 + 0.2 * i) for i in range(action_dim)]
        s_q01 = [float(-2.0 - 0.1 * i) for i in range(state_dim)]
        s_q99 = [float(2.0 + 0.1 * i) for i in range(state_dim)]
        stats = {
            unnorm_key: {
                "action": {
                    "mean": [0.0] * action_dim,
                    "std": [1.0] * action_dim,
                    "q01": a_q01,
                    "q99": a_q99,
                    "min": a_q01,
                    "max": a_q99,
                },
                "state": {
                    "mean": [0.0] * state_dim,
                    "std": [1.0] * state_dim,
                    "q01": s_q01,
                    "q99": s_q99,
                    "min": s_q01,
                    "max": s_q99,
                },
            }
        }
    else:
        a_min = [float(-1.0 - 0.1 * i) for i in range(action_dim)]
        a_max = [float(1.0 + 0.2 * i) for i in range(action_dim)]
        s_min = [float(-1.0) for _ in range(state_dim)]
        s_max = [float(1.0) for _ in range(state_dim)]
        stats = {
            unnorm_key: {
                "action": {
                    "mean": [0.0] * action_dim,
                    "std": [1.0] * action_dim,
                    "min": a_min,
                    "max": a_max,
                    "q01": a_min,
                    "q99": a_max,
                },
                "state": {
                    "mean": [0.0] * state_dim,
                    "std": [1.0] * state_dim,
                    "min": s_min,
                    "max": s_max,
                    "q01": s_min,
                    "q99": s_max,
                },
            }
        }

    (run_dir / "dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return ckpt_path


class _RecordingFramework(torch.nn.Module):
    """Lightweight stub framework returning deterministic normalized action chunks."""

    def __init__(self, action_horizon: int, action_dim: int) -> None:
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.calls: list[dict] = []

    def predict_action(self, examples, **kwargs):
        self.calls.append({"examples": examples, "kwargs": kwargs})
        batch = len(examples)
        grid = np.zeros((batch, self.action_horizon, self.action_dim), dtype=np.float32)
        for b in range(batch):
            for t in range(self.action_horizon):
                grid[b, t, :] = (b * 0.05) + (t * 0.005)
        return {"normalized_actions": grid}


class PolicyNormProcessorApplyStateTest(unittest.TestCase):
    def test_robodojo_q99_state_and_action_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_fake_run_dir(
                Path(tmp),
                data_mix="robodojo_v21_all_h50_q99",
                unnorm_key="arx_x5",
                action_dim=14,
                state_dim=14,
                action_horizon=50,
                include_state=True,
                q99_stats=True,
            )
            proc = PolicyNormProcessor(str(ckpt), unnorm_key="arx_x5")
            raw_state = np.linspace(-1.0, 1.5, 14, dtype=np.float32)
            norm_state = proc.apply_state(raw_state)
            self.assertEqual(norm_state.shape, (1, 14))
            self.assertEqual(norm_state.dtype, np.float32)

            s_q01 = np.array([float(-2.0 - 0.1 * i) for i in range(14)], dtype=np.float32)
            s_q99 = np.array([float(2.0 + 0.1 * i) for i in range(14)], dtype=np.float32)
            expected = np.clip(2.0 * (raw_state - s_q01) / (s_q99 - s_q01) - 1.0, -1.0, 1.0)[None, :]
            np.testing.assert_allclose(norm_state, expected, rtol=1e-5, atol=1e-5)

    def test_per_key_sincos_state_transform_matches_training_order(self):
        """Regression guard: training applies StateActionSinCosTransform per state key,
        producing [sin(k0), cos(k0), sin(k1), cos(k1), ...], NOT [sin(all), cos(all)]."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_fake_run_dir(
                Path(tmp),
                data_mix="robocasa365_open_drawer_target_human",
                unnorm_key="new_embodiment",
                action_dim=12,
                state_dim=16,
                action_horizon=16,
                include_state=True,
                q99_stats=False,
            )
            proc = PolicyNormProcessor(str(ckpt))
            raw_state = np.arange(1, 17, dtype=np.float32) * 0.1
            transformed = proc.apply_state(raw_state)
            self.assertEqual(transformed.shape, (1, 32))

            slices = [(0, 3), (3, 7), (7, 10), (10, 14), (14, 16)]
            expected = np.concatenate(
                [np.concatenate([np.sin(raw_state[s:e]), np.cos(raw_state[s:e])], axis=-1) for s, e in slices],
                axis=-1,
            )[None, :]
            np.testing.assert_allclose(transformed, expected, rtol=1e-6, atol=1e-6)


class RoboScopePolicyContractTest(unittest.TestCase):
    def test_robodojo_observation_preprocessing_and_execute_horizon_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_fake_run_dir(
                Path(tmp),
                data_mix="robodojo_v21_all_h50_q99",
                unnorm_key="arx_x5",
                action_dim=14,
                state_dim=14,
                action_horizon=50,
                include_state=True,
                q99_stats=True,
            )
            proc = PolicyNormProcessor(str(ckpt), unnorm_key="arx_x5")
            cfg = yaml.safe_load((ckpt.parents[1] / "config.yaml").read_text())
            contract = resolve_inference_contract(
                benchmark="robodojo",
                suite="arx_x5",
                model_config=cfg,
                norm_processor=proc,
                options=StarVLAPolicyOptions(),
            )
            self.assertEqual(contract.action_horizon, 50)
            self.assertEqual(contract.execute_horizon, 16)
            self.assertTrue(contract.include_state)
            self.assertEqual(
                contract.required_features,
                (
                    "images.head",
                    "images.left_wrist",
                    "images.right_wrist",
                    "language.instruction",
                    "state.joints",
                ),
            )

            features = {
                "images.head": np.full((480, 640, 3), 10, dtype=np.uint8),
                "images.left_wrist": np.full((480, 640, 3), 20, dtype=np.uint8),
                "images.right_wrist": np.full((480, 640, 3), 30, dtype=np.uint8),
                "state.joints": np.linspace(-0.5, 0.5, 14, dtype=np.float32),
                "language.instruction": "stack the bowls",
            }
            example = build_starvla_example(features, contract, proc)
            self.assertEqual(len(example["image"]), 3)
            self.assertEqual([img.shape for img in example["image"]], [(224, 224, 3)] * 3)
            self.assertEqual([int(img[0, 0, 0]) for img in example["image"]], [10, 20, 30])
            self.assertEqual(example["lang"], "stack the bowls")
            self.assertEqual(example["state"].shape, (1, 14))

            norm_actions = np.zeros((50, 14), dtype=np.float32)
            chunk = postprocess_action_chunk(norm_actions, contract, proc)
            self.assertEqual(chunk.shape, (16, 14))
            self.assertEqual(chunk.dtype, np.float32)

    def test_robotwin_omits_state_even_when_config_sets_include_state_true(self):
        """Regression guard matching model2robotwin_interface.py:118 (`example_copy.pop("state")`)."""
        stub_proc = SimpleNamespace(
            action_keys=[f"action.d{i}" for i in range(14)],
            action_key_dims={f"action.d{i}": 1 for i in range(14)},
            state_keys=["state.joints"],
            data_config=SimpleNamespace(video_keys=("v0", "v1", "v2")),
        )
        cfg = {
            "framework": {"action_model": {"action_dim": 14, "action_horizon": 16}},
            "datasets": {"vla_data": {"include_state": True, "obs_image_size": [224, 224]}},
        }
        contract = resolve_inference_contract(
            benchmark="robotwin",
            suite="demo_clean",
            model_config=cfg,
            norm_processor=stub_proc,
            options=StarVLAPolicyOptions(include_state="auto"),
        )
        self.assertFalse(contract.include_state)
        self.assertEqual(
            contract.required_features,
            ("images.head", "images.left_wrist", "images.right_wrist", "language.instruction"),
        )

        features = {
            "images.head": np.zeros((240, 320, 3), dtype=np.uint8),
            "images.left_wrist": np.zeros((240, 320, 3), dtype=np.uint8),
            "images.right_wrist": np.zeros((240, 320, 3), dtype=np.uint8),
            "language.instruction": "adjust bottle",
        }
        example = build_starvla_example(features, contract, stub_proc)
        self.assertNotIn("state", example)

        with self.assertRaisesRegex(ValueError, "omits state"):
            resolve_inference_contract(
                benchmark="robotwin",
                suite="demo_clean",
                model_config=cfg,
                norm_processor=stub_proc,
                options=StarVLAPolicyOptions(include_state="true"),
            )

    def test_contract_rejects_mismatched_camera_count_and_bad_horizons(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_fake_run_dir(
                Path(tmp),
                data_mix="robodojo_v21_all_h50_q99",
                unnorm_key="arx_x5",
                action_dim=14,
                state_dim=14,
                action_horizon=50,
                include_state=True,
                q99_stats=True,
            )
            proc = PolicyNormProcessor(str(ckpt), unnorm_key="arx_x5")
            cfg = yaml.safe_load((ckpt.parents[1] / "config.yaml").read_text())

            with self.assertRaisesRegex(ValueError, "Camera count mismatch"):
                resolve_inference_contract(
                    benchmark="robodojo",
                    suite="arx_x5",
                    model_config=cfg,
                    norm_processor=proc,
                    options=StarVLAPolicyOptions(cameras=("images.head",)),
                )

            with self.assertRaisesRegex(ValueError, "exceeds checkpoint action_horizon=50"):
                resolve_inference_contract(
                    benchmark="robodojo",
                    suite="arx_x5",
                    model_config=cfg,
                    norm_processor=proc,
                    options=StarVLAPolicyOptions(execute_horizon=64),
                )

    def test_require_roboscope_kit_reports_python_version_on_310(self):
        from collections import namedtuple

        fake_vi = namedtuple("version_info", "major minor micro")(3, 10, 12)
        with patch.object(sys, "version_info", fake_vi):
            with self.assertRaisesRegex(RuntimeError, r"Python >= 3\.11.*3\.10"):
                _require_roboscope_kit()

    def test_resolve_checkpoint_path_accepts_run_dir_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_fake_run_dir(
                Path(tmp),
                data_mix="robodojo_v21_all_h50_q99",
                unnorm_key="arx_x5",
                action_dim=14,
                state_dim=14,
                action_horizon=50,
                include_state=True,
                q99_stats=True,
            )
            run_dir = ckpt.parents[1]
            resolved_ckpt, resolved_run = resolve_checkpoint_path(run_dir)
            self.assertEqual(resolved_ckpt, ckpt.resolve())
            self.assertEqual(resolved_run, run_dir.resolve())

            resolved_ckpt2, resolved_run2 = resolve_checkpoint_path(ckpt)
            self.assertEqual(resolved_ckpt2, ckpt.resolve())
            self.assertEqual(resolved_run2, run_dir.resolve())

    def test_resolve_snapshot_relative_base_vlm(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "snap"
            vlm_dir = run_dir / "playground" / "Pretrained_models" / "Qwen3-VL-4B-Instruct"
            vlm_dir.mkdir(parents=True)
            cfg = {"framework": {"qwenvl": {"base_vlm": "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"}}}
            updated, overrides = _resolve_snapshot_relative_base_vlm(cfg, run_dir)
            self.assertEqual(updated["framework"]["qwenvl"]["base_vlm"], str(vlm_dir.resolve()))
            self.assertEqual(overrides, (f"framework.qwenvl.base_vlm={vlm_dir.resolve()}",))

    def test_extract_latest_image_and_state_validation(self):
        img_3d = np.zeros((256, 256, 3), dtype=np.uint8)
        self.assertEqual(extract_latest_image(img_3d, "images.head").shape, (256, 256, 3))
        img_4d = np.zeros((2, 256, 256, 3), dtype=np.uint8)
        img_4d[1] = 77
        extracted = extract_latest_image(img_4d, "images.wrist")
        self.assertEqual(extracted.shape, (256, 256, 3))
        self.assertEqual(int(extracted[0, 0, 0]), 77)
        with self.assertRaises(ValueError):
            extract_latest_image(np.zeros((256, 256), dtype=np.uint8), "images.bad")

        st = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        out_st = extract_latest_state({"state.joints": st}, ("state.joints",))
        np.testing.assert_allclose(out_st, [[3.0, 4.0]])

    def test_launcher_policy_contract_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            contract = build_policy_contract(
                policy_python=sys.executable,
                starvla_root=tmp_path,
                dtype="bfloat16",
                execute_horizon=16,
                unnorm_key="arx_x5",
            )
            self.assertEqual(contract["schema_version"], 2)
            self.assertEqual(set(contract.keys()), {"schema_version", "command", "cwd"})
            self.assertIn("deployment.roboscope.starvla_policy", contract["command"])
            self.assertIn("--execute-horizon", contract["command"])
            out_json = write_policy_contract(contract, tmp_path / "policy.json")
            self.assertTrue(out_json.is_file())

            manifest_dir = tmp_path / "sim"
            manifest_dir.mkdir()
            cmd = build_benchmark_command(
                kit_python=sys.executable,
                benchmark="robodojo",
                suite="arx_x5",
                checkpoint_source=tmp_path / "ckpt",
                benchmark_manifest=manifest_dir,
                policy_config=out_json,
                output_dir=tmp_path / "out",
                quick_test=True,
                concurrency=2,
                replicas=1,
            )
            self.assertIn("roboscope_kit.runtime.benchmark", cmd)
            self.assertIn(str((manifest_dir / "benchmark-manifest.json").resolve()), cmd)
            self.assertIn("--quick-test", cmd)
            self.assertIn("--concurrency", cmd)

    def test_launcher_preserves_venv_python_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            venv_bin = tmp_path / "myenv" / "bin"
            venv_bin.mkdir(parents=True)
            fake_python = venv_bin / "python"
            fake_python.symlink_to(sys.executable)

            contract = build_policy_contract(
                policy_python=fake_python,
                starvla_root=tmp_path,
            )
            self.assertEqual(contract["command"][0], str(fake_python))

            fake_ckpt = tmp_path / "run" / "checkpoints" / "model.pt"
            fake_ckpt.parent.mkdir(parents=True)
            real_blob = tmp_path / "blobs" / "abc123"
            real_blob.parent.mkdir(parents=True)
            real_blob.write_bytes(b"pt")
            fake_ckpt.symlink_to(real_blob)

            cmd = build_benchmark_command(
                kit_python=fake_python,
                benchmark="robodojo",
                suite="arx_x5",
                checkpoint_source=fake_ckpt,
                benchmark_manifest=tmp_path / "manifest.json",
                policy_config=tmp_path / "policy.json",
                output_dir=tmp_path / "out",
            )
            self.assertEqual(cmd[0], str(fake_python))
            self.assertIn(str(fake_ckpt), cmd)

    def test_robodojo_include_state_falls_back_to_config_full_yaml(self):
        """Regression guard for AccessTrackedConfig checkpoints (e.g. released HF RoboDojo)
        where config.yaml omits datasets.vla_data.include_state while config.full.yaml sets it."""
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_fake_run_dir(
                Path(tmp),
                data_mix="robodojo_v21_all_h50_q99",
                unnorm_key="arx_x5",
                action_dim=14,
                state_dim=14,
                action_horizon=50,
                include_state=True,
                q99_stats=True,
            )
            run_dir = ckpt.parents[1]
            full_cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            (run_dir / "config.full.yaml").write_text(yaml.safe_dump(full_cfg, sort_keys=False), encoding="utf-8")

            pruned_cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            pruned_cfg["datasets"]["vla_data"].pop("include_state", None)
            (run_dir / "config.yaml").write_text(yaml.safe_dump(pruned_cfg, sort_keys=False), encoding="utf-8")

            proc = PolicyNormProcessor(str(ckpt), unnorm_key="arx_x5")
            loaded_full = load_optional_full_config(run_dir)
            self.assertIsNotNone(loaded_full)

            contract = resolve_inference_contract(
                benchmark="robodojo",
                suite="arx_x5",
                model_config=pruned_cfg,
                full_config=loaded_full,
                norm_processor=proc,
                options=StarVLAPolicyOptions(include_state="auto"),
            )
            self.assertTrue(contract.include_state)
            self.assertIn("state.joints", contract.required_features)

            contract_off = resolve_inference_contract(
                benchmark="robodojo",
                suite="arx_x5",
                model_config=pruned_cfg,
                full_config=loaded_full,
                norm_processor=proc,
                options=StarVLAPolicyOptions(include_state="false"),
            )
            self.assertFalse(contract_off.include_state)

            override_cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
            override_cfg["datasets"]["vla_data"]["include_state"] = False
            contract_cfg_override = resolve_inference_contract(
                benchmark="robodojo",
                suite="arx_x5",
                model_config=override_cfg,
                full_config=loaded_full,
                norm_processor=proc,
                options=StarVLAPolicyOptions(include_state="auto"),
            )
            self.assertFalse(contract_cfg_override.include_state)

    def test_profile_lookup_and_four_supported_benchmarks(self):
        expected_benchmarks = {"libero", "robotwin", "calvin", "robodojo"}
        self.assertEqual(set(list_supported_benchmarks()), expected_benchmarks)
        self.assertEqual(set(BENCHMARK_PROFILES.keys()), expected_benchmarks)
        self.assertEqual(get_benchmark_profile("libero"), LIBERO_PROFILE)
        self.assertEqual(get_benchmark_profile("robotwin"), ROBOTWIN_PROFILE)
        self.assertEqual(get_benchmark_profile("calvin"), CALVIN_PROFILE)
        self.assertEqual(get_benchmark_profile("robodojo"), ROBODOJO_PROFILE)
        self.assertEqual(ROBOTWIN_PROFILE.state_features, ())
        with self.assertRaises(ValueError):
            get_benchmark_profile("nonexistent_benchmark")

    def test_eval_scripts_exist_for_all_four_benchmarks(self):
        expected_scripts = (
            REPO_ROOT / "examples/simBenchmarks/LIBERO/eval_files/run_roboscope_eval.sh",
            REPO_ROOT / "examples/simBenchmarks/Robotwin/eval_files/run_roboscope_eval.sh",
            REPO_ROOT / "examples/simBenchmarks/calvin/eval_files/run_roboscope_eval.sh",
            REPO_ROOT / "examples/simBenchmarks/RoboDojo/eval_files/run_roboscope_eval.sh",
        )
        for script in expected_scripts:
            self.assertTrue(script.is_file(), f"Missing helper script: {script}")

    def test_libero_and_calvin_gripper_action_transforms(self):
        libero_actions = np.array([[0, 0, 0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0, 0, 0.2]], dtype=np.float32)
        for transform in LIBERO_PROFILE.action_transforms:
            transform.apply(libero_actions)
        np.testing.assert_array_equal(libero_actions[:, 6], [-1.0, 1.0])

        calvin_actions = np.array([[0, 0, 0, 0, 0, 0, 0.2], [0, 0, 0, 0, 0, 0, -0.2]], dtype=np.float32)
        for transform in CALVIN_PROFILE.action_transforms:
            transform.apply(calvin_actions)
        np.testing.assert_array_equal(calvin_actions[:, 6], [1.0, -1.0])


class RoboScopeKitSDKIntegrationTest(unittest.TestCase):
    """End-to-end Policy lifecycle tests against roboscope-kit contracts (skipped if not installed)."""

    def setUp(self) -> None:
        try:
            import roboscope_kit  # noqa: F401
        except ImportError:
            self.skipTest("roboscope-kit is not installed in this Python environment")

    def test_robodojo_policy_lifecycle(self):
        from roboscope_kit.benchmark_specs import BenchmarkName, get_benchmark_spec
        from roboscope_kit.policy import (
            EpisodeContext,
            Observation,
            SessionContext,
            validate_action_chunk,
            validate_observation,
            validate_policy_capabilities,
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _write_fake_run_dir(
                Path(tmp),
                data_mix="robodojo_v21_all_h50_q99",
                unnorm_key="arx_x5",
                action_dim=14,
                state_dim=14,
                action_horizon=50,
                include_state=True,
                q99_stats=True,
            )
            stub_fw = _RecordingFramework(action_horizon=50, action_dim=14)
            cfg = yaml.safe_load((ckpt.parents[1] / "config.yaml").read_text())
            stats = json.loads((ckpt.parents[1] / "dataset_statistics.json").read_text())
            fake_loaded = SimpleNamespace(
                checkpoint_path=ckpt,
                run_dir=ckpt.parents[1],
                framework=stub_fw,
                model_config=cfg,
                norm_stats=stats,
                load_mode_used="fast",
            )

            spec = get_benchmark_spec(BenchmarkName.ROBODOJO, "arx_x5")
            policy = StarVLARoboScopePolicy(
                StarVLAPolicyOptions(dtype="float32", device="cpu", negotiate_image_size=True)
            )
            with patch("deployment.roboscope.checkpoint_loader.load_starvla_checkpoint", return_value=fake_loaded):
                caps = policy.load(SessionContext("s2", str(ckpt.parents[1]), spec))

            validate_policy_capabilities(spec, caps)
            self.assertEqual(caps.image_sizes, ((224, 224), "any"))
            self.assertEqual(caps.supported_action_chunk_sizes, (16,))
            self.assertEqual(caps.observation_strides, {"robodojo": 16})

            policy.reset(EpisodeContext("robodojo-ep-0", "stack_bowls"))
            obs = Observation(
                episode_id="robodojo-ep-0",
                step=0,
                features={
                    "images.head": np.zeros((480, 640, 3), dtype=np.uint8),
                    "images.left_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
                    "images.right_wrist": np.zeros((480, 640, 3), dtype=np.uint8),
                    "state.joints": np.zeros((14,), dtype=np.float32),
                    "state.ee_pose": np.zeros((14,), dtype=np.float32),
                    "language.instruction": "stack the bowls",
                },
            )
            validate_observation(obs, spec, caps)
            chunk = policy.act(obs)
            validate_action_chunk(chunk, spec)
            self.assertEqual(chunk.actions.shape, (16, 14))
            policy.unload()

    def test_all_four_benchmarks_satisfy_roboscope_kit_contracts(self):
        from roboscope_kit.benchmark_specs import BenchmarkName, get_benchmark_spec
        from roboscope_kit.contracts import FeatureKind
        from roboscope_kit.policy import (
            EpisodeContext,
            Observation,
            SessionContext,
            validate_action_chunk,
            validate_observation,
            validate_policy_capabilities,
        )
        from roboscope_kit.policy_config import load_policy_runtime_config

        cases = [
            (BenchmarkName.LIBERO, "libero_10", 8, 8, 7, "franka"),
            (BenchmarkName.ROBOTWIN, "demo_clean", 16, 16, 14, "new_embodiment"),
            (BenchmarkName.CALVIN, "task_D_D", 16, 16, 7, "franka"),
            (BenchmarkName.ROBODOJO, "arx_x5", 50, 16, 14, "arx_x5"),
        ]

        class _StubNormProcessor:
            def __init__(self, action_dim: int, unnorm_key: str) -> None:
                self.action_keys = [f"action.d{i}" for i in range(action_dim)]
                self.action_key_dims = {k: 1 for k in self.action_keys}
                self.state_keys: list[str] = []
                self.state_key_dims: dict[str, int] = {}
                self.unnorm_key = unnorm_key
                self.data_config = SimpleNamespace(video_keys=())

            def unapply_actions(self, normalized_actions: np.ndarray) -> np.ndarray:
                return np.asarray(normalized_actions, dtype=np.float32)

        for bench, suite, horizon, expected_exec, model_dim, expected_key in cases:
            with self.subTest(benchmark=bench.value, suite=suite):
                spec = get_benchmark_spec(bench, suite)
                stub_fw = _RecordingFramework(action_horizon=horizon, action_dim=model_dim)
                fake_cfg = {
                    "framework": {"action_model": {"action_dim": model_dim, "action_horizon": horizon}},
                    "datasets": {"vla_data": {"include_state": False, "obs_image_size": [224, 224]}},
                }
                fake_loaded = SimpleNamespace(
                    checkpoint_path=Path("/tmp/fake/checkpoints/model.pt"),
                    run_dir=Path("/tmp/fake"),
                    framework=stub_fw,
                    model_config=fake_cfg,
                    full_config=None,
                    norm_stats={expected_key: {}},
                    load_mode_used="fast",
                )

                policy = StarVLARoboScopePolicy(StarVLAPolicyOptions(dtype="float32", device="cpu"))
                with (
                    patch(
                        "deployment.roboscope.checkpoint_loader.load_starvla_checkpoint",
                        return_value=fake_loaded,
                    ),
                    patch(
                        "deployment.model_server.policy_norm_processor.PolicyNormProcessor",
                        side_effect=lambda _path, unnorm_key=None: _StubNormProcessor(
                            model_dim, unnorm_key or expected_key
                        ),
                    ),
                ):
                    caps = policy.load(SessionContext(f"s-{bench.value}-{suite}", "/tmp/fake", spec))

                validate_policy_capabilities(spec, caps)
                self.assertEqual(caps.supported_action_chunk_sizes, (expected_exec,))

                policy.reset(EpisodeContext("ep-0", "task-0"))
                features: dict[str, object] = {}
                for feat in spec.features:
                    if feat.kind is FeatureKind.LANGUAGE:
                        features[feat.name] = "complete the task"
                    elif feat.kind is FeatureKind.IMAGE:
                        shape = tuple(d if d is not None else 256 for d in (feat.shape or (256, 256, 3)))
                        features[feat.name] = np.zeros(shape, dtype=np.uint8)
                    else:
                        shape = tuple(d if d is not None else 8 for d in (feat.shape or (8,)))
                        features[feat.name] = np.zeros(shape, dtype=np.float32)

                obs = Observation(episode_id="ep-0", step=0, features=features)
                validate_observation(obs, spec, caps)
                chunk = policy.act(obs)
                validate_action_chunk(chunk, spec)
                self.assertEqual(chunk.actions.shape, (expected_exec, model_dim))
                self.assertEqual(chunk.actions.dtype, np.float32)
                policy.end_episode("ep-0")
                policy.unload()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            contract = build_policy_contract(
                policy_python=sys.executable,
                starvla_root=tmp_path,
            )
            cfg_path = write_policy_contract(contract, tmp_path / "policy.json")
            loaded_cfg = load_policy_runtime_config(cfg_path)
            self.assertEqual(loaded_cfg.command[0], sys.executable)


if __name__ == "__main__":
    unittest.main()
