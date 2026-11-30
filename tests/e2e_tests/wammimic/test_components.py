# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Real MuJoCo + ONNX component tests for wammimic Q1 and Bumi."""

from __future__ import annotations

import numpy as np
import pytest

from robots.wammimic.backends.sim_mujoco import SimMujocoBackend
from robots.wammimic.embodiments import resolve_model_dir
from robots.wammimic.mimic_onnx import MimicOnnxPolicy
from robots.wammimic.trajectory import compile_keyframes

SQUAT_KFS = [
    {"t": 0.0},
    {
        "t": 1.0,
        "pelvis": {"delta": [-0.03, 0.0, -0.22], "euler_deg": [0.0, 10.0, 0.0]},
        "left_wrist": {"delta": [0.22, 0.0, 0.02]},
        "right_wrist": {"delta": [0.22, 0.0, 0.02]},
    },
    {
        "t": 1.5,
        "pelvis": {"delta": [-0.03, 0.0, -0.22], "euler_deg": [0.0, 10.0, 0.0]},
        "left_wrist": {"delta": [0.22, 0.0, 0.02]},
        "right_wrist": {"delta": [0.22, 0.0, 0.02]},
    },
]

HEART_KFS = [
    {"t": 0.0},
    {
        "t": 1.0,
        "left_wrist": {"delta": [0.10, -0.14, 0.42]},
        "right_wrist": {"delta": [0.10, 0.14, 0.42]},
    },
    {
        "t": 1.6,
        "left_wrist": {"delta": [0.10, -0.14, 0.42]},
        "right_wrist": {"delta": [0.10, 0.14, 0.42]},
    },
]

WALK_KFS = [
    {"t": 0.0},
    {
        "t": 0.35,
        "pelvis": {"delta": [0.08, -0.02, 0.0]},
        "left_ankle": {"delta": [0.12, 0.0, 0.08]},
    },
    {
        "t": 0.70,
        "pelvis": {"delta": [0.18, 0.0, 0.0]},
        "left_ankle": {"delta": [0.24, 0.0, 0.0]},
    },
    {
        "t": 1.05,
        "pelvis": {"delta": [0.28, 0.02, 0.0]},
        "right_ankle": {"delta": [0.24, 0.0, 0.08]},
    },
    {
        "t": 1.40,
        "pelvis": {"delta": [0.38, 0.0, 0.0]},
        "right_ankle": {"delta": [0.46, 0.0, 0.0]},
    },
]


def _require_model_dir(embodiment: str):
    try:
        return resolve_model_dir(embodiment)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


@pytest.mark.parametrize("embodiment", ("q1", "bumi"))
def test_onnx_policy_component(embodiment: str) -> None:
    model_dir = _require_model_dir(embodiment)
    verif = model_dir / "verification" / "inputs.npz"
    if not verif.is_file():
        pytest.skip(f"verification inputs not present at {verif}")

    policy = MimicOnnxPolicy(model_dir)
    data = np.load(verif)
    for i in range(10):
        pred = policy.predict_human_action(
            data["obs_history"][i : i + 1],
            data["goal_human"][i : i + 1],
            data["human_heading"][i : i + 1],
            data["ref_feedback"][i : i + 1],
        )
        err = float(np.max(np.abs(pred - data["human_h10_expected"][i])))
        assert err < 1e-4, f"{embodiment} sample {i} max error {err} >= 1e-4"


@pytest.mark.parametrize("embodiment", ("q1", "bumi"))
def test_environment_component_motions_and_head_camera(embodiment: str) -> None:
    model_dir = _require_model_dir(embodiment)
    env = SimMujocoBackend(embodiment, model_root=model_dir.parent)
    try:
        state = env.reset()
        assert state["fallen"] is False
        head_img = env.render_camera("head")
        assert head_img.shape == (240, 320, 3)
        assert head_img.dtype == np.uint8

        with pytest.raises(ValueError, match="only onboard 'head' camera"):
            env.render_camera("overview")

        for name, kfs in (
            ("squat", SQUAT_KFS),
            ("heart", HEART_KFS),
            ("walk", WALK_KFS),
        ):
            st = env.reset()
            compiled = compile_keyframes(
                kfs, current_state=st, spec=env.spec, return_to_neutral=True
            )
            res = env.execute_5pt_trajectory(
                compiled.robot_pos_w,
                compiled.robot_quat_w,
                trajectory_id=name,
                capture_frames=2,
            )
            assert res["summary"]["survived"] is True, f"{embodiment} {name} fell"
            assert res["summary"]["executed_steps"] > 0
            assert len(res["head_frames"]) == 2
    finally:
        env.close()
