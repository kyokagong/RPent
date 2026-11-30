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

"""End-to-end policy-chain test connecting CLI, OfflinePlannerServer, Toolkit, and SimMujocoBackend."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robots.wammimic.embodiments import resolve_model_dir
from tests.e2e_tests.common import run_scripted_policy_chain
from tests.e2e_tests.offline_planner_server import ScriptedToolCall


@pytest.mark.parametrize("embodiment", ("q1", "bumi"))
def test_wammimic_policy_chain(tmp_path: Path, embodiment: str) -> None:
    try:
        model_dir = resolve_model_dir(embodiment)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    output_dir = tmp_path / f"chain_{embodiment}"
    result = run_scripted_policy_chain(
        robot="wammimic",
        robot_argv=[
            "--embodiment",
            embodiment,
            "--backend",
            "sim",
            "--model-root",
            str(model_dir.parent),
            "--task",
            "Perform a smooth squat and return to standing",
        ],
        output_dir=output_dir,
        before_action_calls=(ScriptedToolCall("view_env_state", {"step": 0}),),
        action=ScriptedToolCall(
            "execute_5pt_trajectory",
            {
                "keyframes": [
                    {"t": 0.0},
                    {"t": 1.0, "pelvis": {"delta": [-0.02, 0.0, -0.18]}},
                    {"t": 1.4, "pelvis": {"delta": [-0.02, 0.0, -0.18]}},
                ],
                "return_to_neutral": True,
                "trajectory_id": "squat_e2e",
            },
        ),
        action_count_field="executed_steps",
        include_images=True,
    )
    assert result["recorded_action_steps"] >= 1
    assert result["simulator_action_count"] > 0
    assert result["post_action_new_image_count"] >= 1
    assert (output_dir / "result.json").is_file()
    final_result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    assert final_result["embodiment"] == embodiment
    assert final_result["survived"] is True

    manifest = json.loads((output_dir / "states.json").read_text(encoding="utf-8"))
    step1 = manifest["steps"][1]
    assert {"head.png", "head_sequence.png"} <= set(step1["artifacts"])
    assert (output_dir / "head.png" / "01.png").is_file()
    assert (output_dir / "head_sequence.png" / "01.png").is_file()
