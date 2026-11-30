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

"""Offline CPU unit tests for wammimic registration, math, trajectory, and toolkit."""

from __future__ import annotations

import argparse
import base64
import io
import json
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

import robots.wammimic.robot_spec as wammimic_spec
from robots.wammimic.backends.base import HumanoidBackend
from robots.wammimic.backends.real_api import RealRobotApiBackend
from robots.wammimic.embodiments import (
    FIVE_POINT_NAMES,
    get_embodiment_spec,
    resolve_xml_path,
)
from robots.wammimic.env_client import WamMimicEnvClient
from robots.wammimic.env_server import WamMimicEnvFacade
from robots.wammimic.mimic_onnx import (
    CANONICAL_ACTION_DIM,
    GOAL_HUMAN_DIM,
    GOAL_K,
    HUMAN_HEADING_DIM,
    REF_FEEDBACK_DIM,
    MimicMetadata,
    ObsHistoryBuffer,
    build_human_goal_features,
    build_ref_feedback,
    transport_robot_five_to_smpl,
)
from robots.wammimic.toolkit import WamMimicToolkit
from robots.wammimic.trajectory import (
    compile_keyframes,
    load_dense_trajectory_file,
    validate_trajectory_safety,
)
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.memory import MemoryManager
from rpent.robots.base import enumerate_robots, get_robot_spec


class _FakeHumanoidBackend(HumanoidBackend):
    """Deterministic in-memory 5-point backend for offline CPU tests."""

    def __init__(self, embodiment: str = "q1") -> None:
        self.spec = get_embodiment_spec(embodiment)
        self.step_count = 0
        self.fallen = False
        self.closed = False
        self.executed_trajectories: list[tuple[np.ndarray, np.ndarray, str]] = []
        self._neutral_local_pos = np.array(
            [
                [0.0, 0.0, self.spec.pelvis_rest_z_m],
                [0.0, 0.08, self.spec.ankle_rest_z_m],
                [0.0, -0.08, self.spec.ankle_rest_z_m],
                [0.03, 0.15, self.spec.pelvis_rest_z_m + 0.04],
                [0.03, -0.15, self.spec.pelvis_rest_z_m + 0.04],
            ],
            dtype=np.float64,
        )
        self._neutral_local_quat = np.tile(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (5, 1)
        )
        self._pos_w = self._neutral_local_pos.copy()
        self._quat_w = self._neutral_local_quat.copy()

    def get_meta(self) -> dict[str, Any]:
        return {"embodiment": self.spec.name, "backend": "sim", "seed": 0}

    def reset(self) -> dict[str, Any]:
        self.step_count = 0
        self.fallen = False
        self._pos_w = self._neutral_local_pos.copy()
        self._quat_w = self._neutral_local_quat.copy()
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        return {
            "embodiment": self.spec.name,
            "backend": "sim",
            "control_step": self.step_count,
            "sim_time_s": round(self.step_count / 50.0, 3),
            "pelvis_yaw_deg": 0.0,
            "torso_tilt_deg": 0.5,
            "pelvis_z_m": float(self._pos_w[0, 2]),
            "fallen": self.fallen,
            "fall_reason": None,
            "terminated": self.fallen,
            "truncated": False,
            "five_point_names": list(FIVE_POINT_NAMES),
            "five_point_pos_w": self._pos_w.tolist(),
            "five_point_quat_w": self._quat_w.tolist(),
            "five_point_local_pos": self._pos_w.tolist(),
            "five_point_local_quat": self._quat_w.tolist(),
            "neutral_local_pos": self._neutral_local_pos.tolist(),
            "neutral_local_quat": self._neutral_local_quat.tolist(),
        }

    def execute_5pt_trajectory(
        self,
        robot_pos_w: np.ndarray,
        robot_quat_w: np.ndarray,
        *,
        trajectory_id: str = "",
        return_to_neutral: bool = False,
        capture_frames: int = 4,
    ) -> dict[str, Any]:
        del return_to_neutral
        pos = np.asarray(robot_pos_w, dtype=np.float64)
        quat = np.asarray(robot_quat_w, dtype=np.float64)
        self.executed_trajectories.append((pos, quat, trajectory_id))
        self.step_count += len(pos)
        self._pos_w = pos[-1].copy()
        self._quat_w = quat[-1].copy()
        frames = [self.render_camera("head") for _ in range(max(1, capture_frames))]
        return {
            "state": self.get_state(),
            "summary": {
                "trajectory_id": trajectory_id,
                "requested_steps": len(pos),
                "executed_steps": len(pos),
                "duration_s": round(len(pos) / 50.0, 3),
                "survived": True,
                "fall_time_s": None,
                "fall_reason": None,
                "pelvis_net_displacement_local_m": [0.0, 0.0, 0.0],
                "pelvis_dyaw_deg": 0.0,
                "pelvis_min_z_m": float(pos[:, 0, 2].min()),
                "pelvis_max_z_m": float(pos[:, 0, 2].max()),
                "ankle_max_z_m": float(pos[:, 1:3, 2].max()),
                "wrist_max_z_m": float(pos[:, 3:5, 2].max()),
                "wrist_min_gap_m": float(
                    np.linalg.norm(pos[:, 3] - pos[:, 4], axis=-1).min()
                ),
                "mean_tracking_error_m": dict.fromkeys(FIVE_POINT_NAMES, 0.005),
                "max_tracking_error_m": dict.fromkeys(FIVE_POINT_NAMES, 0.01),
            },
            "head_frames": frames,
            "terminated": False,
            "truncated": False,
        }

    def stand_neutral(
        self, duration_s: float = 1.0, *, capture_frames: int = 2
    ) -> dict[str, Any]:
        steps = max(1, int(round(duration_s * 50)))
        pos = np.repeat(self._neutral_local_pos[None], steps, axis=0)
        quat = np.repeat(self._neutral_local_quat[None], steps, axis=0)
        return self.execute_5pt_trajectory(
            pos, quat, trajectory_id="stand_neutral", capture_frames=capture_frames
        )

    def render_camera(self, camera_name: str = "head") -> np.ndarray:
        if camera_name != "head":
            raise ValueError("only head camera is supported")
        return np.full((32, 48, 3), 120, dtype=np.uint8)

    def get_camera_meta(self, camera_name: str = "head") -> dict[str, Any]:
        if camera_name != "head":
            raise ValueError("only head camera is supported")
        return {"camera_name": "head", "width": 48, "height": 32}

    def close(self) -> None:
        self.closed = True


class _DirectRpcAdapter:
    """In-process RPC dispatcher calling a facade's registered routes directly."""

    def __init__(self, facade: WamMimicEnvFacade) -> None:
        self._facade = facade

    def call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        del timeout_s
        return self._facade._rpc[method](*args, **(kwargs or {}))


def test_registration_cli_prompts_and_bundled_assets(tmp_path):
    assert "wammimic" in enumerate_robots()
    spec = get_robot_spec("wammimic")
    assert spec.name == "wammimic"

    for emb in ("q1", "bumi"):
        assert resolve_xml_path(emb).is_file()

    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        ["--embodiment", "bumi", "--task", "Do a squat and make a heart"]
    )
    args.output_dir = tmp_path / "run"
    args.memory_dir = tmp_path / "memory"
    spec.validate_args(args)
    config = spec.parse_config(args)
    assert config.task_desc["embodiment"] == "bumi"
    assert config.task_desc["backend"] == "sim"
    assert config.recipe_tag.startswith("bumi_sim_")

    sys_text = spec.prompts.render("system", variables=config.prompt_vars)
    usr_text = spec.prompts.render("user", variables=config.prompt_vars)
    assert "Noetix Bumi" in sys_text
    assert "execute_5pt_trajectory" in sys_text
    assert "head" in sys_text
    assert "Do a squat and make a heart" in usr_text

    spec.prepare_memory(args, config)
    assert (tmp_path / "memory").is_dir()

    ctx = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="wammimic",
        task_desc=config.task_desc,
        environment_success=True,
        environment_metrics={"survived": True, "fallen": False, "control_step": 100},
        agent_error=None,
        elapsed_s=1.23,
        planner="api",
        model="offline",
        reasoning_effort="none",
        max_turns=2,
        planner_timeout_s=None,
        finish_result={"status": "done"},
        stats={},
    )
    res_path = spec.finalize_run(ctx)
    written = json.loads(res_path.read_text(encoding="utf-8"))
    assert written["embodiment"] == "bumi"
    assert written["survived"] is True


def test_validate_args_real_vs_sim():
    spec = get_robot_spec("wammimic")
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)

    real_missing = parser.parse_args(["--backend", "real", "--task", "stand"])
    with pytest.raises(ValueError, match="--robot-api-url"):
        spec.validate_args(real_missing)

    real_ok = parser.parse_args(
        [
            "--backend",
            "real",
            "--robot-api-url",
            "http://127.0.0.1:9000",
            "--task",
            "stand",
        ]
    )
    spec.validate_args(real_ok)

    sim_extra = parser.parse_args(
        [
            "--backend",
            "sim",
            "--robot-api-url",
            "http://127.0.0.1:9000",
            "--task",
            "stand",
        ]
    )
    with pytest.raises(ValueError, match="only valid with --backend real"):
        spec.validate_args(sim_extra)


def test_init_runtime_rejects_unknown_component_and_preserves_external_endpoint(
    tmp_path, monkeypatch
):
    spec = get_robot_spec("wammimic")
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        ["--task", "squat", "--env-endpoint", "http://127.0.0.1:19999"]
    )
    with pytest.raises(ValueError, match="unknown wammimic runtime components"):
        spec.init_runtime(args, tmp_path, NullDashboardEventSink(), {"bogus"})

    fake_backend = _FakeHumanoidBackend("q1")
    facade = WamMimicEnvFacade(
        fake_backend, {"embodiment": "q1", "backend": "sim", "seed": 0}
    )
    adapter = _DirectRpcAdapter(facade)
    monkeypatch.setattr(wammimic_spec, "make_rpc_client", lambda url: adapter)
    monkeypatch.setattr(
        wammimic_spec,
        "try_wait_server",
        lambda owned, events, name, rpc, daemon, timeout, post_fn: post_fn(),
    )
    daemons, runtime = spec.init_runtime(
        args, tmp_path, NullDashboardEventSink(), {"env"}
    )
    assert daemons == []
    assert isinstance(runtime["env"], WamMimicEnvClient)


def test_trajectory_compiler_and_safety_bounds(tmp_path):
    backend = _FakeHumanoidBackend("q1")
    state = backend.reset()
    spec = get_embodiment_spec("q1")

    # Canonical squat compiles cleanly and stays within Q1 safe Z bounds
    squat = [
        {"t": 0.0},
        {"t": 1.0, "pelvis": {"delta": [0.0, 0.0, -0.20]}},
        {"t": 2.0, "pelvis": {"delta": [0.0, 0.0, 0.0]}},
    ]
    compiled = compile_keyframes(
        squat, current_state=state, spec=spec, return_to_neutral=True
    )
    assert compiled.robot_pos_w.shape[1:] == (5, 3)
    assert compiled.robot_quat_w.shape[1:] == (5, 4)
    assert compiled.robot_pos_w[:, 0, 2].min() < spec.pelvis_rest_z_m - 0.06
    assert compiled.robot_pos_w[:, 0, 2].min() >= spec.min_pelvis_z_m

    # Excessive speed rejected
    too_fast = [
        {"t": 0.0},
        {"t": 0.05, "left_wrist": {"delta": [0.40, 0.0, 0.30]}},
    ]
    with pytest.raises(ValueError, match="exceeds limit"):
        compile_keyframes(too_fast, current_state=state, spec=spec, lead_in_s=0.0)

    # Pelvis too low rejected
    too_low = [
        {"t": 0.0},
        {"t": 1.0, "pelvis": {"delta": [0.0, 0.0, -0.60]}},
    ]
    with pytest.raises(ValueError, match="below q1 safe minimum"):
        compile_keyframes(too_low, current_state=state, spec=spec)

    # Both ankles simultaneously airborne for > 0.15s rejected
    flying = [
        {"t": 0.0},
        {
            "t": 0.5,
            "left_ankle": {"delta": [0.0, 0.0, 0.25]},
            "right_ankle": {"delta": [0.0, 0.0, 0.25]},
        },
        {
            "t": 1.0,
            "left_ankle": {"delta": [0.0, 0.0, 0.25]},
            "right_ankle": {"delta": [0.0, 0.0, 0.25]},
        },
    ]
    with pytest.raises(ValueError, match="airborne simultaneously"):
        compile_keyframes(flying, current_state=state, spec=spec)

    # Dense JSON trajectory file loading
    dense_path = tmp_path / "wave.json"
    dense_pos = np.repeat(np.asarray(state["neutral_local_pos"])[None], 25, axis=0)
    dense_path.write_text(
        json.dumps({"robot_pos_local": dense_pos.tolist()}), encoding="utf-8"
    )
    loaded = load_dense_trajectory_file(dense_path, current_state=state, spec=spec)
    assert loaded.num_steps > 25
    assert (
        validate_trajectory_safety(loaded.robot_pos_w, loaded.robot_quat_w, spec) == []
    )


def test_mimic_onnx_feature_shapes_and_bumi_elbow_sign():
    # Minimal metadata mimicking Bumi (21 native joints, elbow sign = -1)
    perm = [
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        0,
        -1,
        -1,
        1,
        2,
        3,
        4,
        -1,
        -1,
        -1,
        5,
        6,
        7,
        8,
        -1,
        -1,
        -1,
    ]
    sign = [1.0] * CANONICAL_ACTION_DIM
    sign[18] = -1.0
    sign[25] = -1.0
    meta = MimicMetadata(
        robot="bumi",
        iteration=40000,
        control_hz=50,
        physics_timestep=0.002,
        physics_decimation=10,
        history_length=10,
        imu_body="base_link",
        anchor_body="waist_yaw_link",
        native_joint_order=tuple(f"j{i}" for i in range(21)),
        canonical_joint_order=tuple(f"c{i}" for i in range(29)),
        joint_mask=np.array([p >= 0 for p in perm], dtype=np.float32),
        perm=np.array(perm, dtype=np.int64),
        sign=np.array(sign, dtype=np.float32),
        offset=np.zeros(29, dtype=np.float32),
        default_canonical_joint_pos=np.zeros(29, dtype=np.float32),
        native_default_joint_pos=np.zeros(21, dtype=np.float32),
        native_action_scale=np.full(21, 0.25, dtype=np.float32),
        native_kp=np.ones(21, dtype=np.float32),
        native_kd=np.ones(21, dtype=np.float32),
        native_effort=np.ones(21, dtype=np.float32),
    )

    act = np.zeros(29, dtype=np.float32)
    act[18] = 1.0  # left elbow canonical +1 -> native slot 4 should be -0.25
    act[25] = 2.0  # right elbow canonical +2 -> native slot 8 should be -0.50
    target = meta.canonical_action_to_native_target(act)
    assert np.isclose(target[4], -0.25)
    assert np.isclose(target[8], -0.50)

    # NaN guard rejects non-finite action
    bad = np.zeros(29, dtype=np.float32)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        meta.canonical_action_to_native_target(bad)

    # Observation history & goal/feedback shapes
    buf = ObsHistoryBuffer(meta)
    obs = buf.reset(
        np.zeros(21, dtype=np.float32),
        np.zeros(21, dtype=np.float32),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
    )
    assert obs.shape == (1, 930)

    pos_w = np.zeros((GOAL_K, 5, 3), dtype=np.float64)
    quat_w = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (GOAL_K, 5, 1))
    h_pos, h_quat = transport_robot_five_to_smpl(pos_w, quat_w)
    goal_h, heading = build_human_goal_features(
        h_pos, h_quat, np.array([1.0, 0.0, 0.0, 0.0])
    )
    assert goal_h.shape == (1, GOAL_HUMAN_DIM)
    assert heading.shape == (1, HUMAN_HEADING_DIM)

    fb = build_ref_feedback(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros((4, 3)),
        np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (4, 1)),
        np.zeros((4, 4, 3)),
        np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (4, 4, 1)),
    )
    assert fb.shape == (1, REF_FEEDBACK_DIM)
    assert np.all(fb[0, 144:] == 1.0)


def test_toolkit_head_only_camera_and_tool_dispatch(tmp_path):
    backend = _FakeHumanoidBackend("q1")
    facade = WamMimicEnvFacade(
        backend,
        {"embodiment": "q1", "backend": "sim", "seed": 0},
        task_language="Make a heart gesture",
    )
    # Non-head cameras are strictly rejected
    with pytest.raises(ValueError, match="only onboard 'head' camera"):
        facade.render_camera("overview")
    with pytest.raises(ValueError, match="only onboard 'head' camera"):
        facade.get_camera_meta("third_person")

    client = WamMimicEnvClient(
        _DirectRpcAdapter(facade),
        expected_meta={"embodiment": "q1", "backend": "sim", "seed": 0},
    )
    toolkit = WamMimicToolkit(
        env=client,
        embodiment="q1",
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        output_dir=tmp_path / "out",
    )
    try:
        v0 = toolkit.view_env_state(0)
        assert v0.data["step"] == 0
        assert v0.data["artifacts"] == ["head.png"]
        assert len(v0.images) == 1

        # Dry-run validate
        val = toolkit.validate_5pt_trajectory(
            keyframes=[
                {"t": 0.0},
                {
                    "t": 1.0,
                    "left_wrist": {"delta": [0.10, -0.14, 0.40]},
                    "right_wrist": {"delta": [0.10, 0.14, 0.40]},
                },
            ],
            return_to_neutral=True,
        )
        assert val.data["valid"] is True

        # Execute via Toolkit.execute_tool so post-action capture runs
        exec_res = toolkit.execute_tool(
            "execute_5pt_trajectory",
            {
                "keyframes": [
                    {"t": 0.0},
                    {
                        "t": 1.0,
                        "left_wrist": {"delta": [0.10, -0.14, 0.40]},
                        "right_wrist": {"delta": [0.10, 0.14, 0.40]},
                    },
                ],
                "return_to_neutral": True,
                "trajectory_id": "heart",
            },
        )
        assert exec_res.data["execution_summary"]["survived"] is True
        assert set(exec_res.data["artifacts"]) == {"head.png", "head_sequence.png"}
        assert len(exec_res.images) == 2
        assert len(backend.executed_trajectories) == 1
        assert toolkit.solved() is True
    finally:
        toolkit.close()


@pytest.mark.parametrize("embodiment", ("q1", "bumi"))
def test_real_robot_api_backend_protocol(monkeypatch, embodiment):
    buf = io.BytesIO()
    Image.fromarray(np.full((16, 24, 3), 80, dtype=np.uint8)).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    calls: list[tuple[str, str]] = []
    pelvis_z = get_embodiment_spec(embodiment).pelvis_rest_z_m

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/meta":
            return httpx.Response(
                200, json={"embodiment": embodiment, "control_hz": 50}
            )
        if request.url.path == "/v1/state":
            return httpx.Response(
                200,
                json={
                    "embodiment": embodiment,
                    "fallen": False,
                    "pelvis_z_m": pelvis_z,
                    "control_step": 10,
                },
            )
        if request.url.path == "/v1/execute_5pt":
            body = json.loads(request.content.decode("utf-8"))
            assert body["embodiment"] == embodiment
            assert body["fps"] == 50
            return httpx.Response(
                200,
                json={
                    "state": {
                        "embodiment": embodiment,
                        "fallen": False,
                        "pelvis_z_m": pelvis_z,
                    },
                    "summary": {
                        "survived": True,
                        "executed_steps": len(body["robot_pos_w"]),
                    },
                    "head_frames_b64": [img_b64],
                    "terminated": False,
                    "truncated": False,
                },
            )
        if request.url.path == "/v1/camera/head":
            return httpx.Response(
                200,
                json={"image_b64": img_b64, "meta": {"camera_name": "head"}},
            )
        if request.url.path == "/v1/motion":
            return httpx.Response(
                200,
                json={
                    "state": {"embodiment": embodiment, "fallen": False},
                    "summary": {"survived": True},
                    "head_frames_b64": [img_b64],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_client = httpx.Client

    def _patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", _patched_client)
    backend = RealRobotApiBackend(embodiment, api_url="http://robot.local:8080")
    try:
        state = backend.reset()
        assert state["backend"] == "real"
        assert state["embodiment"] == embodiment
        res = backend.execute_5pt_trajectory(
            np.zeros((5, 5, 3), dtype=np.float32),
            np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (5, 5, 1)),
            trajectory_id=f"test_real_{embodiment}",
        )
        assert res["summary"]["survived"] is True
        assert res["head_frames"][0].shape == (16, 24, 3)
        assert backend.render_camera("head").shape == (16, 24, 3)
        with pytest.raises(ValueError, match="only onboard 'head' camera"):
            backend.render_camera("external")
    finally:
        backend.close()
    assert ("POST", "/v1/execute_5pt") in calls


@pytest.mark.parametrize("embodiment", ("q1", "bumi"))
def test_bundled_heart_reference_loads_and_passes_safety(embodiment):
    from pathlib import Path

    heart_path = (
        Path(__file__).resolve().parents[4]
        / "robots"
        / "wammimic"
        / "assets"
        / "motions"
        / f"{embodiment}_heart.json"
    )
    assert heart_path.is_file()
    backend = _FakeHumanoidBackend(embodiment)
    state = backend.reset()
    spec = get_embodiment_spec(embodiment)
    compiled = load_dense_trajectory_file(heart_path, current_state=state, spec=spec)
    assert compiled.num_steps > 150
    assert compiled.robot_pos_w.shape[1:] == (5, 3)


def test_webrtc_preview_app_endpoints_and_sdp_offer():
    import asyncio

    from aiortc import RTCPeerConnection
    from fastapi.testclient import TestClient

    from robots.wammimic.webrtc_preview import PreviewState, create_preview_app

    state = PreviewState("q1")
    state.publish(
        np.full((540, 960, 3), 64, dtype=np.uint8),
        {"sim_time_s": 1.2, "pelvis_z_m": 0.42, "torso_tilt_deg": 1.5, "fallen": False},
    )
    app = create_preview_app(state)
    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "RTCPeerConnection" in html_resp.text

        tel = client.get("/telemetry").json()
        assert tel["embodiment"] == "q1"
        assert tel["frame_id"] == 1
        assert tel["webrtc_available"] is True

        cam = client.post("/camera", json={"preset": "side"}).json()
        assert cam["azimuth"] == 90.0

        async def _make_offer() -> dict[str, str]:
            pc = RTCPeerConnection()
            pc.addTransceiver("video", direction="recvonly")
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            payload = {
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
            }
            await pc.close()
            return payload

        offer_payload = asyncio.run(_make_offer())
        ans_resp = client.post("/offer", json=offer_payload)
        assert ans_resp.status_code == 200
        ans = ans_resp.json()
        assert ans["type"] == "answer"
        assert "m=video" in ans["sdp"]

    # Validate CLI rejects --preview-port with --backend real
    spec = get_robot_spec("wammimic")
    parser = argparse.ArgumentParser()
    spec.add_cli_args(parser, False)
    bad = parser.parse_args(
        [
            "--backend",
            "real",
            "--robot-api-url",
            "http://127.0.0.1:9000",
            "--preview-port",
            "8081",
            "--task",
            "stand",
        ]
    )
    with pytest.raises(ValueError, match="only supported with --backend sim"):
        spec.validate_args(bad)


def test_dashboard_live_preview_proxy_and_snapshot(tmp_path):
    from fastapi.testclient import TestClient

    from robots.wammimic.robot_spec import WAMMIMIC_DASHBOARD_SPEC
    from robots.wammimic.webrtc_preview import PreviewState, WebRtcPreviewServer
    from rpent.dashboard.events import LivePreviewEvent
    from rpent.dashboard.server import DashboardServer
    from rpent.dashboard.state import DashboardState
    from rpent.utils.daemon import pick_free_port

    dash_state = DashboardState(
        output_dir=tmp_path,
        dashboard_spec=WAMMIMIC_DASHBOARD_SPEC,
    )
    assert dash_state.snapshot()["live_preview"]["available"] is False

    preview_port = pick_free_port()
    preview_state = PreviewState("q1")
    preview_state.publish(
        np.full((540, 960, 3), 90, dtype=np.uint8),
        {"sim_time_s": 0.5, "pelvis_z_m": 0.42, "torso_tilt_deg": 0.8, "fallen": False},
    )
    preview_server = WebRtcPreviewServer(
        preview_state, host="127.0.0.1", port=preview_port
    )
    preview_server.start()
    try:
        dash_state.emit(
            LivePreviewEvent(url=f"http://127.0.0.1:{preview_port}", label="3D 实时")
        )
        snap = dash_state.snapshot()
        assert snap["live_preview"] == {"available": True, "label": "3D 实时"}

        dash_server = DashboardServer(state=dash_state, host="127.0.0.1", port=0)
        with TestClient(dash_server._build_app()) as client:
            tel = client.get("/api/session/live-preview/telemetry")
            assert tel.status_code == 200
            assert tel.json()["embodiment"] == "q1"

            cam = client.post(
                "/api/session/live-preview/camera", json={"preset": "front"}
            )
            assert cam.status_code == 200
            assert cam.json()["azimuth"] == 180.0
    finally:
        preview_server.stop()
