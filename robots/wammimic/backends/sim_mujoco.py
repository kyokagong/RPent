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

"""Standalone MuJoCo + ONNX Runtime 50 Hz simulation backend for Q1 and Bumi."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from robots.wammimic.backends.base import HumanoidBackend
from robots.wammimic.embodiments import (
    FIVE_POINT_NAMES,
    EmbodimentSpec,
    get_embodiment_spec,
    resolve_model_dir,
    resolve_xml_path,
)
from robots.wammimic.mimic_onnx import (
    GOAL_K,
    REF_FRAMES,
    MimicOnnxPolicy,
    ObsHistoryBuffer,
    build_human_goal_features,
    build_ref_feedback,
    quat_apply,
    quat_apply_inverse,
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_matrix,
    transport_robot_five_to_smpl,
    yaw_quat,
)
from rpent.utils.logging import get_logger

logger = get_logger("wammimic.sim")


def _extract_yaw_rad(quat_wxyz: np.ndarray) -> float:
    """Compute yaw angle around +Z in radians from a wxyz quaternion."""
    m = quat_to_matrix(quat_wxyz)
    return float(math.atan2(m[1, 0], m[0, 0]))


def _extract_tilt_deg(quat_wxyz: np.ndarray) -> float:
    """Compute angle in degrees between body +Z axis and world +Z axis."""
    m = quat_to_matrix(quat_wxyz)
    cos_theta = float(np.clip(m[2, 2], -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


class SimMujocoBackend(HumanoidBackend):
    """50 Hz MuJoCo simulator controlled by the exported Mimic ONNX policy.

    Only the onboard ``head`` camera is exposed through ``render_camera`` and
    ``get_camera_meta`` to preserve sim-to-real observation parity.
    """

    def __init__(
        self,
        embodiment: str,
        *,
        model_root: str | Path | None = None,
        asset_root: str | Path | None = None,
        seed: int = 0,
        settle_s: float = 0.5,
        max_episode_steps: int = 3000,
        preview_state: Any | None = None,
        realtime_pacing: bool | None = None,
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        self.spec: EmbodimentSpec = get_embodiment_spec(embodiment)
        self.seed = int(seed)
        self.settle_s = float(settle_s)
        self.max_episode_steps = int(max_episode_steps)
        self._preview_state = preview_state
        self._realtime_pacing = (
            bool(realtime_pacing)
            if realtime_pacing is not None
            else (preview_state is not None)
        )
        self._preview_renderer: Any | None = None
        self._preview_camera: Any | None = None
        self._last_preview_cam_ver = -1
        self._last_trajectory_id = ""

        self.model_dir = resolve_model_dir(self.spec.name, model_root)
        self.xml_path = resolve_xml_path(self.spec.name, asset_root)
        self.policy = MimicOnnxPolicy(self.model_dir)
        self.metadata = self.policy.metadata
        if self.metadata.robot != self.spec.name:
            raise ValueError(
                f"ONNX metadata robot {self.metadata.robot!r} does not match "
                f"requested embodiment {self.spec.name!r}"
            )

        self.mj_model = self._build_mujoco_model()
        self.mj_data = mujoco.MjData(self.mj_model)
        self._renderer: Any | None = None

        self._root_body_id = int(self.mj_model.body(self.spec.root_body).id)
        self._anchor_body_id = int(self.mj_model.body(self.spec.anchor_body).id)
        self._imu_body_id = int(self.mj_model.body(self.spec.imu_body).id)
        self._five_body_ids = tuple(
            int(self.mj_model.body(name).id) for name in self.spec.five_point_bodies
        )
        self._head_cam_id = int(self.mj_model.camera("head").id)

        # Native joint addresses in metadata.native_joint_order
        self._joint_qpos_adr = np.array(
            [
                int(self.mj_model.jnt_qposadr[self.mj_model.joint(name).id])
                for name in self.metadata.native_joint_order
            ],
            dtype=np.int64,
        )
        self._joint_dof_adr = np.array(
            [
                int(self.mj_model.jnt_dofadr[self.mj_model.joint(name).id])
                for name in self.metadata.native_joint_order
            ],
            dtype=np.int64,
        )
        self._actuator_ids = np.array(
            [
                int(self.mj_model.actuator(f"pd_{name}").id)
                for name in self.metadata.native_joint_order
            ],
            dtype=np.int64,
        )

        # Compute exact neutral 5-point local offsets from FK at neutral pose
        self._obs_history = ObsHistoryBuffer(self.metadata)
        self._total_control_steps = 0
        self._fallen = False
        self._fall_reason: str | None = None
        self._neutral_local_pos, self._neutral_local_quat = self._compute_neutral_fk()

    def _build_mujoco_model(self) -> Any:
        mujoco = self._mujoco
        spec = mujoco.MjSpec.from_file(str(self.xml_path))
        spec.option.timestep = self.metadata.physics_timestep

        # Inject rigid hand frames (e.g., Bumi l_hand_frame / r_hand_frame)
        for frame_name, parent_name, pos in self.spec.rigid_hand_frames:
            parent_body = spec.body(parent_name)
            parent_body.add_body(name=frame_name, pos=list(pos))

        # Inject ground plane & visual reference landmarks so head camera sees motion clearly
        has_floor = any(
            g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms
        )
        if not has_floor:
            tex = spec.add_texture(
                name="wammimic_floor_tex",
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                rgb1=[0.42, 0.44, 0.47],
                rgb2=[0.28, 0.30, 0.33],
                width=256,
                height=256,
            )
            mat = spec.add_material(
                name="wammimic_floor_mat",
                texrepeat=[1.0, 1.0],
                reflectance=0.05,
            )
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
            spec.worldbody.add_geom(
                name="wammimic_floor",
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=[0.0, 0.0, 0.0],
                size=[0.0, 0.0, 0.05],
                material=mat.name,
                contype=1,
                conaffinity=1,
                condim=3,
                friction=[0.6, 0.005, 0.0001],
            )
        else:
            for g in spec.worldbody.geoms:
                if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                    g.contype = 1
                    g.conaffinity = 1
                    g.condim = 3
                    g.friction = [0.6, 0.005, 0.0001]

        # Add distant non-colliding lighting and distance markers for head-camera depth cues
        spec.worldbody.add_light(
            name="wammimic_key_light",
            pos=[2.0, -2.0, 4.0],
            dir=[-0.4, 0.4, -1.0],
            diffuse=[0.8, 0.8, 0.8],
            specular=[0.2, 0.2, 0.2],
        )
        # Non-colliding visual reference markers at 2.5m forward/left/right
        marker_specs = (
            (
                "landmark_front_center",
                [2.5, 0.0, 0.45],
                [0.04, 0.04, 0.45],
                [0.85, 0.25, 0.20, 1.0],
            ),
            (
                "landmark_front_left",
                [2.5, 1.0, 0.45],
                [0.04, 0.04, 0.45],
                [0.20, 0.72, 0.35, 1.0],
            ),
            (
                "landmark_front_right",
                [2.5, -1.0, 0.45],
                [0.04, 0.04, 0.45],
                [0.20, 0.45, 0.88, 1.0],
            ),
        )
        for name, pos, size, rgba in marker_specs:
            spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )

        # Configure foot & body collision properties to match training
        foot_re = re.compile(self.spec.foot_geom_regex)
        self._configure_collisions(spec, foot_re)

        # Configure joint armature and built-in position PD actuators matching metadata.json
        for jnt in spec.joints:
            if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            for pat, arm_val in self.spec.armature.items():
                if re.fullmatch(pat, jnt.name):
                    jnt.armature = float(arm_val)
                    break

        for idx, jname in enumerate(self.metadata.native_joint_order):
            kp = float(self.metadata.native_kp[idx])
            kd = float(self.metadata.native_kd[idx])
            effort = float(self.metadata.native_effort[idx])
            act = spec.add_actuator(name=f"pd_{jname}", target=jname)
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = kp
            act.biasprm[0] = 0.0
            act.biasprm[1] = -kp
            act.biasprm[2] = -kd
            act.forcelimited = True
            act.forcerange = [-effort, effort]

        # Inject onboard head camera (the sole visual observation exposed to the Agent)
        cam_cfg = self.spec.head_camera
        cam_body = spec.body(cam_cfg.body_name)
        pitch = math.radians(cam_cfg.pitch_deg)
        cam_body.add_camera(
            name="head",
            pos=list(cam_cfg.pos),
            fovy=cam_cfg.fovy_deg,
            xyaxes=[0.0, -1.0, 0.0, math.sin(pitch), 0.0, math.cos(pitch)],
        )

        model = spec.compile()
        off_w = max(int(model.vis.global_.offwidth), cam_cfg.width)
        off_h = max(int(model.vis.global_.offheight), cam_cfg.height)
        if self._preview_state is not None:
            off_w = max(off_w, 960)
            off_h = max(off_h, 540)
        model.vis.global_.offwidth = off_w
        model.vis.global_.offheight = off_h
        return model

    def _configure_collisions(self, spec: Any, foot_re: re.Pattern[str]) -> None:
        if self.spec.name == "bumi":
            # Tag unnamed Bumi ankle collision geoms identically to bumi.py
            for side in ("l", "r"):
                ankle = spec.body(f"{side}_ankle_roll_link")
                for i, geom in enumerate(ankle.geoms):
                    if geom.contype != 0:
                        geom.name = f"{side}_foot_collision_{i}"

        for body in spec.bodies:
            for geom in body.geoms:
                if not geom.name:
                    continue
                if foot_re.match(geom.name):
                    geom.contype = 1
                    geom.conaffinity = 1
                    geom.condim = 3
                    geom.priority = 1
                    geom.friction = [0.6, 0.005, 0.0001]
                elif self.spec.name == "q1" and geom.name.endswith("_collision"):
                    geom.contype = 1
                    geom.conaffinity = 1
                    geom.condim = 1
                    geom.priority = 0

    def _compute_neutral_fk(self) -> tuple[np.ndarray, np.ndarray]:
        """Measure neutral 5-point poses in yaw-aligned local FLU frame from FK."""
        self._set_neutral_qpos()
        pos_w, quat_w = self._read_five_points_world()
        pelvis_xy = np.array([pos_w[0, 0], pos_w[0, 1], 0.0], dtype=np.float64)
        pelvis_yaw = yaw_quat(quat_w[0])
        local_pos = quat_apply_inverse(pelvis_yaw[None, :], pos_w - pelvis_xy[None, :])
        local_quat = quat_mul(quat_conj(pelvis_yaw)[None, :], quat_w)
        return local_pos, quat_normalize(local_quat)

    def _set_neutral_qpos(self) -> None:
        mujoco = self._mujoco
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.mj_data.qpos[:3] = np.asarray(self.spec.neutral_root_pos, dtype=np.float64)
        self.mj_data.qpos[3:7] = quat_normalize(
            np.asarray(self.spec.neutral_root_quat_wxyz, dtype=np.float64)
        )
        self.mj_data.qpos[self._joint_qpos_adr] = self.metadata.native_default_joint_pos
        self.mj_data.qvel[:] = 0.0
        self.mj_data.ctrl[self._actuator_ids] = self.metadata.native_default_joint_pos
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def _read_native_joints(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.mj_data.qpos[self._joint_qpos_adr].astype(np.float32)
        qd = self.mj_data.qvel[self._joint_dof_adr].astype(np.float32)
        return q, qd

    def _read_imu(self) -> tuple[np.ndarray, np.ndarray]:
        mujoco = self._mujoco
        quat_w = quat_normalize(self.mj_data.xquat[self._imu_body_id].copy())
        vel6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.mj_model,
            self.mj_data,
            mujoco.mjtObj.mjOBJ_BODY,
            self._imu_body_id,
            vel6,
            0,  # world-aligned orientation, angular velocity first
        )
        ang_vel_w = vel6[:3]
        return quat_w, ang_vel_w

    def _read_five_points_world(self) -> tuple[np.ndarray, np.ndarray]:
        pos_w = np.stack(
            [self.mj_data.xpos[bid].copy() for bid in self._five_body_ids], axis=0
        )
        quat_w = quat_normalize(
            np.stack(
                [self.mj_data.xquat[bid].copy() for bid in self._five_body_ids], axis=0
            )
        )
        return pos_w, quat_w

    def _check_physics_health(self) -> None:
        if not all(
            np.isfinite(arr).all()
            for arr in (
                self.mj_data.qpos,
                self.mj_data.qvel,
                self.mj_data.qacc,
                self.mj_data.ctrl,
            )
        ):
            self._fallen = True
            self._fall_reason = "nonfinite_physics_state"
            return

        pos_w, quat_w = self._read_five_points_world()
        pelvis_z = float(pos_w[0, 2])
        anchor_quat = quat_normalize(self.mj_data.xquat[self._anchor_body_id].copy())
        tilt_deg = _extract_tilt_deg(anchor_quat)
        if pelvis_z < self.spec.fall_pelvis_z_m:
            self._fallen = True
            self._fall_reason = f"pelvis_height_below_threshold ({pelvis_z:.3f}m < {self.spec.fall_pelvis_z_m:.3f}m)"
        elif tilt_deg > self.spec.fall_tilt_deg:
            self._fallen = True
            self._fall_reason = f"torso_tilt_exceeded ({tilt_deg:.1f}deg > {self.spec.fall_tilt_deg:.1f}deg)"

    def _step_control_tick(
        self,
        window_pos_w: np.ndarray,
        window_quat_w: np.ndarray,
    ) -> np.ndarray:
        """Run one 50 Hz Mimic step given a 10-frame 5-point world target window."""
        mujoco = self._mujoco
        anchor_quat_w = quat_normalize(self.mj_data.xquat[self._anchor_body_id].copy())
        actual_pos_w, actual_quat_w = self._read_five_points_world()

        human_pos_w, human_quat_w = transport_robot_five_to_smpl(
            window_pos_w, window_quat_w
        )
        goal_human, human_heading = build_human_goal_features(
            human_pos_w, human_quat_w, anchor_quat_w
        )
        ref_feedback = build_ref_feedback(
            actual_pelvis_quat_w=actual_quat_w[0],
            actual_ee_pos_w=actual_pos_w[1:],
            actual_ee_quat_w=actual_quat_w[1:],
            ref_ee_pos_w=window_pos_w[:REF_FRAMES, 1:, :],
            ref_ee_quat_w=window_quat_w[:REF_FRAMES, 1:, :],
        )

        obs_input = self._obs_history.as_input()
        canonical_action = self.policy.predict_human_action(
            obs_input, goal_human, human_heading, ref_feedback
        )
        native_target = self.metadata.canonical_action_to_native_target(
            canonical_action
        )
        self.mj_data.ctrl[self._actuator_ids] = native_target

        for _ in range(self.metadata.physics_decimation):
            mujoco.mj_step(self.mj_model, self.mj_data)

        self._obs_history.record_action(canonical_action)
        native_q, native_qd = self._read_native_joints()
        imu_quat_w, imu_ang_vel_w = self._read_imu()
        self._obs_history.push(native_q, native_qd, imu_quat_w, imu_ang_vel_w)

        self._total_control_steps += 1
        self._check_physics_health()
        return canonical_action

    def get_meta(self) -> dict[str, Any]:
        return {
            "embodiment": self.spec.name,
            "backend": "sim",
            "control_hz": self.metadata.control_hz,
            "iteration": self.metadata.iteration,
            "seed": self.seed,
            "camera_names": ["head"],
        }

    def get_state(self) -> dict[str, Any]:
        if (
            self._preview_state is not None
            and self._preview_state.camera_params()[0] != self._last_preview_cam_ver
        ):
            self._publish_preview()
        pos_w, quat_w = self._read_five_points_world()
        anchor_quat = quat_normalize(self.mj_data.xquat[self._anchor_body_id].copy())
        pelvis_xy = np.array([pos_w[0, 0], pos_w[0, 1], 0.0], dtype=np.float64)
        pelvis_yaw = yaw_quat(quat_w[0])
        local_pos = quat_apply_inverse(pelvis_yaw[None, :], pos_w - pelvis_xy[None, :])
        local_quat = quat_normalize(quat_mul(quat_conj(pelvis_yaw)[None, :], quat_w))
        truncated = self._total_control_steps >= self.max_episode_steps
        return {
            "embodiment": self.spec.name,
            "backend": "sim",
            "control_step": self._total_control_steps,
            "sim_time_s": round(
                self._total_control_steps / self.metadata.control_hz, 3
            ),
            "pelvis_yaw_deg": round(math.degrees(_extract_yaw_rad(quat_w[0])), 2),
            "torso_tilt_deg": round(_extract_tilt_deg(anchor_quat), 2),
            "pelvis_z_m": round(float(pos_w[0, 2]), 4),
            "fallen": self._fallen,
            "fall_reason": self._fall_reason,
            "terminated": self._fallen,
            "truncated": truncated,
            "five_point_names": list(FIVE_POINT_NAMES),
            "five_point_pos_w": np.round(pos_w, 5).tolist(),
            "five_point_quat_w": np.round(quat_w, 5).tolist(),
            "five_point_local_pos": np.round(local_pos, 5).tolist(),
            "five_point_local_quat": np.round(local_quat, 5).tolist(),
            "neutral_local_pos": np.round(self._neutral_local_pos, 5).tolist(),
            "neutral_local_quat": np.round(self._neutral_local_quat, 5).tolist(),
        }

    def reset(self) -> dict[str, Any]:
        self._set_neutral_qpos()
        self._total_control_steps = 0
        self._fallen = False
        self._fall_reason = None
        native_q, native_qd = self._read_native_joints()
        imu_quat_w, imu_ang_vel_w = self._read_imu()
        self._obs_history.reset(native_q, native_qd, imu_quat_w, imu_ang_vel_w)

        if self.settle_s > 0.0:
            self.stand_neutral(duration_s=self.settle_s, capture_frames=0)
            # Reset episode step counter after initial settle while keeping settled pose
            self._total_control_steps = 0
        self._publish_preview("reset")
        return self.get_state()

    def stand_neutral(
        self,
        duration_s: float = 1.0,
        *,
        capture_frames: int = 2,
    ) -> dict[str, Any]:
        steps = max(1, int(round(float(duration_s) * self.metadata.control_hz)))
        pos_w, quat_w = self._read_five_points_world()
        pelvis_xy = np.array([pos_w[0, 0], pos_w[0, 1], 0.0], dtype=np.float64)
        pelvis_yaw = yaw_quat(quat_w[0])
        target_pos = (
            quat_apply(pelvis_yaw[None, :], self._neutral_local_pos)
            + pelvis_xy[None, :]
        )
        target_quat = quat_normalize(
            quat_mul(pelvis_yaw[None, :], self._neutral_local_quat)
        )
        traj_pos = np.repeat(target_pos[None, :, :], steps, axis=0)
        traj_quat = np.repeat(target_quat[None, :, :], steps, axis=0)
        return self.execute_5pt_trajectory(
            traj_pos,
            traj_quat,
            trajectory_id="stand_neutral",
            return_to_neutral=False,
            capture_frames=capture_frames,
        )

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
        quat = quat_normalize(np.asarray(robot_quat_w, dtype=np.float64))
        if pos.ndim != 3 or pos.shape[1:] != (5, 3) or len(pos) == 0:
            raise ValueError(
                f"Expected robot_pos_w [T, 5, 3] with T>=1, got {pos.shape}"
            )
        if quat.shape != (len(pos), 5, 4):
            raise ValueError(
                f"Expected robot_quat_w [{len(pos)}, 5, 4], got {quat.shape}"
            )

        num_steps = len(pos)
        # Pad tail by GOAL_K frames so every control step has a valid 10-frame preview
        padded_pos = np.concatenate([pos, np.repeat(pos[-1:], GOAL_K, axis=0)], axis=0)
        padded_quat = np.concatenate(
            [quat, np.repeat(quat[-1:], GOAL_K, axis=0)], axis=0
        )

        start_pos_w, start_quat_w = self._read_five_points_world()
        start_yaw = _extract_yaw_rad(start_quat_w[0])

        if capture_frames > 0:
            sample_indices = set(
                np.unique(
                    np.linspace(
                        0, num_steps - 1, min(capture_frames, num_steps), dtype=int
                    )
                ).tolist()
            )
        else:
            sample_indices = set()

        head_frames: list[np.ndarray] = []
        tracking_errs = []
        pelvis_zs = []
        ankle_zs = []
        wrist_zs = []
        wrist_gaps = []
        executed = 0
        fall_time_s: float | None = None
        control_dt = 1.0 / self.metadata.control_hz
        wall_start = time.perf_counter()

        for step_idx in range(num_steps):
            if self._fallen or self._total_control_steps >= self.max_episode_steps:
                break
            window_pos = padded_pos[step_idx : step_idx + GOAL_K]
            window_quat = padded_quat[step_idx : step_idx + GOAL_K]
            self._step_control_tick(window_pos, window_quat)
            executed += 1

            cur_pos_w, _ = self._read_five_points_world()
            err = np.linalg.norm(cur_pos_w - pos[step_idx], axis=-1)  # [5]
            tracking_errs.append(err)
            pelvis_zs.append(float(cur_pos_w[0, 2]))
            ankle_zs.append(float(max(cur_pos_w[1, 2], cur_pos_w[2, 2])))
            wrist_zs.append(float(max(cur_pos_w[3, 2], cur_pos_w[4, 2])))
            wrist_gaps.append(float(np.linalg.norm(cur_pos_w[3] - cur_pos_w[4])))

            if step_idx in sample_indices:
                head_frames.append(self.render_camera("head"))

            if self._preview_state is not None and (
                step_idx % 2 == 0 or step_idx == num_steps - 1
            ):
                self._publish_preview(trajectory_id)

            if self._fallen:
                fall_time_s = round(executed / self.metadata.control_hz, 3)
                if self._preview_state is not None:
                    self._publish_preview(trajectory_id)
                if capture_frames > 0 and (
                    not head_frames or step_idx not in sample_indices
                ):
                    head_frames.append(self.render_camera("head"))
                break

            if self._realtime_pacing and trajectory_id != "stand_neutral":
                target_wall = wall_start + executed * control_dt
                remaining = target_wall - time.perf_counter()
                if remaining > 0.0:
                    time.sleep(remaining)

        end_pos_w, end_quat_w = self._read_five_points_world()
        end_yaw = _extract_yaw_rad(end_quat_w[0])
        dyaw_rad = math.atan2(
            math.sin(end_yaw - start_yaw), math.cos(end_yaw - start_yaw)
        )
        # Net pelvis displacement expressed in start yaw frame
        start_yaw_q = yaw_quat(start_quat_w[0])
        net_disp_local = quat_apply_inverse(start_yaw_q, end_pos_w[0] - start_pos_w[0])

        err_arr = (
            np.stack(tracking_errs, axis=0)
            if tracking_errs
            else np.zeros((1, 5), dtype=np.float64)
        )
        mean_err = {
            name: round(float(err_arr[:, i].mean()), 4)
            for i, name in enumerate(FIVE_POINT_NAMES)
        }
        max_err = {
            name: round(float(err_arr[:, i].max()), 4)
            for i, name in enumerate(FIVE_POINT_NAMES)
        }

        state = self.get_state()
        summary = {
            "trajectory_id": trajectory_id,
            "requested_steps": num_steps,
            "executed_steps": executed,
            "duration_s": round(executed / self.metadata.control_hz, 3),
            "survived": not self._fallen,
            "fall_time_s": fall_time_s,
            "fall_reason": self._fall_reason,
            "pelvis_net_displacement_local_m": [
                round(float(v), 4) for v in net_disp_local
            ],
            "pelvis_dyaw_deg": round(math.degrees(dyaw_rad), 2),
            "pelvis_min_z_m": round(
                min(pelvis_zs) if pelvis_zs else float(end_pos_w[0, 2]), 4
            ),
            "pelvis_max_z_m": round(
                max(pelvis_zs) if pelvis_zs else float(end_pos_w[0, 2]), 4
            ),
            "ankle_max_z_m": round(
                max(ankle_zs)
                if ankle_zs
                else float(max(end_pos_w[1, 2], end_pos_w[2, 2])),
                4,
            ),
            "wrist_max_z_m": round(
                max(wrist_zs)
                if wrist_zs
                else float(max(end_pos_w[3, 2], end_pos_w[4, 2])),
                4,
            ),
            "wrist_min_gap_m": round(
                min(wrist_gaps)
                if wrist_gaps
                else float(np.linalg.norm(end_pos_w[3] - end_pos_w[4])),
                4,
            ),
            "mean_tracking_error_m": mean_err,
            "max_tracking_error_m": max_err,
        }
        return {
            "state": state,
            "summary": summary,
            "head_frames": head_frames,
            "terminated": bool(state["terminated"]),
            "truncated": bool(state["truncated"]),
        }

    def _publish_preview(self, trajectory_id: str = "") -> None:
        """Render a human-only 3D third-person frame to the WebRTC preview sink."""
        if self._preview_state is None:
            return
        if trajectory_id:
            self._last_trajectory_id = trajectory_id
        if self._preview_renderer is None:
            self._preview_renderer = self._mujoco.Renderer(
                self.mj_model, height=540, width=960
            )
            self._preview_camera = self._mujoco.MjvCamera()
        cam_ver, params = self._preview_state.camera_params()
        self._last_preview_cam_ver = cam_ver
        pos_w, _ = self._read_five_points_world()
        anchor_quat = quat_normalize(self.mj_data.xquat[self._anchor_body_id].copy())
        self._preview_camera.lookat[:] = [
            float(pos_w[0, 0]),
            float(pos_w[0, 1]),
            float(params.lookat_z),
        ]
        self._preview_camera.distance = float(params.distance)
        self._preview_camera.azimuth = float(params.azimuth)
        self._preview_camera.elevation = float(params.elevation)
        self._preview_renderer.update_scene(self.mj_data, camera=self._preview_camera)
        rgb = self._preview_renderer.render()
        self._preview_state.publish(
            rgb,
            {
                "sim_time_s": round(
                    self._total_control_steps / self.metadata.control_hz, 3
                ),
                "pelvis_z_m": round(float(pos_w[0, 2]), 4),
                "torso_tilt_deg": round(_extract_tilt_deg(anchor_quat), 2),
                "fallen": self._fallen,
                "trajectory_id": self._last_trajectory_id,
            },
        )

    def _ensure_renderer(self) -> Any:
        if self._renderer is None:
            cam_cfg = self.spec.head_camera
            self._renderer = self._mujoco.Renderer(
                self.mj_model, height=cam_cfg.height, width=cam_cfg.width
            )
        return self._renderer

    def render_camera(self, camera_name: str = "head") -> np.ndarray:
        if camera_name != "head":
            raise ValueError(
                f"Unsupported camera {camera_name!r}; only onboard 'head' camera is exposed"
            )
        renderer = self._ensure_renderer()
        renderer.update_scene(self.mj_data, camera="head")
        return renderer.render().copy()

    def get_camera_meta(self, camera_name: str = "head") -> dict[str, Any]:
        if camera_name != "head":
            raise ValueError(
                f"Unsupported camera {camera_name!r}; only onboard 'head' camera is exposed"
            )
        cam_cfg = self.spec.head_camera
        height, width = cam_cfg.height, cam_cfg.width
        fovy_rad = math.radians(float(self.mj_model.cam_fovy[self._head_cam_id]))
        fy = 0.5 * height / math.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * width
        cy = 0.5 * height
        cam_pos = self.mj_data.cam_xpos[self._head_cam_id].copy()
        cam_xmat = self.mj_data.cam_xmat[self._head_cam_id].reshape(3, 3).copy()
        return {
            "camera_name": "head",
            "width": width,
            "height": height,
            "fovy_deg": float(self.mj_model.cam_fovy[self._head_cam_id]),
            "intrinsics": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            "world_pos": cam_pos.tolist(),
            "world_rot": cam_xmat.tolist(),
        }

    def close(self) -> None:
        if self._preview_renderer is not None:
            try:
                self._preview_renderer.close()
            except Exception:
                logger.warning("Failed to close MuJoCo preview renderer", exc_info=True)
            self._preview_renderer = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                logger.warning("Failed to close MuJoCo renderer", exc_info=True)
            self._renderer = None
