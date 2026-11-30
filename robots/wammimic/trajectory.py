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

"""Five-point trajectory specification, safety validation, and 50 Hz compiler.

Converts sparse LLM-authored keyframes (in either canonical human scale or
direct robot-local meters) or dense 50 Hz arrays into smooth, dynamically
bounded 50 Hz robot-world 5-point trajectories for both simulation and real-robot
Mimic backends.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from robots.wammimic.embodiments import (
    CANONICAL_ARM_LENGTH_M,
    CANONICAL_LEG_HEIGHT_M,
    FIVE_POINT_NAMES,
    EmbodimentSpec,
)
from robots.wammimic.mimic_onnx import (
    quat_apply,
    quat_mul,
    quat_normalize,
    yaw_quat,
)

CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
MAX_TRAJECTORY_DURATION_S = 15.0

CoordMode = Literal["canonical_human", "robot_local"]

# Reference neutral human stance in Z-up FLU (meters) for absolute canonical_human mode.
CANONICAL_NEUTRAL_POS = np.array(
    [
        [0.0, 0.0, 0.90],  # pelvis
        [0.0, 0.11, 0.08],  # left_ankle
        [0.0, -0.11, 0.08],  # right_ankle
        [0.08, 0.24, 0.85],  # left_wrist
        [0.08, -0.24, 0.85],  # right_wrist
    ],
    dtype=np.float64,
)


class PointTarget(BaseModel):
    """Target pose for one of the 5 tracked keypoints in yaw-aligned local FLU."""

    pos: list[float] | None = Field(
        default=None,
        description="Absolute [x, y, z] position in current start-pelvis yaw-only FLU frame (meters).",
    )
    delta: list[float] | None = Field(
        default=None,
        description="Offset [dx, dy, dz] relative to the robot's standing neutral pose (meters).",
    )
    euler_deg: list[float] | None = Field(
        default=None,
        description="Optional local [roll, pitch, yaw] rotation offset in degrees relative to neutral orientation.",
    )
    quat_wxyz: list[float] | None = Field(
        default=None,
        description="Optional explicit [w, x, y, z] quaternion in start-pelvis yaw-only FLU frame.",
    )

    @model_validator(mode="after")
    def _validate_fields(self) -> PointTarget:
        if self.pos is not None and self.delta is not None:
            raise ValueError("Specify at most one of 'pos' or 'delta' per point")
        for field_name in ("pos", "delta", "euler_deg"):
            val = getattr(self, field_name)
            if val is not None:
                if len(val) != 3 or not all(math.isfinite(float(x)) for x in val):
                    raise ValueError(f"{field_name} must contain 3 finite numbers")
        if self.quat_wxyz is not None:
            if len(self.quat_wxyz) != 4 or not all(
                math.isfinite(float(x)) for x in self.quat_wxyz
            ):
                raise ValueError("quat_wxyz must contain 4 finite numbers")
            if float(np.linalg.norm(self.quat_wxyz)) < 1e-6:
                raise ValueError("quat_wxyz must have non-zero norm")
        if self.euler_deg is not None and self.quat_wxyz is not None:
            raise ValueError("Specify at most one of 'euler_deg' or 'quat_wxyz'")
        return self


class FivePointKeyframe(BaseModel):
    """One sparse keyframe along a 5-point motion trajectory."""

    t: float = Field(ge=0.0, description="Timestamp in seconds from trajectory start.")
    pelvis: PointTarget | None = None
    left_ankle: PointTarget | None = None
    right_ankle: PointTarget | None = None
    left_wrist: PointTarget | None = None
    right_wrist: PointTarget | None = None

    def get_point(self, name: str) -> PointTarget | None:
        return getattr(self, name)


@dataclass(frozen=True)
class CompiledTrajectory:
    """Validated 50 Hz 5-point trajectory in world coordinates ready for execution."""

    robot_pos_w: np.ndarray  # [T, 5, 3] float64
    robot_quat_w: np.ndarray  # [T, 5, 4] float64 wxyz
    duration_s: float
    num_steps: int
    coord_mode: str
    warnings: tuple[str, ...] = ()


def _euler_deg_to_quat_wxyz(euler_deg: list[float]) -> np.ndarray:
    rot = Rotation.from_euler("xyz", [float(v) for v in euler_deg], degrees=True)
    return quat_normalize(rot.as_quat(scalar_first=True))


def _resolve_keyframe_local_pose(
    kf: FivePointKeyframe,
    prev_pos: np.ndarray,
    prev_quat: np.ndarray,
    neutral_local_pos: np.ndarray,
    neutral_local_quat: np.ndarray,
    spec: EmbodimentSpec,
    coord_mode: CoordMode,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve one sparse keyframe into robot-local yaw-aligned 5-point pose."""
    pos = prev_pos.copy()
    quat = prev_quat.copy()

    leg_scale = (
        spec.leg_height_m / CANONICAL_LEG_HEIGHT_M
        if coord_mode == "canonical_human"
        else 1.0
    )
    arm_scale = (
        spec.arm_length_m / CANONICAL_ARM_LENGTH_M
        if coord_mode == "canonical_human"
        else 1.0
    )

    # First resolve pelvis so wrist deltas in canonical_human mode couple to pelvis motion.
    prev_pelvis_pos = prev_pos[0].copy()
    pelvis_target = kf.pelvis
    pelvis_delta_canon = np.zeros(3, dtype=np.float64)
    if pelvis_target is not None:
        if pelvis_target.delta is not None:
            pelvis_delta_canon = np.asarray(pelvis_target.delta, dtype=np.float64)
            pos[0] = neutral_local_pos[0] + pelvis_delta_canon * leg_scale
        elif pelvis_target.pos is not None:
            raw_p = np.asarray(pelvis_target.pos, dtype=np.float64)
            if coord_mode == "canonical_human":
                pelvis_delta_canon = raw_p - CANONICAL_NEUTRAL_POS[0]
                pos[0] = neutral_local_pos[0] + pelvis_delta_canon * leg_scale
            else:
                pos[0] = raw_p
        if pelvis_target.quat_wxyz is not None:
            quat[0] = quat_normalize(
                np.asarray(pelvis_target.quat_wxyz, dtype=np.float64)
            )
        elif pelvis_target.euler_deg is not None:
            quat[0] = quat_normalize(
                quat_mul(
                    neutral_local_quat[0],
                    _euler_deg_to_quat_wxyz(pelvis_target.euler_deg),
                )
            )
    else:
        pelvis_delta_canon = (pos[0] - neutral_local_pos[0]) / max(leg_scale, 1e-6)

    pelvis_delta_robot = pos[0] - neutral_local_pos[0]
    pelvis_step_delta = pos[0] - prev_pelvis_pos

    for idx, name in enumerate(FIVE_POINT_NAMES[1:], start=1):
        target = kf.get_point(name)
        is_ankle = idx in (1, 2)
        if target is None:
            # Omitted ankles stay planted on the ground; omitted wrists ride with the pelvis
            # so walking forward does not leave wrists anchored behind the robot.
            if not is_ankle:
                pos[idx] = pos[idx] + pelvis_step_delta
            continue
        if target.delta is not None:
            d = np.asarray(target.delta, dtype=np.float64)
            if is_ankle:
                pos[idx] = neutral_local_pos[idx] + d * leg_scale
            else:
                # Couple wrists to pelvis translation while scaling arm offset by arm_scale
                rel_arm_delta = (
                    d - pelvis_delta_canon if coord_mode == "canonical_human" else d
                )
                if coord_mode == "canonical_human":
                    pos[idx] = (
                        neutral_local_pos[idx]
                        + pelvis_delta_robot
                        + rel_arm_delta * arm_scale
                    )
                else:
                    pos[idx] = neutral_local_pos[idx] + d
        elif target.pos is not None:
            raw_p = np.asarray(target.pos, dtype=np.float64)
            if coord_mode == "canonical_human":
                if is_ankle:
                    pos[idx] = (
                        neutral_local_pos[idx]
                        + (raw_p - CANONICAL_NEUTRAL_POS[idx]) * leg_scale
                    )
                else:
                    d_canon = raw_p - CANONICAL_NEUTRAL_POS[idx]
                    pos[idx] = (
                        neutral_local_pos[idx]
                        + pelvis_delta_robot
                        + (d_canon - pelvis_delta_canon) * arm_scale
                    )
            else:
                pos[idx] = raw_p

        if target.quat_wxyz is not None:
            quat[idx] = quat_normalize(np.asarray(target.quat_wxyz, dtype=np.float64))
        elif target.euler_deg is not None:
            quat[idx] = quat_normalize(
                quat_mul(
                    neutral_local_quat[idx],
                    _euler_deg_to_quat_wxyz(target.euler_deg),
                )
            )

    return pos, quat


def _interpolate_poses(
    times: np.ndarray,
    positions: np.ndarray,
    quats_wxyz: np.ndarray,
    sample_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth monotone-cubic position + SLERP orientation interpolation."""
    if len(times) == 1:
        n = len(sample_times)
        return (
            np.repeat(positions, n, axis=0),
            np.repeat(quats_wxyz, n, axis=0),
        )

    out_pos = np.empty((len(sample_times), 5, 3), dtype=np.float64)
    out_quat = np.empty((len(sample_times), 5, 4), dtype=np.float64)
    for p_idx in range(5):
        for axis in range(3):
            interp = PchipInterpolator(times, positions[:, p_idx, axis])
            out_pos[:, p_idx, axis] = interp(sample_times)
        rots = Rotation.from_quat(quats_wxyz[:, p_idx, :], scalar_first=True)
        slerp = Slerp(times, rots)
        out_quat[:, p_idx, :] = quat_normalize(
            slerp(sample_times).as_quat(scalar_first=True)
        )
    return out_pos, out_quat


def validate_trajectory_safety(
    robot_pos_w: np.ndarray,
    robot_quat_w: np.ndarray,
    spec: EmbodimentSpec,
    *,
    max_duration_s: float = MAX_TRAJECTORY_DURATION_S,
) -> list[str]:
    """Validate physical feasibility of a compiled 50 Hz robot-world trajectory.

    Raises:
        ValueError: If any hard safety bound is violated, with an actionable message.

    Returns:
        List of non-fatal advisory warnings.
    """
    pos = np.asarray(robot_pos_w, dtype=np.float64)
    quat = np.asarray(robot_quat_w, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[1:] != (5, 3) or len(pos) == 0:
        raise ValueError(f"Expected robot_pos_w [T, 5, 3] with T>=1, got {pos.shape}")
    if quat.shape != (len(pos), 5, 4):
        raise ValueError(f"Expected robot_quat_w [{len(pos)}, 5, 4], got {quat.shape}")
    if not np.isfinite(pos).all() or not np.isfinite(quat).all():
        raise ValueError("Trajectory contains NaN or infinite values")

    duration_s = len(pos) * CONTROL_DT
    if duration_s > max_duration_s + 1e-6:
        raise ValueError(
            f"Compiled trajectory duration {duration_s:.2f}s exceeds limit {max_duration_s:.2f}s"
        )

    # Pelvis vertical bounds
    min_pz = float(pos[:, 0, 2].min())
    max_pz = float(pos[:, 0, 2].max())
    if min_pz < spec.min_pelvis_z_m:
        raise ValueError(
            f"Pelvis height drops to {min_pz:.3f}m, below {spec.name} safe minimum "
            f"{spec.min_pelvis_z_m:.3f}m; reduce squat depth"
        )
    if max_pz > spec.max_pelvis_z_m:
        raise ValueError(
            f"Pelvis height reaches {max_pz:.3f}m, above {spec.name} standing limit "
            f"{spec.max_pelvis_z_m:.3f}m"
        )

    # Ankle floor clearance and simultaneous flight check
    ankle_floor_min = spec.ankle_rest_z_m - 0.025
    for idx, label in ((1, "left_ankle"), (2, "right_ankle")):
        az = float(pos[:, idx, 2].min())
        if az < ankle_floor_min:
            raise ValueError(
                f"{label} z={az:.3f}m goes below floor clearance {ankle_floor_min:.3f}m"
            )
    both_airborne = (pos[:, 1, 2] > spec.ankle_rest_z_m + 0.045) & (
        pos[:, 2, 2] > spec.ankle_rest_z_m + 0.045
    )
    if np.any(both_airborne):
        max_run = 0
        cur_run = 0
        for flag in both_airborne:
            cur_run = cur_run + 1 if flag else 0
            max_run = max(max_run, cur_run)
        if max_run * CONTROL_DT > 0.15:
            raise ValueError(
                f"Both ankles are airborne simultaneously for {max_run * CONTROL_DT:.2f}s (>0.15s); "
                "keep at least one stance foot planted during stepping"
            )

    # Wrist reachability relative to pelvis
    for idx, label in ((3, "left_wrist"), (4, "right_wrist")):
        reach = np.linalg.norm(pos[:, idx, :] - pos[:, 0, :], axis=-1)
        max_reach = float(reach.max())
        if max_reach > spec.max_wrist_reach_m:
            raise ValueError(
                f"{label} reaches {max_reach:.3f}m from pelvis, exceeding {spec.name} "
                f"reach limit {spec.max_wrist_reach_m:.3f}m"
            )

    # Linear speed limit
    warnings: list[str] = []
    if len(pos) > 1:
        speeds = np.linalg.norm(np.diff(pos, axis=0), axis=-1) / CONTROL_DT  # [T-1, 5]
        peak_speed = float(speeds.max())
        if peak_speed > spec.max_linear_speed_mps:
            t_idx, p_idx = np.unravel_index(int(np.argmax(speeds)), speeds.shape)
            raise ValueError(
                f"{FIVE_POINT_NAMES[p_idx]} speed {peak_speed:.2f}m/s at t={t_idx * CONTROL_DT:.2f}s "
                f"exceeds limit {spec.max_linear_speed_mps:.2f}m/s; spread keyframe timestamps further apart"
            )
        if peak_speed > 0.8 * spec.max_linear_speed_mps:
            warnings.append(
                f"High peak speed ({peak_speed:.2f}m/s); slower transitions improve bipedal tracking"
            )

    return warnings


def compile_keyframes(
    keyframes: list[dict[str, Any] | FivePointKeyframe],
    *,
    current_state: dict[str, Any],
    spec: EmbodimentSpec,
    coord_mode: CoordMode = "canonical_human",
    lead_in_s: float = 0.3,
    hold_out_s: float = 0.4,
    return_to_neutral: bool = False,
) -> CompiledTrajectory:
    """Compile sparse 5-point keyframes into a validated 50 Hz world trajectory.

    Args:
        keyframes: Ordered sequence of sparse keyframes with non-decreasing ``t``.
        current_state: State dict returned by ``HumanoidBackend.get_state()``.
        spec: Target embodiment specification.
        coord_mode: ``'canonical_human'`` (default, auto-scaled) or ``'robot_local'``.
        lead_in_s: Smooth transition duration from current measured pose to keyframe 0.
        hold_out_s: Duration to hold the final pose (or return to neutral) at the tail.
        return_to_neutral: If True, smoothly return to upright neutral stance at the
            final pelvis XY/yaw during the tail transition.

    Returns:
        ``CompiledTrajectory`` ready for ``HumanoidBackend.execute_5pt_trajectory``.
    """
    if not keyframes:
        raise ValueError("keyframes must contain at least one keyframe")
    if lead_in_s < 0.0 or hold_out_s < 0.0:
        raise ValueError("lead_in_s and hold_out_s must be non-negative")

    parsed = [
        kf
        if isinstance(kf, FivePointKeyframe)
        else FivePointKeyframe.model_validate(kf)
        for kf in keyframes
    ]
    for i in range(1, len(parsed)):
        if parsed[i].t <= parsed[i - 1].t:
            raise ValueError(
                f"Keyframe timestamps must be strictly increasing; "
                f"keyframe {i} has t={parsed[i].t} <= {parsed[i - 1].t}"
            )

    cur_pos_w = np.asarray(current_state["five_point_pos_w"], dtype=np.float64)
    cur_quat_w = quat_normalize(
        np.asarray(current_state["five_point_quat_w"], dtype=np.float64)
    )
    neutral_local_pos = np.asarray(current_state["neutral_local_pos"], dtype=np.float64)
    neutral_local_quat = quat_normalize(
        np.asarray(current_state["neutral_local_quat"], dtype=np.float64)
    )

    # Start anchor frame: current robot pelvis XY (z=0) and pure yaw orientation
    anchor_xy = np.array([cur_pos_w[0, 0], cur_pos_w[0, 1], 0.0], dtype=np.float64)
    anchor_yaw = yaw_quat(cur_quat_w[0])

    # Resolve each keyframe in anchor-local frame, starting from neutral stance
    prev_local_pos = neutral_local_pos.copy()
    prev_local_quat = neutral_local_quat.copy()
    kf_times: list[float] = []
    kf_pos_w: list[np.ndarray] = []
    kf_quat_w: list[np.ndarray] = []

    t_offset = float(lead_in_s)
    if t_offset > 0.0:
        kf_times.append(0.0)
        kf_pos_w.append(cur_pos_w.copy())
        kf_quat_w.append(cur_quat_w.copy())

    for kf in parsed:
        local_pos, local_quat = _resolve_keyframe_local_pose(
            kf,
            prev_local_pos,
            prev_local_quat,
            neutral_local_pos,
            neutral_local_quat,
            spec,
            coord_mode,
        )
        prev_local_pos, prev_local_quat = local_pos, local_quat

        world_pos = quat_apply(anchor_yaw[None, :], local_pos) + anchor_xy[None, :]
        world_quat = quat_normalize(quat_mul(anchor_yaw[None, :], local_quat))
        t_val = t_offset + float(kf.t)
        if kf_times and t_val <= kf_times[-1] + 1e-6:
            # Replace duplicate t=0 when lead_in_s==0
            kf_pos_w[-1] = world_pos
            kf_quat_w[-1] = world_quat
        else:
            kf_times.append(t_val)
            kf_pos_w.append(world_pos)
            kf_quat_w.append(world_quat)

    if return_to_neutral:
        end_pos = kf_pos_w[-1]
        end_quat = kf_quat_w[-1]
        end_xy = np.array([end_pos[0, 0], end_pos[0, 1], 0.0], dtype=np.float64)
        end_yaw = yaw_quat(end_quat[0])
        neutral_end_pos = (
            quat_apply(end_yaw[None, :], neutral_local_pos) + end_xy[None, :]
        )
        neutral_end_quat = quat_normalize(
            quat_mul(end_yaw[None, :], neutral_local_quat)
        )
        return_dur = max(0.5, float(hold_out_s))
        kf_times.append(kf_times[-1] + return_dur)
        kf_pos_w.append(neutral_end_pos)
        kf_quat_w.append(neutral_end_quat)
        if hold_out_s > 0.0:
            kf_times.append(kf_times[-1] + 0.3)
            kf_pos_w.append(neutral_end_pos.copy())
            kf_quat_w.append(neutral_end_quat.copy())
    elif hold_out_s > 0.0:
        kf_times.append(kf_times[-1] + float(hold_out_s))
        kf_pos_w.append(kf_pos_w[-1].copy())
        kf_quat_w.append(kf_quat_w[-1].copy())

    total_t = kf_times[-1]
    num_steps = max(1, int(round(total_t * CONTROL_HZ)) + 1)
    sample_times = np.linspace(0.0, total_t, num_steps, dtype=np.float64)

    pos_arr = np.stack(kf_pos_w, axis=0)
    quat_arr = np.stack(kf_quat_w, axis=0)
    dense_pos, dense_quat = _interpolate_poses(
        np.asarray(kf_times, dtype=np.float64), pos_arr, quat_arr, sample_times
    )
    warnings = validate_trajectory_safety(dense_pos, dense_quat, spec)
    return CompiledTrajectory(
        robot_pos_w=dense_pos,
        robot_quat_w=dense_quat,
        duration_s=round(len(dense_pos) * CONTROL_DT, 3),
        num_steps=len(dense_pos),
        coord_mode=coord_mode,
        warnings=tuple(warnings),
    )


def load_dense_trajectory_file(
    file_path: str | Path,
    *,
    current_state: dict[str, Any],
    spec: EmbodimentSpec,
    lead_in_s: float = 0.3,
) -> CompiledTrajectory:
    """Load a dense 50 Hz 5-point trajectory from JSON or NPZ and anchor it to current pose.

    Supported formats:
    - JSON with ``robot_pos_local`` ``[T, 5, 3]`` (optional ``robot_quat_local`` ``[T, 5, 4]``)
      or ``robot_pos_w`` ``[T, 5, 3]`` + ``robot_quat_w`` ``[T, 5, 4]``.
    - NPZ with the same keys.
    """
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {path}")
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as npz:
            payload = {k: npz[k] for k in npz.files}
    else:
        raise ValueError(f"Unsupported trajectory file format: {path.suffix!r}")

    cur_pos_w = np.asarray(current_state["five_point_pos_w"], dtype=np.float64)
    cur_quat_w = quat_normalize(
        np.asarray(current_state["five_point_quat_w"], dtype=np.float64)
    )
    neutral_local_quat = quat_normalize(
        np.asarray(current_state["neutral_local_quat"], dtype=np.float64)
    )
    anchor_xy = np.array([cur_pos_w[0, 0], cur_pos_w[0, 1], 0.0], dtype=np.float64)
    anchor_yaw = yaw_quat(cur_quat_w[0])

    if "robot_pos_w" in payload:
        pos_w = np.asarray(payload["robot_pos_w"], dtype=np.float64)
        quat_w = (
            quat_normalize(np.asarray(payload["robot_quat_w"], dtype=np.float64))
            if "robot_quat_w" in payload
            else np.repeat(
                quat_mul(anchor_yaw[None, :], neutral_local_quat)[None, :, :],
                len(pos_w),
                axis=0,
            )
        )
    elif "robot_pos_local" in payload:
        pos_l = np.asarray(payload["robot_pos_local"], dtype=np.float64)
        quat_l = (
            quat_normalize(np.asarray(payload["robot_quat_local"], dtype=np.float64))
            if "robot_quat_local" in payload
            else np.repeat(neutral_local_quat[None, :, :], len(pos_l), axis=0)
        )
        pos_w = quat_apply(anchor_yaw[None, None, :], pos_l) + anchor_xy[None, None, :]
        quat_w = quat_normalize(quat_mul(anchor_yaw[None, None, :], quat_l))
    else:
        raise ValueError(
            "Trajectory file must contain 'robot_pos_local' or 'robot_pos_w'"
        )

    if lead_in_s > 0.0:
        n_lead = max(2, int(round(lead_in_s * CONTROL_HZ)))
        t_lead = np.linspace(0.0, lead_in_s, n_lead, dtype=np.float64)[:-1]
        lead_pos, lead_quat = _interpolate_poses(
            np.array([0.0, lead_in_s], dtype=np.float64),
            np.stack([cur_pos_w, pos_w[0]], axis=0),
            np.stack([cur_quat_w, quat_w[0]], axis=0),
            t_lead,
        )
        pos_w = np.concatenate([lead_pos, pos_w], axis=0)
        quat_w = np.concatenate([lead_quat, quat_w], axis=0)

    warnings = validate_trajectory_safety(pos_w, quat_w, spec)
    return CompiledTrajectory(
        robot_pos_w=pos_w,
        robot_quat_w=quat_w,
        duration_s=round(len(pos_w) * CONTROL_DT, 3),
        num_steps=len(pos_w),
        coord_mode="dense_50hz",
        warnings=tuple(warnings),
    )
