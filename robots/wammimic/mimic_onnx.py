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

"""Pure-NumPy feature builders and ONNX Runtime executor for 50 Hz Mimic policies.

Implements the exact Global + Ref. five-point (`human_h10.onnx`) and full-body
motion (`motion.onnx`) contracts exported by wammimic without requiring PyTorch,
mjlab, or Warp. All quaternions use scalar-first ``[w, x, y, z]`` convention.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CANONICAL_ACTION_DIM = 29
PROPRIO_DIM = 93
HIST_LEN = 10
OBS_HISTORY_DIM = HIST_LEN * PROPRIO_DIM  # 930
GOAL_K = 10
NUM_HUMAN_SLOTS = 24
HUMAN_FIVE_SLOTS = (0, 7, 8, 20, 21)  # Pelvis, L_Ankle, R_Ankle, L_Wrist, R_Wrist
GOAL_HUMAN_DIM = GOAL_K * NUM_HUMAN_SLOTS * 9  # 2160
HUMAN_HEADING_DIM = GOAL_K * 6  # 60
REF_FRAMES = 4  # 0, 20, 40, 60 ms
REF_FEEDBACK_DIM = REF_FRAMES * 4 * 10  # 160

HUMAN_YAW_OFFSET = math.pi / 2.0
HUMAN_ROLL_OFFSET = math.pi / 2.0


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Normalize wxyz quaternion(s) along the last axis."""
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, norm, 1.0)
    out = arr / safe
    degenerate = (norm <= 1e-12)[..., 0]
    if np.any(degenerate):
        out = out.copy()
        out[degenerate] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return out


def quat_conj(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternion) of wxyz quaternion(s)."""
    arr = np.asarray(q, dtype=np.float64)
    out = arr.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of wxyz quaternion arrays with broadcasting."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) ``[..., 4]`` to rotation matrix ``[..., 3, 3]``."""
    qn = quat_normalize(q)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty((*qn.shape[:-1], 3, 3), dtype=np.float64)
    m[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[..., 0, 1] = 2.0 * (xy - wz)
    m[..., 0, 2] = 2.0 * (xz + wy)
    m[..., 1, 0] = 2.0 * (xy + wz)
    m[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[..., 1, 2] = 2.0 * (yz - wx)
    m[..., 2, 0] = 2.0 * (xz - wy)
    m[..., 2, 1] = 2.0 * (yz + wx)
    m[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) ``v`` by unit wxyz quaternion(s) ``q``."""
    m = quat_to_matrix(q)
    return np.einsum("...ij,...j->...i", m, np.asarray(v, dtype=np.float64))


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) ``v`` by inverse of unit wxyz quaternion(s) ``q``."""
    m = quat_to_matrix(q)
    return np.einsum("...ji,...j->...i", m, np.asarray(v, dtype=np.float64))


def rot6d_from_quat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) to row-major first two matrix columns ``[..., 6]``."""
    m = quat_to_matrix(q)
    return m[..., :, :2].reshape(*q.shape[:-1], 6)


def yaw_quat(q: np.ndarray) -> np.ndarray:
    """Extract pure Z-yaw wxyz quaternion from ``q`` (matching mjlab yaw_quat)."""
    qn = quat_normalize(q)
    w = qn[..., 0]
    z = qn[..., 3]
    out = np.zeros_like(qn)
    out[..., 0] = w
    out[..., 3] = z
    return quat_normalize(out)


def _smpl_rest_quat() -> np.ndarray:
    """SMPL rest offset Rz(HUMAN_YAW_OFFSET) * Rx(HUMAN_ROLL_OFFSET) in wxyz."""
    qz = np.array(
        [math.cos(HUMAN_YAW_OFFSET / 2.0), 0.0, 0.0, math.sin(HUMAN_YAW_OFFSET / 2.0)],
        dtype=np.float64,
    )
    qx = np.array(
        [
            math.cos(HUMAN_ROLL_OFFSET / 2.0),
            math.sin(HUMAN_ROLL_OFFSET / 2.0),
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    return quat_mul(qz, qx)


SMPL_REST_QUAT_WXYZ = _smpl_rest_quat()
SMPL_UNDO_QUAT_WXYZ = quat_conj(SMPL_REST_QUAT_WXYZ)


def transport_robot_five_to_smpl(
    robot_five_pos_w: np.ndarray,
    robot_five_quat_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack robot-scale 5-point world poses into 24-slot SMPL transport tensors.

    Matches ``prepare_mimic_robot_five.py:reference_five`` used during 40k mixed
    five-point training: metric positions are placed in slots ``(0, 7, 8, 20, 21)``
    and native body orientations are right-multiplied by ``Rz(pi/2) * Rx(pi/2)``.

    Args:
        robot_five_pos_w: Positions ``[K, 5, 3]`` in world FLU frame.
        robot_five_quat_w: Quaternions ``[K, 5, 4]`` (wxyz) in world FLU frame.

    Returns:
        ``(human_pos_w [K, 24, 3], human_quat_w [K, 24, 4])`` in float64.
    """
    pos = np.asarray(robot_five_pos_w, dtype=np.float64)
    quat = quat_normalize(robot_five_quat_w)
    if pos.ndim != 3 or pos.shape[1:] != (5, 3):
        raise ValueError(f"Expected robot_five_pos_w [K, 5, 3], got {pos.shape}")
    if quat.shape != (pos.shape[0], 5, 4):
        raise ValueError(f"Expected robot_five_quat_w [K, 5, 4], got {quat.shape}")

    k = pos.shape[0]
    human_pos = np.zeros((k, NUM_HUMAN_SLOTS, 3), dtype=np.float64)
    human_quat = np.zeros((k, NUM_HUMAN_SLOTS, 4), dtype=np.float64)
    human_quat[..., 0] = 1.0
    human_pos[:, HUMAN_FIVE_SLOTS, :] = pos
    human_quat[:, HUMAN_FIVE_SLOTS, :] = quat_mul(quat, SMPL_REST_QUAT_WXYZ)
    return human_pos, human_quat


def build_human_goal_features(
    human_pos_w: np.ndarray,
    human_quat_w: np.ndarray,
    robot_anchor_quat_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``goal_human [1, 2160]`` and ``human_heading [1, 60]`` for ``human_h10.onnx``.

    Args:
        human_pos_w: 24-slot human world positions ``[10, 24, 3]``.
        human_quat_w: 24-slot human world quaternions ``[10, 24, 4]`` (wxyz).
        robot_anchor_quat_w: Current measured robot anchor body quaternion ``[4]`` (wxyz).

    Returns:
        Tuple ``(goal_human [1, 2160], human_heading [1, 60])`` in float32.
    """
    pos_w = np.asarray(human_pos_w, dtype=np.float64)
    quat_w = quat_normalize(human_quat_w)
    if pos_w.shape != (GOAL_K, NUM_HUMAN_SLOTS, 3):
        raise ValueError(f"Expected human_pos_w [10, 24, 3], got {pos_w.shape}")
    if quat_w.shape != (GOAL_K, NUM_HUMAN_SLOTS, 4):
        raise ValueError(f"Expected human_quat_w [10, 24, 4], got {quat_w.shape}")

    anchor_pos0 = pos_w[0, 0]  # Pelvis slot 0 at frame 0
    anchor_yaw0 = yaw_quat(quat_w[0, 0])
    origin = np.array([anchor_pos0[0], anchor_pos0[1], 0.0], dtype=np.float64)

    rel_pos = quat_apply_inverse(anchor_yaw0[None, None, :], pos_w - origin)
    rel_quat = quat_mul(quat_conj(anchor_yaw0)[None, None, :], quat_w)
    rot6d = rot6d_from_quat(rel_quat)
    goal_human = np.concatenate([rel_pos, rot6d], axis=-1).reshape(1, GOAL_HUMAN_DIM)

    # Heading block: inv(robot_anchor_quat) * pelvis_quat_k * undo_rest
    robot_q = quat_normalize(np.asarray(robot_anchor_quat_w, dtype=np.float64))
    pelvis_q = quat_w[:, 0, :]
    rel_heading = quat_mul(
        quat_conj(robot_q)[None, :],
        quat_mul(pelvis_q, SMPL_UNDO_QUAT_WXYZ[None, :]),
    )
    human_heading = rot6d_from_quat(rel_heading).reshape(1, HUMAN_HEADING_DIM)

    return goal_human.astype(np.float32), human_heading.astype(np.float32)


def build_ref_feedback(
    actual_pelvis_quat_w: np.ndarray,
    actual_ee_pos_w: np.ndarray,
    actual_ee_quat_w: np.ndarray,
    ref_ee_pos_w: np.ndarray,
    ref_ee_quat_w: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build ``ref_feedback [1, 160]`` for Global + Ref. decoder.

    End-effector order: ``(left_ankle, right_ankle, left_wrist, right_wrist)``.
    Offsets: ``0, 20, 40, 60 ms`` (4 frames at 50 Hz).

    Args:
        actual_pelvis_quat_w: Measured pelvis/root quaternion ``[4]`` (wxyz).
        actual_ee_pos_w: Measured 4-EE world positions ``[4, 3]``.
        actual_ee_quat_w: Measured 4-EE world quaternions ``[4, 4]`` (wxyz).
        ref_ee_pos_w: Reference 4-EE world positions ``[4, 4, 3]`` (frames x EEs x 3).
        ref_ee_quat_w: Reference 4-EE world quaternions ``[4, 4, 4]`` (wxyz).
        valid_mask: Optional boolean mask ``[4, 4]`` (frames x EEs).

    Returns:
        ``ref_feedback`` array of shape ``[1, 160]`` in float32.
    """
    pelvis_q = np.asarray(actual_pelvis_quat_w, dtype=np.float64)
    act_p = np.asarray(actual_ee_pos_w, dtype=np.float64)
    act_q = np.asarray(actual_ee_quat_w, dtype=np.float64)
    ref_p = np.asarray(ref_ee_pos_w, dtype=np.float64)
    ref_q = np.asarray(ref_ee_quat_w, dtype=np.float64)

    if act_p.shape != (4, 3) or act_q.shape != (4, 4):
        raise ValueError(
            f"Expected actual EE shapes (4,3)/(4,4), got {act_p.shape}/{act_q.shape}"
        )
    if ref_p.shape != (REF_FRAMES, 4, 3) or ref_q.shape != (REF_FRAMES, 4, 4):
        raise ValueError(
            f"Expected ref EE shapes (4,4,3)/(4,4,4), got {ref_p.shape}/{ref_q.shape}"
        )

    pelvis_valid = bool(
        np.isfinite(pelvis_q).all() and float(np.sum(pelvis_q * pelvis_q)) > 0.5
    )
    act_valid = (
        np.isfinite(act_p).all(axis=-1)
        & np.isfinite(act_q).all(axis=-1)
        & (np.sum(act_q * act_q, axis=-1) > 0.5)
    )
    ref_valid = (
        np.isfinite(ref_p).all(axis=-1)
        & np.isfinite(ref_q).all(axis=-1)
        & (np.sum(ref_q * ref_q, axis=-1) > 0.5)
    )
    valid = ref_valid & act_valid[None, :] & pelvis_valid
    if valid_mask is not None:
        valid = valid & np.asarray(valid_mask, dtype=bool)

    identity = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    safe_pelvis = quat_normalize(pelvis_q) if pelvis_valid else identity
    safe_act_q = np.where(valid[..., None], act_q[None, :, :], identity)
    safe_ref_q = np.where(valid[..., None], ref_q, identity)
    diff = np.where(valid[..., None], ref_p - act_p[None, :, :], 0.0)

    pos_err = quat_apply_inverse(safe_pelvis[None, None, :], diff)
    rot_err = rot6d_from_quat(quat_mul(quat_conj(safe_act_q), safe_ref_q))
    err = np.where(valid[..., None], np.concatenate([pos_err, rot_err], axis=-1), 0.0)
    return np.concatenate(
        [err.reshape(-1), valid.reshape(-1).astype(np.float64)], axis=0
    ).astype(np.float32)[None, :]


@dataclass(frozen=True)
class MimicMetadata:
    """Parsed deployment metadata from ``metadata.json``."""

    robot: str
    iteration: int
    control_hz: int
    physics_timestep: float
    physics_decimation: int
    history_length: int
    imu_body: str
    anchor_body: str
    native_joint_order: tuple[str, ...]
    canonical_joint_order: tuple[str, ...]
    joint_mask: np.ndarray  # [29] float32
    perm: np.ndarray  # [29] int64 (-1 for absent canonical joint)
    sign: np.ndarray  # [29] float32
    offset: np.ndarray  # [29] float32
    default_canonical_joint_pos: np.ndarray  # [29] float32
    native_default_joint_pos: np.ndarray  # [N_native] float32
    native_action_scale: np.ndarray  # [N_native] float32
    native_kp: np.ndarray  # [N_native] float32
    native_kd: np.ndarray  # [N_native] float32
    native_effort: np.ndarray  # [N_native] float32

    @classmethod
    def from_json(cls, path: Path) -> MimicMetadata:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        mapping = raw["native_mapping"]
        ctrl = raw["native_control"]
        return cls(
            robot=str(raw["robot"]),
            iteration=int(raw["iteration"]),
            control_hz=int(raw["control_hz"]),
            physics_timestep=float(raw["physics_timestep"]),
            physics_decimation=int(raw["physics_decimation"]),
            history_length=int(raw["history_length"]),
            imu_body=str(raw["imu_body"]),
            anchor_body=str(raw["anchor_body"]),
            native_joint_order=tuple(raw["native_joint_order"]),
            canonical_joint_order=tuple(raw["canonical_joint_order"]),
            joint_mask=np.asarray(raw["joint_mask"], dtype=np.float32),
            perm=np.asarray(mapping["perm"], dtype=np.int64),
            sign=np.asarray(mapping["sign"], dtype=np.float32),
            offset=np.asarray(mapping["offset"], dtype=np.float32),
            default_canonical_joint_pos=np.asarray(
                raw["default_canonical_joint_pos"], dtype=np.float32
            ),
            native_default_joint_pos=np.asarray(
                ctrl["default_joint_pos"], dtype=np.float32
            ),
            native_action_scale=np.asarray(ctrl["action_scale"], dtype=np.float32),
            native_kp=np.asarray(ctrl["kp"], dtype=np.float32),
            native_kd=np.asarray(ctrl["kd"], dtype=np.float32),
            native_effort=np.asarray(ctrl["effort"], dtype=np.float32),
        )

    def native_to_canonical_joints(
        self, native_q: np.ndarray, native_qd: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map native joint positions/velocities into canonical 29-DoF slots."""
        q_nat = np.asarray(native_q, dtype=np.float32)
        qd_nat = np.asarray(native_qd, dtype=np.float32)
        q_can = np.zeros(CANONICAL_ACTION_DIM, dtype=np.float32)
        qd_can = np.zeros(CANONICAL_ACTION_DIM, dtype=np.float32)
        valid = self.perm >= 0
        idx = self.perm[valid]
        q_can[valid] = (q_nat[idx] - self.offset[valid]) * self.sign[valid]
        qd_can[valid] = qd_nat[idx] * self.sign[valid]
        return q_can, qd_can

    def canonical_action_to_native_target(
        self, canonical_action: np.ndarray
    ) -> np.ndarray:
        """Convert canonical 29D policy action to native joint position targets."""
        act = np.asarray(canonical_action, dtype=np.float32).reshape(
            CANONICAL_ACTION_DIM
        )
        if not np.isfinite(act).all():
            raise ValueError(
                "Mimic policy returned non-finite action (ref_feedback NaN guard)"
            )
        target = self.native_default_joint_pos.copy()
        valid = self.perm >= 0
        idx = self.perm[valid]
        target[idx] = (
            self.native_default_joint_pos[idx]
            + self.sign[valid] * act[valid] * self.native_action_scale[idx]
        )
        return target


class ObsHistoryBuffer:
    """Fixed-length oldest-first proprioceptive history ``[1, 930]``."""

    def __init__(self, metadata: MimicMetadata) -> None:
        self._meta = metadata
        self._hist = np.zeros((HIST_LEN, PROPRIO_DIM), dtype=np.float32)
        self._prev_action = np.zeros(CANONICAL_ACTION_DIM, dtype=np.float32)
        self._initialized = False

    def build_frame(
        self,
        native_q: np.ndarray,
        native_qd: np.ndarray,
        imu_quat_w: np.ndarray,
        imu_ang_vel_w: np.ndarray,
    ) -> np.ndarray:
        """Construct one 93D proprioceptive observation matching ``analytic_obs``."""
        q_can, qd_can = self._meta.native_to_canonical_joints(native_q, native_qd)
        mask = self._meta.joint_mask
        q_rel = (q_can - self._meta.default_canonical_joint_pos) * mask
        qd_masked = qd_can * mask
        ang_vel_b = quat_apply_inverse(imu_quat_w, imu_ang_vel_w).astype(np.float32)
        gravity_b = quat_apply_inverse(
            imu_quat_w, np.array([0.0, 0.0, -1.0], dtype=np.float64)
        ).astype(np.float32)
        prev_masked = self._prev_action * mask
        return np.concatenate([q_rel, qd_masked, ang_vel_b, gravity_b, prev_masked])

    def reset(
        self,
        native_q: np.ndarray,
        native_qd: np.ndarray,
        imu_quat_w: np.ndarray,
        imu_ang_vel_w: np.ndarray,
    ) -> np.ndarray:
        """Fill all 10 history slots with the initial observation and zero prev_action."""
        self._prev_action.fill(0.0)
        frame = self.build_frame(native_q, native_qd, imu_quat_w, imu_ang_vel_w)
        self._hist[:] = frame[None, :]
        self._initialized = True
        return self.as_input()

    def push(
        self,
        native_q: np.ndarray,
        native_qd: np.ndarray,
        imu_quat_w: np.ndarray,
        imu_ang_vel_w: np.ndarray,
    ) -> np.ndarray:
        """Append the newest observation frame (oldest dropped)."""
        frame = self.build_frame(native_q, native_qd, imu_quat_w, imu_ang_vel_w)
        if not self._initialized:
            self._hist[:] = frame[None, :]
            self._initialized = True
        else:
            self._hist[:-1] = self._hist[1:]
            self._hist[-1] = frame
        return self.as_input()

    def record_action(self, canonical_action: np.ndarray) -> None:
        """Store the canonical action applied on the current step."""
        self._prev_action = np.asarray(canonical_action, dtype=np.float32).reshape(
            CANONICAL_ACTION_DIM
        )

    def as_input(self) -> np.ndarray:
        """Return ``[1, 930]`` float32 observation history."""
        return self._hist.reshape(1, OBS_HISTORY_DIM).copy()


class MimicOnnxPolicy:
    """Standalone ONNX Runtime runner for ``human_h10.onnx`` and ``motion.onnx``."""

    def __init__(self, model_dir: Path, *, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir).resolve()
        self.metadata = MimicMetadata.from_json(self.model_dir / "metadata.json")
        human_path = self.model_dir / "human_h10.onnx"
        if not human_path.is_file():
            raise FileNotFoundError(f"Missing five-point ONNX model: {human_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        active_providers = providers or ["CPUExecutionProvider"]
        self._human_sess = ort.InferenceSession(
            str(human_path), sess_options=sess_opts, providers=active_providers
        )
        motion_path = self.model_dir / "motion.onnx"
        self._motion_sess = (
            ort.InferenceSession(
                str(motion_path), sess_options=sess_opts, providers=active_providers
            )
            if motion_path.is_file()
            else None
        )

    def predict_human_action(
        self,
        obs_history: np.ndarray,
        goal_human: np.ndarray,
        human_heading: np.ndarray,
        ref_feedback: np.ndarray,
    ) -> np.ndarray:
        """Run ``human_h10.onnx`` and return canonical 29D float32 action."""
        outputs = self._human_sess.run(
            None,
            {
                "obs_history": np.asarray(obs_history, dtype=np.float32),
                "goal_human": np.asarray(goal_human, dtype=np.float32),
                "human_heading": np.asarray(human_heading, dtype=np.float32),
                "ref_feedback": np.asarray(ref_feedback, dtype=np.float32),
            },
        )
        action = np.asarray(outputs[0], dtype=np.float32).reshape(CANONICAL_ACTION_DIM)
        if not np.isfinite(action).all():
            raise RuntimeError(
                "human_h10.onnx returned non-finite action; ref_feedback validity guard triggered"
            )
        return action

    def predict_motion_action(
        self,
        obs_history: np.ndarray,
        goal_motion: np.ndarray,
        ref_feedback: np.ndarray,
    ) -> np.ndarray:
        """Run ``motion.onnx`` and return canonical 29D float32 action."""
        if self._motion_sess is None:
            raise RuntimeError(f"motion.onnx is not available in {self.model_dir}")
        outputs = self._motion_sess.run(
            None,
            {
                "obs_history": np.asarray(obs_history, dtype=np.float32),
                "goal_motion": np.asarray(goal_motion, dtype=np.float32),
                "ref_feedback": np.asarray(ref_feedback, dtype=np.float32),
            },
        )
        action = np.asarray(outputs[0], dtype=np.float32).reshape(CANONICAL_ACTION_DIM)
        if not np.isfinite(action).all():
            raise RuntimeError(
                "motion.onnx returned non-finite action; ref_feedback validity guard triggered"
            )
        return action
