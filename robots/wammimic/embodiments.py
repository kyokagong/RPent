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

"""Embodiment metadata, bundled MuJoCo asset paths, and geometry bounds for Q1 and Bumi."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_ROOT = Path("/data/kk/artifact/mimic-40000-onnx-20261122")
MODEL_ROOT_ENV = "WAMMIMIC_MODEL_ROOT"

CANONICAL_LEG_HEIGHT_M = 0.85
CANONICAL_ARM_LENGTH_M = 0.58

FIVE_POINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_ankle",
    "right_ankle",
    "left_wrist",
    "right_wrist",
)

SUPPORTED_EMBODIMENTS: tuple[str, ...] = ("q1", "bumi")


@dataclass(frozen=True)
class HeadCameraConfig:
    """Onboard head camera placement and pinhole configuration."""

    body_name: str
    pos: tuple[float, float, float]
    pitch_deg: float
    fovy_deg: float
    width: int = 320
    height: int = 240


@dataclass(frozen=True)
class EmbodimentSpec:
    """Static physical, kinematic, and asset specification for one Mimic humanoid."""

    name: str
    display_name: str
    num_native_joints: int
    xml_relpath: str
    root_body: str
    anchor_body: str
    imu_body: str
    five_point_bodies: tuple[str, str, str, str, str]
    foot_geom_regex: str
    armature: dict[str, float]
    # Measured standing geometry (meters, Z-up FLU)
    leg_height_m: float
    arm_length_m: float
    ankle_rest_z_m: float
    pelvis_rest_z_m: float
    # Neutral standing poses in yaw-aligned local FLU frame:
    # (pelvis, left_ankle, right_ankle, left_wrist, right_wrist)
    neutral_root_pos: tuple[float, float, float]
    neutral_root_quat_wxyz: tuple[float, float, float, float]
    neutral_joint_pos: tuple[float, ...]
    # Rigid distal hand frames injected into MJCF when absent (body -> (parent, pos))
    rigid_hand_frames: tuple[tuple[str, str, tuple[float, float, float]], ...]
    # Safety bounds for 5-point trajectory validation
    min_pelvis_z_m: float
    max_pelvis_z_m: float
    max_wrist_reach_m: float
    max_linear_speed_mps: float
    max_angular_speed_rps: float
    head_camera: HeadCameraConfig
    # Fall termination thresholds
    fall_pelvis_z_m: float
    fall_tilt_deg: float


_ASSETS_ROOT = Path(__file__).resolve().parent / "assets"

EMBODIMENTS: dict[str, EmbodimentSpec] = {
    "q1": EmbodimentSpec(
        name="q1",
        display_name="PrimeBot Q1",
        num_native_joints=22,
        xml_relpath="q1/robot/q1.xml",
        root_body="pelvis",
        anchor_body="torso_link",
        imu_body="pelvis",
        five_point_bodies=(
            "pelvis",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        ),
        foot_geom_regex=r"^(left|right)_foot[1-7]_collision$",
        armature={".*": 0.002},
        leg_height_m=0.379,
        arm_length_m=0.36,
        ankle_rest_z_m=0.044,
        pelvis_rest_z_m=0.4205,
        neutral_root_pos=(0.0, 0.0, 0.4205),
        neutral_root_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        neutral_joint_pos=(
            -0.09,
            -0.02,
            -0.02,
            0.22,
            -0.13,
            0.0,
            -0.09,
            0.02,
            0.02,
            0.22,
            -0.13,
            0.0,
            0.0,
            0.0,
            0.0,
            0.18,
            0.0,
            1.40,
            0.0,
            -0.18,
            0.0,
            1.40,
        ),
        rigid_hand_frames=(),
        min_pelvis_z_m=0.22,
        max_pelvis_z_m=0.49,
        max_wrist_reach_m=0.62,
        max_linear_speed_mps=1.5,
        max_angular_speed_rps=4.5,
        head_camera=HeadCameraConfig(
            body_name="torso_link",
            pos=(0.085, 0.0, 0.25),
            pitch_deg=12.0,
            fovy_deg=80.0,
        ),
        fall_pelvis_z_m=0.18,
        fall_tilt_deg=55.0,
    ),
    "bumi": EmbodimentSpec(
        name="bumi",
        display_name="Noetix Bumi",
        num_native_joints=21,
        xml_relpath="bumi/robot/bumi.xml",
        root_body="base_link",
        anchor_body="waist_yaw_link",
        imu_body="base_link",
        five_point_bodies=(
            "base_link",
            "l_ankle_roll_link",
            "r_ankle_roll_link",
            "l_hand_frame",
            "r_hand_frame",
        ),
        foot_geom_regex=r"^(l|r)_foot_collision_.*$",
        armature={
            "l_ankle_pitch_joint": 0.01,
            "l_ankle_roll_joint": 0.01,
            "r_ankle_pitch_joint": 0.01,
            "r_ankle_roll_joint": 0.01,
        },
        leg_height_m=0.440,
        arm_length_m=0.39,
        ankle_rest_z_m=0.0525,
        pelvis_rest_z_m=0.4799,
        neutral_root_pos=(0.0, 0.0, 0.485),
        neutral_root_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        neutral_joint_pos=(
            0.0,
            0.0,
            0.30,
            0.0,
            0.0,
            0.0,
            -0.30,
            0.0,
            0.0,
            -0.1495,
            0.0,
            0.0,
            0.3215,
            -0.1720,
            0.0,
            -0.1495,
            0.0,
            0.0,
            0.3215,
            -0.1720,
            0.0,
        ),
        rigid_hand_frames=(
            ("l_hand_frame", "l_elbow_pitch_link", (0.0, 0.0, -0.18702218)),
            ("r_hand_frame", "r_elbow_pitch_link", (0.0, 0.0, -0.18702218)),
        ),
        min_pelvis_z_m=0.25,
        max_pelvis_z_m=0.56,
        max_wrist_reach_m=0.68,
        max_linear_speed_mps=1.5,
        max_angular_speed_rps=4.5,
        head_camera=HeadCameraConfig(
            body_name="waist_yaw_link",
            pos=(0.08, 0.0, 0.30),
            pitch_deg=12.0,
            fovy_deg=80.0,
        ),
        fall_pelvis_z_m=0.20,
        fall_tilt_deg=55.0,
    ),
}


def get_embodiment_spec(name: str) -> EmbodimentSpec:
    """Return the static specification for a supported humanoid embodiment."""
    key = name.strip().lower()
    if key not in EMBODIMENTS:
        raise ValueError(
            f"Unsupported wammimic embodiment {name!r}; expected one of {SUPPORTED_EMBODIMENTS}"
        )
    return EMBODIMENTS[key]


def resolve_xml_path(embodiment: str, asset_root: str | Path | None = None) -> Path:
    """Resolve the bundled or overridden MuJoCo XML path for an embodiment."""
    spec = get_embodiment_spec(embodiment)
    root = Path(asset_root).expanduser().resolve() if asset_root else _ASSETS_ROOT
    xml_path = root / spec.xml_relpath
    if not xml_path.is_file():
        raise FileNotFoundError(f"MuJoCo XML for {spec.name!r} not found at {xml_path}")
    return xml_path


def resolve_model_dir(embodiment: str, model_root: str | Path | None = None) -> Path:
    """Resolve the ONNX deployment directory containing human_h10.onnx and metadata.json."""
    spec = get_embodiment_spec(embodiment)
    if model_root is not None:
        base = Path(model_root).expanduser().resolve()
    else:
        env_val = os.environ.get(MODEL_ROOT_ENV)
        base = Path(env_val).expanduser().resolve() if env_val else DEFAULT_MODEL_ROOT
    candidate = base / spec.name
    if (candidate / "metadata.json").is_file():
        return candidate
    if (base / "metadata.json").is_file():
        return base
    raise FileNotFoundError(
        f"ONNX model directory for {spec.name!r} not found under {base}; "
        f"expected {candidate / 'metadata.json'}"
    )
