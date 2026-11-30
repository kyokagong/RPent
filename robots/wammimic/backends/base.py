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

"""Abstract backend contract shared by MuJoCo simulation and real-robot API drivers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class HumanoidBackend(ABC):
    """Unified 5-point execution interface for simulated and physical Q1/Bumi robots."""

    @abstractmethod
    def get_meta(self) -> dict[str, Any]:
        """Return static backend metadata (embodiment, backend type, control_hz)."""

    @abstractmethod
    def reset(self) -> dict[str, Any]:
        """Reset or re-anchor the robot to a balanced neutral stance and return state."""

    @abstractmethod
    def get_state(self) -> dict[str, Any]:
        """Return current measured 5-point FK state, balance metrics, and status."""

    @abstractmethod
    def execute_5pt_trajectory(
        self,
        robot_pos_w: np.ndarray,
        robot_quat_w: np.ndarray,
        *,
        trajectory_id: str = "",
        return_to_neutral: bool = False,
        capture_frames: int = 4,
    ) -> dict[str, Any]:
        """Execute a 50 Hz robot-scale 5-point world trajectory.

        Args:
            robot_pos_w: Target world positions ``[T, 5, 3]`` in FLU meters.
            robot_quat_w: Target world quaternions ``[T, 5, 4]`` (wxyz).
            trajectory_id: Optional caller identifier for logging/tracking.
            return_to_neutral: Hint for remote executors whether to re-center after execution.
            capture_frames: Number of onboard head-camera RGB frames to sample along execution.

        Returns:
            Dict containing updated ``state``, ``summary`` metrics, ``head_frames``
            (list of HxWx3 uint8 RGB arrays), ``terminated``, and ``truncated``.
        """

    @abstractmethod
    def stand_neutral(
        self,
        duration_s: float = 1.0,
        *,
        capture_frames: int = 2,
    ) -> dict[str, Any]:
        """Hold a stable upright neutral stance at the robot's current XY and yaw."""

    @abstractmethod
    def render_camera(self, camera_name: str = "head") -> np.ndarray:
        """Render an RGB image ``[H, W, 3]`` uint8. Only ``'head'`` is exposed."""

    @abstractmethod
    def get_camera_meta(self, camera_name: str = "head") -> dict[str, Any]:
        """Return intrinsics, extrinsics, and resolution for the ``'head'`` camera."""

    @abstractmethod
    def close(self) -> None:
        """Release simulator or network resources."""
