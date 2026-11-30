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

"""RPC client for one wammimic Q1/Bumi episode."""

from __future__ import annotations

from typing import Any

import numpy as np

from rpent.robots.components.env_client_base import BaseEnvClient


class WamMimicEnvClient(BaseEnvClient):
    """Client stub for ``WamMimicEnvFacade`` over RPent's shared RPC layer."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.reset": 120.0,
        "env.execute_5pt_trajectory": 300.0,
        "env.stand_neutral": 120.0,
        "env.get_status": 30.0,
    }

    def __init__(self, client: Any, *, expected_meta: dict[str, Any]) -> None:
        self.terminated = False
        self.truncated = False
        self.last_summary: dict[str, Any] = {}
        self.last_head_frames: list[np.ndarray] = []
        super().__init__(client, expected_meta=expected_meta)

    def reset(self) -> dict[str, Any]:
        self.terminated = False
        self.truncated = False
        self.last_summary = {}
        self.last_head_frames = []
        state = super().reset()
        self.terminated = bool(state.get("terminated", False))
        self.truncated = bool(state.get("truncated", False))
        return state

    def get_status(self) -> dict[str, Any]:
        state = self._client.call(
            "env.get_status", timeout_s=self._TIMEOUT_S["env.get_status"]
        )
        self.last_obs = state
        self.terminated = bool(state.get("terminated", False))
        self.truncated = bool(state.get("truncated", False))
        return state

    def execute_5pt_trajectory(
        self,
        robot_pos_w: np.ndarray,
        robot_quat_w: np.ndarray,
        *,
        trajectory_id: str = "",
        return_to_neutral: bool = False,
        capture_frames: int = 4,
    ) -> dict[str, Any]:
        """Execute a compiled 50 Hz 5-point world trajectory and update cached state."""
        result = self._client.call(
            "env.execute_5pt_trajectory",
            args=(robot_pos_w, robot_quat_w),
            kwargs={
                "trajectory_id": trajectory_id,
                "return_to_neutral": return_to_neutral,
                "capture_frames": capture_frames,
            },
            timeout_s=self._TIMEOUT_S["env.execute_5pt_trajectory"],
        )
        self.last_obs = result["state"]
        self.last_summary = dict(result.get("summary", {}))
        self.last_head_frames = list(result.get("head_frames", []))
        self.terminated = bool(result.get("terminated", False))
        self.truncated = bool(result.get("truncated", False))
        return result

    def stand_neutral(
        self, duration_s: float = 1.0, *, capture_frames: int = 2
    ) -> dict[str, Any]:
        """Hold upright neutral balance and update cached state."""
        result = self._client.call(
            "env.stand_neutral",
            kwargs={"duration_s": duration_s, "capture_frames": capture_frames},
            timeout_s=self._TIMEOUT_S["env.stand_neutral"],
        )
        self.last_obs = result["state"]
        self.last_summary = dict(result.get("summary", {}))
        self.last_head_frames = list(result.get("head_frames", []))
        self.terminated = bool(result.get("terminated", False))
        self.truncated = bool(result.get("truncated", False))
        return result
