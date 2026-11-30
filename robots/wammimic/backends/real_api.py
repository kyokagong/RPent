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

"""HTTP API backend for physical Q1 and Bumi onboard 5-point Mimic controllers."""

from __future__ import annotations

import base64
import io
from typing import Any

import httpx
import numpy as np
from PIL import Image

from robots.wammimic.backends.base import HumanoidBackend
from robots.wammimic.embodiments import get_embodiment_spec


def _decode_image_b64(encoded: str) -> np.ndarray:
    raw = base64.b64decode(encoded)
    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


class RealRobotApiBackend(HumanoidBackend):
    """Client adapter for the onboard Q1/Bumi HTTP 5-point execution endpoint.

    Expected onboard API routes:
    - ``GET /v1/meta``: embodiment identity, ``control_hz``, model digest
    - ``GET /v1/state``: current 5-point FK state and safety flags
    - ``POST /v1/execute_5pt``: execute compiled 50 Hz 5-point trajectory
    - ``POST /v1/motion``: run onboard preset motion (e.g. ``neutral``)
    - ``GET /v1/camera/head``: latest head RGB frame (base64 PNG/JPEG) & meta
    - ``POST /v1/stop``: return to safe neutral stance / soft stop
    """

    def __init__(
        self,
        embodiment: str,
        *,
        api_url: str,
        timeout_s: float = 60.0,
    ) -> None:
        self.spec = get_embodiment_spec(embodiment)
        self.api_url = api_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._client = httpx.Client(base_url=self.api_url, timeout=self.timeout_s)

        meta = self._request("GET", "/v1/meta")
        remote_robot = str(meta.get("embodiment", "")).lower()
        if remote_robot and remote_robot != self.spec.name:
            self.close()
            raise ValueError(
                f"Remote robot API serves {remote_robot!r}, expected {self.spec.name!r}"
            )
        self._remote_meta = meta

    def _request(
        self, method: str, path: str, *, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        resp = self._client.request(method, path, json=payload)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(
                f"Expected JSON object from {method} {self.api_url}{path}, got {type(data).__name__}"
            )
        return data

    def get_meta(self) -> dict[str, Any]:
        return {
            **self._remote_meta,
            "embodiment": self.spec.name,
            "backend": "real",
            "camera_names": ["head"],
        }

    def reset(self) -> dict[str, Any]:
        # Real robots never teleport-reset; request a safe neutral stand instead.
        self._request(
            "POST", "/v1/motion", payload={"name": "neutral", "duration_s": 1.0}
        )
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        state = self._request("GET", "/v1/state")
        state.setdefault("embodiment", self.spec.name)
        state.setdefault("backend", "real")
        state.setdefault("terminated", bool(state.get("fallen", False)))
        state.setdefault("truncated", False)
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
        pos = np.asarray(robot_pos_w, dtype=np.float32)
        quat = np.asarray(robot_quat_w, dtype=np.float32)
        resp = self._request(
            "POST",
            "/v1/execute_5pt",
            payload={
                "embodiment": self.spec.name,
                "trajectory_id": trajectory_id,
                "fps": 50,
                "robot_pos_w": pos.tolist(),
                "robot_quat_w": quat.tolist(),
                "return_to_neutral": bool(return_to_neutral),
                "capture_frames": int(capture_frames),
            },
        )
        encoded_frames = resp.get("head_frames_b64", [])
        head_frames = [_decode_image_b64(item) for item in encoded_frames]
        state = resp.get("state") or self.get_state()
        return {
            "state": state,
            "summary": dict(resp.get("summary", {})),
            "head_frames": head_frames,
            "terminated": bool(resp.get("terminated", state.get("terminated", False))),
            "truncated": bool(resp.get("truncated", state.get("truncated", False))),
        }

    def stand_neutral(
        self,
        duration_s: float = 1.0,
        *,
        capture_frames: int = 2,
    ) -> dict[str, Any]:
        resp = self._request(
            "POST",
            "/v1/motion",
            payload={
                "name": "neutral",
                "duration_s": float(duration_s),
                "capture_frames": int(capture_frames),
            },
        )
        encoded_frames = resp.get("head_frames_b64", [])
        head_frames = [_decode_image_b64(item) for item in encoded_frames]
        state = resp.get("state") or self.get_state()
        return {
            "state": state,
            "summary": dict(resp.get("summary", {})),
            "head_frames": head_frames,
            "terminated": bool(resp.get("terminated", state.get("terminated", False))),
            "truncated": bool(resp.get("truncated", state.get("truncated", False))),
        }

    def render_camera(self, camera_name: str = "head") -> np.ndarray:
        if camera_name != "head":
            raise ValueError(
                f"Unsupported camera {camera_name!r}; only onboard 'head' camera is exposed"
            )
        resp = self._request("GET", "/v1/camera/head")
        return _decode_image_b64(resp["image_b64"])

    def get_camera_meta(self, camera_name: str = "head") -> dict[str, Any]:
        if camera_name != "head":
            raise ValueError(
                f"Unsupported camera {camera_name!r}; only onboard 'head' camera is exposed"
            )
        resp = self._request("GET", "/v1/camera/head")
        return dict(resp.get("meta", {"camera_name": "head"}))

    def close(self) -> None:
        self._client.close()
