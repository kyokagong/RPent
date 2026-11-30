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

"""RPC environment server hosting simulated or real Q1/Bumi 5-point Mimic backends."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robots.wammimic.backends.base import HumanoidBackend  # noqa: E402
from rpent.robots.components.env_facade_base import BaseEnvFacade  # noqa: E402
from rpent.utils.logging import init_output_dir  # noqa: E402
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin  # noqa: E402


class WamMimicEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """Single-env RPC facade exposing 5-point Mimic control and head-only camera."""

    def __init__(
        self,
        backend: HumanoidBackend,
        meta: dict[str, Any],
        *,
        task_language: str = "",
    ) -> None:
        self.backend = backend
        self.meta = dict(meta)
        self.task_language = task_language
        super().__init__()

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.get_status"] = self.get_status
        self._rpc["env.execute_5pt_trajectory"] = self.execute_5pt_trajectory
        self._rpc["env.stand_neutral"] = self.stand_neutral
        self._readonly_methods.add("env.get_status")

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self.meta)

    def get_task_language(self) -> str:
        return self.task_language

    def get_status(self) -> dict[str, Any]:
        return self.backend.get_state()

    def reset(self) -> dict[str, Any]:
        return self.backend.reset()

    def step(
        self, action: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Execute a single 5-point world target frame ``[5, 7]`` (pos3 + quat4)."""
        arr = np.asarray(action, dtype=np.float64)
        if arr.shape != (5, 7):
            raise ValueError(f"Expected single 5-point target [5, 7], got {arr.shape}")
        res = self.backend.execute_5pt_trajectory(
            arr[None, :, :3], arr[None, :, 3:], capture_frames=1
        )
        return (
            res["state"],
            0.0,
            bool(res["terminated"]),
            bool(res["truncated"]),
            res["summary"],
        )

    def chunk_step(
        self, actions: Any, *, return_all_frames: bool = False
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Execute a batch of 5-point world frames ``[T, 5, 7]``."""
        arr = np.asarray(actions, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (5, 7) or len(arr) == 0:
            raise ValueError(f"Expected 5-point trajectory [T, 5, 7], got {arr.shape}")
        res = self.backend.execute_5pt_trajectory(
            arr[:, :, :3],
            arr[:, :, 3:],
            capture_frames=len(arr) if return_all_frames else 4,
        )
        return (
            res["state"],
            0.0,
            bool(res["terminated"]),
            bool(res["truncated"]),
            res["summary"],
        )

    def execute_5pt_trajectory(
        self,
        robot_pos_w: Any,
        robot_quat_w: Any,
        *,
        trajectory_id: str = "",
        return_to_neutral: bool = False,
        capture_frames: int = 4,
    ) -> dict[str, Any]:
        """Execute a compiled 50 Hz 5-point trajectory on the active backend."""
        return self.backend.execute_5pt_trajectory(
            np.asarray(robot_pos_w, dtype=np.float64),
            np.asarray(robot_quat_w, dtype=np.float64),
            trajectory_id=trajectory_id,
            return_to_neutral=return_to_neutral,
            capture_frames=capture_frames,
        )

    def stand_neutral(
        self, duration_s: float = 1.0, *, capture_frames: int = 2
    ) -> dict[str, Any]:
        """Hold upright neutral balance at the current XY and yaw."""
        return self.backend.stand_neutral(
            duration_s=duration_s, capture_frames=capture_frames
        )

    def render_camera(self, camera_name: str = "head") -> np.ndarray:
        if camera_name != "head":
            raise ValueError(
                f"Unsupported camera {camera_name!r}; only onboard 'head' camera is exposed"
            )
        return self.backend.render_camera("head")

    def get_camera_meta(self, camera_name: str = "head") -> dict[str, Any]:
        if camera_name != "head":
            raise ValueError(
                f"Unsupported camera {camera_name!r}; only onboard 'head' camera is exposed"
            )
        return self.backend.get_camera_meta("head")

    def close(self) -> None:
        self.backend.close()


def _make_backend(
    args: argparse.Namespace, preview_state: Any | None = None
) -> HumanoidBackend:
    if args.backend == "sim":
        from robots.wammimic.backends.sim_mujoco import SimMujocoBackend

        return SimMujocoBackend(
            args.embodiment,
            model_root=args.model_root,
            asset_root=args.asset_root,
            seed=args.seed,
            max_episode_steps=args.max_episode_steps,
            preview_state=preview_state,
        )
    if args.backend == "real":
        from robots.wammimic.backends.real_api import RealRobotApiBackend

        if not args.robot_api_url:
            raise ValueError("--robot-api-url is required when --backend real")
        return RealRobotApiBackend(args.embodiment, api_url=args.robot_api_url)
    raise ValueError(f"Unsupported backend {args.backend!r}; expected 'sim' or 'real'")


def main() -> None:
    """Launch the wammimic environment RPC server."""
    parser = argparse.ArgumentParser(description="wammimic RPent environment server")
    parser.add_argument("--embodiment", choices=("q1", "bumi"), required=True)
    parser.add_argument("--backend", choices=("sim", "real"), default="sim")
    parser.add_argument("--task", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-root", default=None)
    parser.add_argument("--asset-root", default=None)
    parser.add_argument("--robot-api-url", default=None)
    parser.add_argument("--max-episode-steps", type=int, default=3000)
    parser.add_argument("--preview-host", default="0.0.0.0")
    parser.add_argument("--preview-port", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()
    init_output_dir(args.output_dir)

    preview_server = None
    preview_state = None
    if args.backend == "sim" and args.preview_port > 0:
        from robots.wammimic.webrtc_preview import PreviewState, WebRtcPreviewServer

        preview_state = PreviewState(args.embodiment)
        preview_server = WebRtcPreviewServer(
            preview_state, host=args.preview_host, port=args.preview_port
        )
        preview_server.start()

    backend = _make_backend(args, preview_state=preview_state)
    meta = {
        "embodiment": args.embodiment,
        "backend": args.backend,
        "seed": args.seed,
    }
    try:
        facade = WamMimicEnvFacade(backend, meta, task_language=args.task)
        facade.serve(
            transport="http",
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        backend.close()
        if preview_server is not None:
            preview_server.stop()


if __name__ == "__main__":
    main()
