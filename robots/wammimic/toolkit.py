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

"""RPent Toolkit exposing 5-point trajectory execution and head-only observation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from robots.wammimic.embodiments import get_embodiment_spec
from robots.wammimic.trajectory import (
    CoordMode,
    FivePointKeyframe,
    compile_keyframes,
    load_dense_trajectory_file,
)
from rpent.dashboard.events import DashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger

logger = get_logger("wammimic.toolkit")


def _build_head_strip(frames: list[np.ndarray]) -> np.ndarray | None:
    """Concatenate sampled onboard head-camera RGB frames horizontally."""
    if len(frames) <= 1:
        return None
    arrays = [np.asarray(f, dtype=np.uint8) for f in frames]
    h = arrays[0].shape[0]
    if not all(a.ndim == 3 and a.shape[0] == h and a.shape[2] == 3 for a in arrays):
        return None
    return np.concatenate(arrays, axis=1)


class WamMimicToolkit(Toolkit):
    """Agent-facing 5-point humanoid control tools for Q1 and Bumi.

    Visual observations are strictly limited to the robot's onboard ``head`` camera.
    """

    def __init__(
        self,
        *,
        env: Any,
        embodiment: str,
        dashboard_events: DashboardEventSink,
        memory: MemoryManager,
        output_dir: Path,
    ) -> None:
        self.env = env
        self.spec = get_embodiment_spec(embodiment)
        self._video_frames: list[np.ndarray] = []
        state = EnvState(output_dir)
        super().__init__(dashboard_events=dashboard_events, state=state, memory=memory)

        self.add_tool(self.view_env_state)
        self.add_tool(self.validate_5pt_trajectory)
        self.add_tool(self.execute_5pt_trajectory)
        self.add_tool(self.execute_5pt_file)
        self.add_tool(self.stand_neutral)

        self._capture(command=None, result=None, elapsed_s=None, head_frames=None)
        self._publish_step(self.state.latest_record())

    def _capture(
        self,
        *,
        command: dict[str, Any] | None,
        result: dict[str, Any] | None,
        elapsed_s: float | None,
        head_frames: list[np.ndarray] | None,
    ) -> None:
        status = self.env.get_status()
        head_img = self.env.render_camera("head")
        self._video_frames.append(head_img)
        extras: dict[str, Any] = {
            "task_language": self.env.get_task_language(),
            "embodiment": self.spec.name,
        }
        if self.env.last_summary:
            extras["execution_summary"] = dict(self.env.last_summary)

        with self.state.record_step(
            state={
                "embodiment": status["embodiment"],
                "backend": status["backend"],
                "control_step": status["control_step"],
                "sim_time_s": status["sim_time_s"],
                "pelvis_z_m": status["pelvis_z_m"],
                "pelvis_yaw_deg": status["pelvis_yaw_deg"],
                "torso_tilt_deg": status["torso_tilt_deg"],
                "fallen": status["fallen"],
                "fall_reason": status.get("fall_reason"),
                "five_point_names": status["five_point_names"],
                "five_point_local_pos": status["five_point_local_pos"],
                "five_point_pos_w": status["five_point_pos_w"],
            },
            terminated=bool(status["terminated"]),
            truncated=bool(status["truncated"]),
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            extras=extras,
        ) as step:
            self.state.save("head.png", head_img, step=step)
            if head_frames:
                self._video_frames.extend(head_frames)
                strip = _build_head_strip(head_frames)
                if strip is not None:
                    self.state.save("head_sequence.png", strip, step=step)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        self._capture(
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            head_frames=list(self.env.last_head_frames),
        )
        return self.view_env_state(-1)

    @tool(readonly=True)
    def view_env_state(
        self,
        step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    ) -> ToolResult:
        """Read a recorded robot state, 5-point FK poses, and onboard head-camera images.

        Args:
            step: Zero selects the initial state; -1 selects the latest state.
        """
        try:
            record = self.state.get(step)
        except (KeyError, LookupError, ValueError) as exc:
            return ToolResult(data={"error": str(exc)})
        images = [
            self.state.load_bytes(name, step=record.step_idx)
            for name in ("head.png", "head_sequence.png")
            if name in record.artifacts
        ]
        data: dict[str, Any] = {
            "step": record.step_idx,
            "task_language": record.extras.get("task_language", ""),
            "terminated": record.terminated,
            "truncated": record.truncated,
            "state": record.state,
            "artifacts": sorted(record.artifacts),
        }
        if "execution_summary" in record.extras:
            data["execution_summary"] = record.extras["execution_summary"]
        return ToolResult(data=data, images=images)

    @tool(readonly=True)
    def validate_5pt_trajectory(
        self,
        keyframes: Annotated[
            list[FivePointKeyframe],
            Field(
                description="Ordered sparse 5-point keyframes with strictly increasing timestamp t (seconds)."
            ),
        ],
        coord_mode: Annotated[
            CoordMode,
            Field(
                json_schema_extra={"default": "canonical_human"},
                description="'canonical_human' (auto-scaled to active robot) or 'robot_local' (direct meters).",
            ),
        ] = "canonical_human",
        lead_in_s: Annotated[
            float, Field(ge=0.0, le=2.0, json_schema_extra={"default": 0.3})
        ] = 0.3,
        hold_out_s: Annotated[
            float, Field(ge=0.0, le=3.0, json_schema_extra={"default": 0.4})
        ] = 0.4,
        return_to_neutral: Annotated[
            bool, Field(json_schema_extra={"default": False})
        ] = False,
    ) -> ToolResult:
        """Compile and safety-check a 5-point keyframe trajectory without moving the robot.

        Args:
            keyframes: Sparse 5-point keyframes in start-pelvis yaw-only FLU coordinates.
            coord_mode: Coordinate scale ('canonical_human' or 'robot_local').
            lead_in_s: Smooth entry transition duration from current measured pose.
            hold_out_s: Tail hold duration in seconds.
            return_to_neutral: Smoothly return to upright neutral stance at the end.
        """
        status = self.env.get_status()
        try:
            compiled = compile_keyframes(
                keyframes,
                current_state=status,
                spec=self.spec,
                coord_mode=coord_mode,
                lead_in_s=lead_in_s,
                hold_out_s=hold_out_s,
                return_to_neutral=return_to_neutral,
            )
        except ValueError as exc:
            return ToolResult(data={"valid": False, "error": str(exc)})
        return ToolResult(
            data={
                "valid": True,
                "embodiment": self.spec.name,
                "duration_s": compiled.duration_s,
                "num_steps": compiled.num_steps,
                "coord_mode": compiled.coord_mode,
                "warnings": list(compiled.warnings),
            }
        )

    @tool()
    def execute_5pt_trajectory(
        self,
        keyframes: Annotated[
            list[FivePointKeyframe],
            Field(
                description="Ordered sparse 5-point keyframes (pelvis, left_ankle, right_ankle, left_wrist, right_wrist)."
            ),
        ],
        coord_mode: Annotated[
            CoordMode,
            Field(
                json_schema_extra={"default": "canonical_human"},
                description="'canonical_human' (auto-scaled to active robot) or 'robot_local' (direct meters).",
            ),
        ] = "canonical_human",
        lead_in_s: Annotated[
            float, Field(ge=0.0, le=2.0, json_schema_extra={"default": 0.3})
        ] = 0.3,
        hold_out_s: Annotated[
            float, Field(ge=0.0, le=3.0, json_schema_extra={"default": 0.4})
        ] = 0.4,
        return_to_neutral: Annotated[
            bool, Field(json_schema_extra={"default": False})
        ] = False,
        trajectory_id: Annotated[str, Field(json_schema_extra={"default": ""})] = "",
    ) -> ToolResult:
        """Compile, validate, and execute a 5-point keyframe trajectory at 50 Hz.

        Args:
            keyframes: Sparse 5-point keyframes in start-pelvis yaw-only FLU coordinates.
            coord_mode: Coordinate scale ('canonical_human' or 'robot_local').
            lead_in_s: Smooth entry transition duration from current measured pose.
            hold_out_s: Tail hold duration in seconds.
            return_to_neutral: Smoothly return to upright neutral stance at the end.
            trajectory_id: Optional short label describing the motion (e.g. 'squat', 'heart', 'walk_2steps').
        """
        self.raise_if_cancelled()
        status = self.env.get_status()
        if status["terminated"] or status["truncated"]:
            return ToolResult(
                data={
                    "error": "Episode has already terminated or reached step limit",
                    "terminated": status["terminated"],
                    "truncated": status["truncated"],
                }
            )
        try:
            compiled = compile_keyframes(
                keyframes,
                current_state=status,
                spec=self.spec,
                coord_mode=coord_mode,
                lead_in_s=lead_in_s,
                hold_out_s=hold_out_s,
                return_to_neutral=return_to_neutral,
            )
        except ValueError as exc:
            return ToolResult(data={"executed": False, "error": str(exc)})

        res = self.env.execute_5pt_trajectory(
            compiled.robot_pos_w,
            compiled.robot_quat_w,
            trajectory_id=trajectory_id,
            return_to_neutral=return_to_neutral,
            capture_frames=4,
        )
        return ToolResult(
            data={
                "executed": True,
                "warnings": list(compiled.warnings),
                "terminated": res["terminated"],
                "truncated": res["truncated"],
                **res["summary"],
            }
        )

    @tool()
    def execute_5pt_file(
        self,
        file_path: Annotated[
            str,
            Field(
                description="Path to a JSON or NPZ file containing dense 50 Hz 5-point arrays (robot_pos_local or robot_pos_w)."
            ),
        ],
        lead_in_s: Annotated[
            float, Field(ge=0.0, le=2.0, json_schema_extra={"default": 0.3})
        ] = 0.3,
        trajectory_id: Annotated[str, Field(json_schema_extra={"default": ""})] = "",
    ) -> ToolResult:
        """Load, safety-check, and execute a dense 50 Hz 5-point trajectory file.

        Args:
            file_path: Path to a JSON or NPZ dense 50 Hz 5-point trajectory.
            lead_in_s: Smooth entry transition duration from current measured pose.
            trajectory_id: Optional short label for this motion.
        """
        self.raise_if_cancelled()
        status = self.env.get_status()
        if status["terminated"] or status["truncated"]:
            return ToolResult(
                data={
                    "error": "Episode has already terminated or reached step limit",
                    "terminated": status["terminated"],
                    "truncated": status["truncated"],
                }
            )
        try:
            compiled = load_dense_trajectory_file(
                file_path, current_state=status, spec=self.spec, lead_in_s=lead_in_s
            )
        except (FileNotFoundError, ValueError) as exc:
            return ToolResult(data={"executed": False, "error": str(exc)})

        res = self.env.execute_5pt_trajectory(
            compiled.robot_pos_w,
            compiled.robot_quat_w,
            trajectory_id=trajectory_id or Path(file_path).stem,
            return_to_neutral=False,
            capture_frames=4,
        )
        return ToolResult(
            data={
                "executed": True,
                "warnings": list(compiled.warnings),
                "terminated": res["terminated"],
                "truncated": res["truncated"],
                **res["summary"],
            }
        )

    @tool()
    def stand_neutral(
        self,
        duration_s: Annotated[
            float, Field(ge=0.2, le=5.0, json_schema_extra={"default": 1.0})
        ] = 1.0,
    ) -> ToolResult:
        """Hold upright neutral balance at the robot's current XY position and heading.

        Args:
            duration_s: Duration to hold neutral balance in seconds (0.2 to 5.0).
        """
        self.raise_if_cancelled()
        res = self.env.stand_neutral(duration_s=duration_s, capture_frames=2)
        return ToolResult(
            data={
                "executed": True,
                "terminated": res["terminated"],
                "truncated": res["truncated"],
                **res["summary"],
            }
        )

    def solved(self) -> bool:
        """Return whether the robot remained standing and upright without falling."""
        status = self.env.get_status()
        return not bool(status.get("fallen", False))

    def evaluation_metrics(self, *, success: bool | None) -> dict[str, Any]:
        del success
        status = self.env.get_status()
        return {
            "survived": not bool(status.get("fallen", False)),
            "fallen": bool(status.get("fallen", False)),
            "fall_reason": status.get("fall_reason"),
            "control_step": status.get("control_step", 0),
            "sim_time_s": status.get("sim_time_s", 0.0),
        }

    def close(self) -> None:
        if self._video_frames:
            try:
                self.state.save("episode_head.mp4", self._video_frames, step=None)
            except Exception:
                logger.warning(
                    "Failed to save episode_head.mp4 artifact", exc_info=True
                )
        super().close()
