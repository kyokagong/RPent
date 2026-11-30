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

"""RPent RobotSpec registration and runtime lifecycle for wammimic Q1 and Bumi."""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from robots.wammimic.embodiments import (
    SUPPORTED_EMBODIMENTS,
    get_embodiment_spec,
)
from robots.wammimic.prompt_bundle import system_prompt, user_prompt
from rpent.dashboard.events import DashboardEventSink, LivePreviewEvent
from rpent.dashboard.spec import DashboardSpec
from rpent.evaluation import RunFinalizationContext, write_json_atomic
from rpent.memory import MemoryManager
from rpent.memory.source import prepare_explicit_source
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import RobotSpec, RunConfig
from rpent.robots.runtime import try_spawn_server, try_wait_server
from rpent.utils.config import get_memory_dir, get_repo_root
from rpent.utils.daemon import ProcessDaemon, pick_free_port
from rpent.utils.logging import get_logger
from rpent.utils.rpc import make_rpc_client
from rpent.utils.rpc.http_rpc import HttpRpcClient

logger = get_logger("wammimic.spec")

WAMMIMIC_DASHBOARD_SPEC: DashboardSpec = {
    "task": {
        "command": "/rpent-task",
        "usage": "/rpent-task <task>",
        "fields": (
            {
                "name": "task",
                "suggestions": (
                    "Walk forward two steps, then do a squat, then make a heart gesture.",
                    "Perform a smooth squat and return to neutral standing.",
                    "Raise both hands above your head to make a heart gesture.",
                ),
            },
        ),
        "display": "{task}",
        "output_slug": "wammimic_task",
    },
    "runtime_components": ({"name": "env", "label": "WAMMIMIC", "scope": "unique"},),
    "primitives": (
        "view_env_state",
        "validate_5pt_trajectory",
        "execute_5pt_trajectory",
        "stand_neutral",
    ),
}


def get_robot_spec() -> RobotSpec:
    """Register wammimic (Q1 and Bumi 5-point Mimic control) in RPent."""
    return RobotSpec(
        name="wammimic",
        prompts=PromptBundle(system=system_prompt, user=user_prompt),
        add_cli_args=_add_cli_args,
        parse_config=_parse_config,
        init_runtime=_init_runtime,
        prepare_memory=_prepare_memory,
        validate_args=_validate_args,
        resolve_dashboard=lambda args: WAMMIMIC_DASHBOARD_SPEC,
        finalize_run=finalize_run,
    )


def get_toolkit(
    *,
    runtime_kwargs: dict[str, Any],
    dashboard_events: DashboardEventSink,
    config: RunConfig,
):
    """Build the wammimic toolkit for one episode."""
    from robots.wammimic.toolkit import WamMimicToolkit

    return WamMimicToolkit(
        env=runtime_kwargs["env"],
        embodiment=str(config.task_desc["embodiment"]),
        dashboard_events=dashboard_events,
        memory=MemoryManager(config.prompt_vars["memory_dir"]),
        output_dir=config.output_dir,
    )


def finalize_run(context: RunFinalizationContext) -> Path:
    """Write machine-readable survival and run metrics atomically."""
    return write_json_atomic(
        context.output_dir / "result.json",
        {
            "robot": context.robot_name,
            "embodiment": context.task_desc["embodiment"],
            "backend": context.task_desc["backend"],
            "task": context.task_desc["task"],
            "seed": context.task_desc["seed"],
            "survived": context.environment_metrics.get("survived"),
            "fallen": context.environment_metrics.get("fallen"),
            "fall_reason": context.environment_metrics.get("fall_reason"),
            "control_step": context.environment_metrics.get("control_step"),
            "sim_time_s": context.environment_metrics.get("sim_time_s"),
            "agent_error_present": context.agent_error is not None,
            "elapsed_s": round(context.elapsed_s, 1),
            "planner": {"backend": context.planner, "model": context.model},
        },
    )


def _add_cli_args(parser: argparse.ArgumentParser, use_dashboard: bool) -> None:
    parser.add_argument(
        "--embodiment",
        choices=SUPPORTED_EMBODIMENTS,
        default="q1",
        help="Target humanoid embodiment (q1 or bumi).",
    )
    parser.add_argument(
        "--backend",
        choices=("sim", "real"),
        default="sim",
        help="Execution backend: local MuJoCo simulation ('sim') or physical robot HTTP API ('real').",
    )
    parser.add_argument(
        "--task",
        default=None,
        required=not use_dashboard,
        help="Natural-language motion instruction for the agent.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model-root",
        default=None,
        help="Directory containing per-embodiment ONNX Mimic models "
        "(defaults to WAMMIMIC_MODEL_ROOT or /data/kk/artifact/mimic-40000-onnx-20261122).",
    )
    parser.add_argument(
        "--asset-root",
        default=None,
        help="Optional override directory containing Q1/Bumi MuJoCo XML assets "
        "(defaults to bundled robots/wammimic/assets).",
    )
    parser.add_argument(
        "--robot-api-url",
        default=None,
        help="Onboard Q1/Bumi HTTP API base URL (required when --backend real).",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=3000,
        help="Maximum 50 Hz control steps per simulation episode (default: 3000 = 60s).",
    )
    parser.add_argument(
        "--sim-python",
        default=sys.executable,
        help="Python interpreter used to spawn the local wammimic env_server.",
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="Connect to an already-running wammimic env_server RPC URL.",
    )
    parser.add_argument(
        "--preview-port",
        type=int,
        default=0,
        help="Port for the human-only 3D WebRTC simulation viewer (0 disables; sim backend only). "
        "Agent observations remain head-camera only.",
    )
    parser.add_argument(
        "--preview-host",
        default="0.0.0.0",
        help="Bind host for the human-only 3D WebRTC simulation viewer (default: 0.0.0.0).",
    )


def _validate_args(args: argparse.Namespace) -> None:
    get_embodiment_spec(args.embodiment)
    if args.seed < 0:
        raise ValueError(f"--seed must be non-negative, got {args.seed}")
    if args.max_episode_steps <= 0:
        raise ValueError(
            f"--max-episode-steps must be positive, got {args.max_episode_steps}"
        )
    if args.preview_port < 0 or args.preview_port > 65535:
        raise ValueError(f"--preview-port must be in 0..65535, got {args.preview_port}")
    if args.backend == "real":
        if args.preview_port > 0:
            raise ValueError("--preview-port is only supported with --backend sim")
        if not args.env_endpoint and not args.robot_api_url:
            raise ValueError(
                "--robot-api-url is required when --backend real without --env-endpoint"
            )
    elif args.robot_api_url:
        raise ValueError("--robot-api-url is only valid with --backend real")


def _slugify_task(task: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", task).strip("_").lower()
    return (slug[:32] or "motion").strip("_")


def _parse_config(args: argparse.Namespace) -> RunConfig:
    if not args.task or not str(args.task).strip():
        raise ValueError("--task must be a non-empty instruction string")
    spec = get_embodiment_spec(args.embodiment)
    task_text = str(args.task).strip()
    slug = _slugify_task(task_text)
    recipe_tag = f"{spec.name}_{args.backend}_{slug}_s{args.seed}"

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H:%M:%S")
        output_dir = get_repo_root() / "logs" / f"{timestamp}_wammimic_{recipe_tag}"

    memory_dir = (
        Path(args.memory_dir).expanduser().resolve()
        if getattr(args, "memory_dir", None)
        else get_memory_dir("wammimic")
    )
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=Path(output_dir),
        prompt_vars={
            "embodiment": spec.name,
            "display_name": spec.display_name,
            "backend": args.backend,
            "task": task_text,
            "seed": args.seed,
            "leg_height_m": spec.leg_height_m,
            "arm_length_m": spec.arm_length_m,
            "pelvis_rest_z_m": spec.pelvis_rest_z_m,
            "memory_dir": str(memory_dir),
            "output_dir": str(output_dir),
        },
        task_desc={
            "embodiment": spec.name,
            "backend": args.backend,
            "task": task_text,
            "seed": args.seed,
        },
    )


def _prepare_memory(args: argparse.Namespace, config: RunConfig) -> None:
    if getattr(args, "memory_repo", None) is not None:
        root = prepare_explicit_source(args.memory_repo, "wammimic")
        config.prompt_vars["memory_dir"] = str(root)
        args.memory_dir = str(root)
        return
    Path(config.prompt_vars["memory_dir"]).mkdir(parents=True, exist_ok=True)


def _find_nvidia_egl_icd() -> str | None:
    """Return a vendor ICD JSON path when libEGL_nvidia is installed without glvnd registration."""
    if os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES"):
        return None
    system_icd = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if system_icd.is_file():
        return None
    nvidia_libs = (
        Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
        Path("/usr/lib64/libEGL_nvidia.so.0"),
        Path("/usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0"),
    )
    if any(p.is_file() for p in nvidia_libs):
        bundled = Path(__file__).resolve().parent / "assets" / "nvidia_egl_icd.json"
        if bundled.is_file():
            return str(bundled)
    return None


def _process_env() -> dict[str, str]:
    paths = [str(get_repo_root())]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = {"PYTHONPATH": os.pathsep.join(paths)}
    if "MUJOCO_GL" not in os.environ:
        env["MUJOCO_GL"] = "egl"
    icd = _find_nvidia_egl_icd()
    if icd is not None:
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = icd
    return env


def _spawn_env(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    preview_host: str | None = None,
    preview_port: int = 0,
):
    if args.env_endpoint:
        return None, make_rpc_client(args.env_endpoint)
    sim_python = Path(os.path.abspath(Path(args.sim_python).expanduser()))
    if not sim_python.is_file():
        raise FileNotFoundError(f"wammimic env Python not found: {sim_python}")
    host, port = "127.0.0.1", pick_free_port()
    cmd = [
        str(sim_python),
        str(get_repo_root() / "robots" / "wammimic" / "env_server.py"),
        "--embodiment",
        args.embodiment,
        "--backend",
        args.backend,
        "--task",
        str(args.task or ""),
        "--seed",
        str(args.seed),
        "--max-episode-steps",
        str(args.max_episode_steps),
        "--output-dir",
        str(output_dir / "native"),
        "--host",
        host,
        "--port",
        str(port),
        "--parent-watch",
    ]
    if args.model_root:
        cmd.extend(["--model-root", str(args.model_root)])
    if args.asset_root:
        cmd.extend(["--asset-root", str(args.asset_root)])
    if args.robot_api_url:
        cmd.extend(["--robot-api-url", str(args.robot_api_url)])
    if preview_port > 0:
        bind_host = preview_host or "127.0.0.1"
        cmd.extend(
            [
                "--preview-host",
                bind_host,
                "--preview-port",
                str(preview_port),
            ]
        )
        logger.info(
            "Starting human-only 3D WebRTC simulation preview at http://%s:%d/ "
            "(agent still receives head camera only)",
            bind_host,
            preview_port,
        )

    daemon = ProcessDaemon(
        name="env_server",
        cmd=cmd,
        env_overrides=_process_env(),
        log_path=str(output_dir / "env_server.log"),
    )
    daemon.start()
    return daemon, HttpRpcClient(f"http://{host}:{port}")


def _init_runtime(
    args: argparse.Namespace,
    output_dir: Path,
    dashboard_events: DashboardEventSink,
    components: set[str] | None,
) -> tuple[list[ProcessDaemon], dict[str, Any]]:
    from robots.wammimic.env_client import WamMimicEnvClient

    selected = {"env"} if components is None else set(components)
    unknown = selected - {"env"}
    if unknown:
        raise ValueError(f"unknown wammimic runtime components: {sorted(unknown)}")

    owned: dict[str, ProcessDaemon] = {}
    runtime: dict[str, Any] = {}
    if "env" in selected:
        explicit_port = int(getattr(args, "preview_port", 0) or 0)
        preview_port = explicit_port
        preview_host = str(getattr(args, "preview_host", "0.0.0.0"))
        if (
            preview_port == 0
            and dashboard_events.enabled
            and args.backend == "sim"
            and not args.env_endpoint
        ):
            preview_port = pick_free_port()
            preview_host = "127.0.0.1"

        daemon, rpc = try_spawn_server(
            owned,
            dashboard_events,
            "env",
            lambda: _spawn_env(
                args,
                output_dir,
                preview_host=preview_host,
                preview_port=preview_port,
            ),
        )
        post = partial(
            WamMimicEnvClient,
            rpc,
            expected_meta={
                "embodiment": args.embodiment,
                "backend": args.backend,
                "seed": args.seed,
            },
        )
        runtime["env"] = try_wait_server(
            owned,
            dashboard_events,
            "env",
            rpc,
            daemon,
            120.0,
            post_fn=post,
        )
        if preview_port > 0 and dashboard_events.enabled and args.backend == "sim":
            dashboard_events.emit(
                LivePreviewEvent(
                    url=f"http://127.0.0.1:{preview_port}",
                    label="3D 实时",
                )
            )
    return list(owned.values()), runtime
