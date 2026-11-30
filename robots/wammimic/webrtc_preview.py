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

"""Human-only WebRTC (with MJPEG fallback) live 3D simulation viewer for wammimic.

This preview server runs strictly for human observation of the MuJoCo simulation
space. Its frames and camera state are never exposed to RPent's Agent RPC or
``EnvState`` — the Agent continues to receive only onboard ``head`` RGB frames
and proprioceptive 5-point state.
"""

from __future__ import annotations

import asyncio
import io
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from PIL import Image

from rpent.utils.logging import get_logger

logger = get_logger("wammimic.preview")

PREVIEW_WIDTH = 960
PREVIEW_HEIGHT = 540
PREVIEW_FPS = 25
_EMPTY_RGB = np.zeros((PREVIEW_HEIGHT, PREVIEW_WIDTH, 3), dtype=np.uint8)
_EMPTY_RGB.setflags(write=False)


@dataclass
class PreviewCameraParams:
    """Interactive third-person orbit camera parameters."""

    azimuth: float = 135.0
    elevation: float = -16.0
    distance: float = 2.15
    lookat_z: float = 0.42


_CAMERA_PRESETS: dict[str, PreviewCameraParams] = {
    "front_34": PreviewCameraParams(azimuth=135.0, elevation=-16.0, distance=2.15),
    "front": PreviewCameraParams(azimuth=180.0, elevation=-12.0, distance=2.10),
    "side": PreviewCameraParams(azimuth=90.0, elevation=-10.0, distance=2.15),
    "top": PreviewCameraParams(azimuth=180.0, elevation=-68.0, distance=2.60),
}


class PreviewState:
    """Thread-safe latest-frame and camera-parameter store shared with SimMujocoBackend."""

    def __init__(self, embodiment: str) -> None:
        self._lock = threading.Lock()
        self._embodiment = embodiment
        self._frame_id = 0
        self._rgb: np.ndarray = _EMPTY_RGB
        self._telemetry: dict[str, Any] = {
            "embodiment": embodiment,
            "sim_time_s": 0.0,
            "pelvis_z_m": 0.0,
            "torso_tilt_deg": 0.0,
            "fallen": False,
            "trajectory_id": "",
        }
        self._camera = PreviewCameraParams()
        self._camera_version = 0

    def publish(self, rgb: np.ndarray, telemetry: dict[str, Any]) -> None:
        """Publish a newly rendered third-person RGB frame and telemetry snapshot."""
        frame = np.ascontiguousarray(rgb, dtype=np.uint8)
        frame.setflags(write=False)
        with self._lock:
            self._frame_id += 1
            self._rgb = frame
            self._telemetry = {
                "embodiment": self._embodiment,
                **telemetry,
            }

    def latest(self) -> tuple[int, np.ndarray, dict[str, Any]]:
        """Return ``(frame_id, rgb_uint8, telemetry_copy)``."""
        with self._lock:
            return self._frame_id, self._rgb, dict(self._telemetry)

    def camera_params(self) -> tuple[int, PreviewCameraParams]:
        """Return ``(camera_version, camera_params_copy)``."""
        with self._lock:
            c = self._camera
            return self._camera_version, PreviewCameraParams(
                azimuth=c.azimuth,
                elevation=c.elevation,
                distance=c.distance,
                lookat_z=c.lookat_z,
            )

    def update_camera(
        self,
        *,
        preset: str | None = None,
        d_azimuth: float = 0.0,
        d_elevation: float = 0.0,
        d_distance: float = 0.0,
    ) -> PreviewCameraParams:
        """Apply a preset or incremental orbit/zoom update."""
        with self._lock:
            if preset is not None and preset in _CAMERA_PRESETS:
                p = _CAMERA_PRESETS[preset]
                self._camera = PreviewCameraParams(
                    azimuth=p.azimuth,
                    elevation=p.elevation,
                    distance=p.distance,
                    lookat_z=p.lookat_z,
                )
            else:
                self._camera.azimuth = (self._camera.azimuth + float(d_azimuth)) % 360.0
                self._camera.elevation = float(
                    np.clip(self._camera.elevation + float(d_elevation), -85.0, 20.0)
                )
                self._camera.distance = float(
                    np.clip(self._camera.distance + float(d_distance), 0.8, 6.0)
                )
            self._camera_version += 1
            c = self._camera
            return PreviewCameraParams(
                azimuth=c.azimuth,
                elevation=c.elevation,
                distance=c.distance,
                lookat_z=c.lookat_z,
            )


def _encode_jpeg(rgb: np.ndarray, quality: int = 72) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _webrtc_available() -> bool:
    try:
        import aiortc  # noqa: F401
        import av  # noqa: F401

        return True
    except ImportError:
        return False


_VIEWER_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>RPent WAM-Mimic 3D Simulation Preview</title>
<style>
  :root { color-scheme: dark; }
  body {
    margin: 0; background: #0f1117; color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column; height: 100vh;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 16px; background: #161b22; border-bottom: 1px solid #30363d;
    gap: 12px; flex-wrap: wrap;
  }
  .title { font-weight: 600; font-size: 15px; display: flex; align-items: center; gap: 8px; }
  .badge {
    font-size: 12px; padding: 2px 8px; border-radius: 999px;
    background: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb66;
  }
  .badge.ok { background: #23863633; color: #3fb950; border-color: #23863666; }
  .badge.err { background: #da363333; color: #f85149; border-color: #da363366; }
  .controls { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  button {
    background: #21262d; color: #c9d1d9; border: 1px solid #30363d;
    border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover { background: #30363d; }
  main {
    flex: 1; display: flex; align-items: center; justify-content: center;
    position: relative; overflow: hidden; padding: 12px;
  }
  #stage {
    position: relative; max-width: 100%; max-height: 100%;
    border-radius: 10px; overflow: hidden; border: 1px solid #30363d;
    background: #000; cursor: grab; user-select: none;
  }
  #stage:active { cursor: grabbing; }
  #video, #mjpeg {
    display: block; max-width: 96vw; max-height: calc(100vh - 120px);
    width: 960px; height: auto; object-fit: contain;
  }
  #mjpeg { display: none; }
  footer {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 16px; background: #161b22; border-top: 1px solid #30363d;
    font-size: 12px; color: #8b949e; gap: 12px; flex-wrap: wrap;
  }
  .metrics { display: flex; gap: 16px; flex-wrap: wrap; color: #c9d1d9; }
</style>
</head>
<body>
<header>
  <div class="title">
    <span>WAM-Mimic 仿真空间实时视图</span>
    <span id="modeBadge" class="badge">连接中...</span>
    <span id="statusBadge" class="badge ok">站立正常</span>
  </div>
  <div class="controls">
    <button onclick="setPreset('front_34')">斜前方</button>
    <button onclick="setPreset('front')">正前方</button>
    <button onclick="setPreset('side')">正侧面</button>
    <button onclick="setPreset('top')">俯视</button>
    <button onclick="toggleMode()" id="toggleBtn">切换 MJPEG</button>
  </div>
</header>
<main>
  <div id="stage" title="左键拖动旋转视角，滚轮缩放（仅人类观察，Agent 仅使用 head 镜头）">
    <video id="video" autoplay playsinline muted></video>
    <img id="mjpeg" alt="MJPEG Simulation Stream" />
  </div>
</main>
<footer>
  <div class="metrics" id="metrics">等待仿真状态...</div>
  <div>仅人类可视化预览 · 传入 Agent 仍严格限定为状态 + head 相机</div>
</footer>
<script>
const videoEl = document.getElementById('video');
const mjpegEl = document.getElementById('mjpeg');
const modeBadge = document.getElementById('modeBadge');
const statusBadge = document.getElementById('statusBadge');
const metricsEl = document.getElementById('metrics');
const toggleBtn = document.getElementById('toggleBtn');
const stage = document.getElementById('stage');

let pc = null;
let usingMjpeg = false;

function switchToMjpeg(reason) {
  if (pc) { try { pc.close(); } catch (e) {} pc = null; }
  usingMjpeg = true;
  videoEl.style.display = 'none';
  mjpegEl.style.display = 'block';
  mjpegEl.src = '/stream.mjpg?t=' + Date.now();
  modeBadge.textContent = reason ? `MJPEG (${reason})` : 'MJPEG';
  toggleBtn.textContent = '切换 WebRTC';
}

async function startWebRTC() {
  usingMjpeg = false;
  mjpegEl.src = '';
  mjpegEl.style.display = 'none';
  videoEl.style.display = 'block';
  modeBadge.textContent = 'WebRTC 握手中...';
  toggleBtn.textContent = '切换 MJPEG';

  if (pc) { try { pc.close(); } catch (e) {} pc = null; }
  try {
    pc = new RTCPeerConnection({ iceServers: [] });
    pc.addTransceiver('video', { direction: 'recvonly' });
    pc.ontrack = (ev) => {
      if (videoEl.srcObject !== ev.streams[0]) {
        videoEl.srcObject = ev.streams[0];
      }
      modeBadge.textContent = 'WebRTC 实时';
    };
    pc.onconnectionstatechange = () => {
      if (!pc) return;
      if (pc.connectionState === 'connected') {
        modeBadge.textContent = 'WebRTC 实时';
      } else if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
        switchToMjpeg('自动回退');
      }
    };
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    const resp = await fetch('/offer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
    });
    if (!resp.ok) {
      switchToMjpeg('服务未启用 WebRTC');
      return;
    }
    const answer = await resp.json();
    await pc.setRemoteDescription(answer);
    // If UDP ICE cannot connect within 4s (e.g. strict SSH tunnel), auto-fallback to MJPEG
    setTimeout(() => {
      if (!usingMjpeg && pc && pc.connectionState !== 'connected') {
        switchToMjpeg('ICE超时回退');
      }
    }, 4000);
  } catch (err) {
    switchToMjpeg('回退');
  }
}

function toggleMode() {
  if (usingMjpeg) startWebRTC();
  else switchToMjpeg('手动');
}

async function setPreset(preset) {
  await fetch('/camera', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ preset }),
  });
}

let dragging = false, lastX = 0, lastY = 0;
stage.addEventListener('pointerdown', (e) => {
  dragging = true; lastX = e.clientX; lastY = e.clientY;
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener('pointerup', () => { dragging = false; });
stage.addEventListener('pointermove', async (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  await fetch('/camera', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ d_azimuth: -dx * 0.4, d_elevation: -dy * 0.3 }),
  });
});
stage.addEventListener('wheel', async (e) => {
  e.preventDefault();
  await fetch('/camera', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ d_distance: e.deltaY * 0.002 }),
  });
}, { passive: false });

async function pollTelemetry() {
  try {
    const r = await fetch('/telemetry');
    const t = await r.json();
    metricsEl.textContent =
      `机型: ${t.embodiment || '-'} | 动作: ${t.trajectory_id || 'stand'} | ` +
      `仿真时间: ${(t.sim_time_s ?? 0).toFixed(2)}s | 骨盆高度: ${(t.pelvis_z_m ?? 0).toFixed(3)}m | ` +
      `倾角: ${(t.torso_tilt_deg ?? 0).toFixed(1)}°`;
    if (t.fallen) {
      statusBadge.textContent = '已摔倒';
      statusBadge.className = 'badge err';
    } else {
      statusBadge.textContent = '站立正常';
      statusBadge.className = 'badge ok';
    }
  } catch (_) {}
}

setInterval(pollTelemetry, 400);
pollTelemetry();
startWebRTC();
</script>
</body>
</html>
"""


def create_preview_app(state: PreviewState):
    """Build the FastAPI app serving WebRTC signaling, MJPEG fallback, and camera controls."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    app = FastAPI(title="RPent WAM-Mimic Preview")
    peers: set[Any] = set()
    has_webrtc = _webrtc_available()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(_VIEWER_HTML)

    @app.get("/telemetry")
    async def telemetry() -> JSONResponse:
        frame_id, _, info = state.latest()
        return JSONResponse(
            {
                **info,
                "frame_id": frame_id,
                "webrtc_available": has_webrtc,
                "active_peers": len(peers),
            }
        )

    @app.post("/camera")
    async def update_camera(payload: dict[str, Any]) -> JSONResponse:
        cam = state.update_camera(
            preset=payload.get("preset"),
            d_azimuth=float(payload.get("d_azimuth", 0.0)),
            d_elevation=float(payload.get("d_elevation", 0.0)),
            d_distance=float(payload.get("d_distance", 0.0)),
        )
        return JSONResponse(
            {
                "azimuth": cam.azimuth,
                "elevation": cam.elevation,
                "distance": cam.distance,
            }
        )

    @app.get("/stream.mjpg")
    async def mjpeg_stream() -> StreamingResponse:
        async def _generate():
            last_id = -1
            last_sent = 0.0
            while True:
                fid, rgb, _ = state.latest()
                now = time.monotonic()
                if fid != last_id or (now - last_sent) >= 0.5:
                    jpg = _encode_jpeg(rgb)
                    last_id = fid
                    last_sent = now
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: "
                        + str(len(jpg)).encode("ascii")
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                await asyncio.sleep(0.015)

        return StreamingResponse(
            _generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/offer")
    async def webrtc_offer(payload: dict[str, Any]) -> JSONResponse:
        if not has_webrtc:
            raise HTTPException(
                status_code=501,
                detail="WebRTC requires 'aiortc' (pip install aiortc); use /stream.mjpg fallback",
            )
        from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
        from av import VideoFrame

        class _LatestFrameTrack(VideoStreamTrack):
            def __init__(self) -> None:
                super().__init__()
                self._started: float | None = None
                self._deadline: float | None = None
                self._pts = -1

            async def recv(self) -> Any:
                loop = asyncio.get_running_loop()
                now = loop.time()
                if self._started is None:
                    self._started = self._deadline = now
                if self._deadline > now:
                    await asyncio.sleep(self._deadline - now)
                now = loop.time()
                self._deadline = now + 1.0 / PREVIEW_FPS
                _, rgb, _ = state.latest()
                frame = VideoFrame.from_ndarray(rgb, format="rgb24")
                self._pts = max(self._pts + 1, round((now - self._started) * 90000))
                frame.pts = self._pts
                frame.time_base = Fraction(1, 90000)
                return frame

        sdp = payload.get("sdp")
        sdp_type = payload.get("type")
        if not isinstance(sdp, str) or sdp_type != "offer":
            raise HTTPException(status_code=400, detail="Expected SDP offer payload")

        pc = RTCPeerConnection()
        peers.add(pc)
        pc.addTrack(_LatestFrameTrack())

        @pc.on("connectionstatechange")
        async def _on_state() -> None:
            if pc.connectionState in ("failed", "closed"):
                peers.discard(pc)
                await pc.close()

        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="offer"))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        return JSONResponse(
            {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
        )

    @app.on_event("shutdown")
    async def _shutdown_peers() -> None:
        closing = list(peers)
        peers.clear()
        if closing:
            await asyncio.gather(
                *(pc.close() for pc in closing), return_exceptions=True
            )

    return app


class WebRtcPreviewServer:
    """Background daemon thread serving the human-only 3D simulation WebRTC viewer."""

    def __init__(
        self,
        state: PreviewState,
        *,
        host: str = "0.0.0.0",
        port: int = 8081,
    ) -> None:
        self.state = state
        self.host = host
        self.port = int(port)
        self._server: Any | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        display_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display_host}:{self.port}/"

    def start(self) -> None:
        import uvicorn

        app = create_preview_app(self.state)
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._server.run,
            name="wammimic-webrtc-preview",
            daemon=True,
        )
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while not self._server.started and time.monotonic() < deadline:
            if not self._thread.is_alive():
                raise RuntimeError(
                    f"WebRTC preview server failed to bind {self.host}:{self.port}"
                )
            time.sleep(0.05)
        logger.info(
            "wammimic 3D WebRTC preview listening at http://%s:%d/",
            self.host,
            self.port,
        )

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._server = None
        self._thread = None
