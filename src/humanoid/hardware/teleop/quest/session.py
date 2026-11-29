"""Viewer ownership, controller protocol, and video lifecycle on the Quest event loop."""

import asyncio
import contextlib
import json
import secrets
import time
from collections.abc import AsyncIterator

import msgpack
import pinocchio as pin
from aiohttp import WSMsgType, web
from vuer.events import Set, Update, Upsert
from vuer.schemas import Element, MotionControllers, Scene, WebRTCVideoPlane

from humanoid.config.camera import CAMERA_DISPLAY_CONFIG
from humanoid.hardware.teleop.quest.input import QuestInputState
from humanoid.hardware.teleop.quest.panel import QuestPanel
from humanoid.types.api import ServiceConflict
from humanoid.types.quest import (
    QuestClockChallenge,
    QuestConfig,
    QuestGuard,
    QuestLayoutControl,
    QuestPanelProperties,
    QuestRoute,
    QuestStatus,
    QuestVideoAnswer,
    QuestVideoOffer,
    QuestVideoServices,
    QuestViewerStatus,
    VuerControllerEvent,
)
from humanoid.types.streaming import DisplayFrame, StreamOffer
from humanoid.utils.camera_rendering import (
    annotate_camera_view,
    compose_camera_views,
    render_camera_ghost,
)


class QuestSession:
    def __init__(
        self, config: QuestConfig, input_state: QuestInputState, video: QuestVideoServices
    ) -> None:
        self.config = config
        self.input_state = input_state
        self.video = video
        self._owner: str | None = None
        self._socket: web.WebSocketResponse | None = None
        self._streams: dict[str, str] = {}
        self._generation = -1
        self._video_generation = ""
        self.panel = QuestPanel(config)
        self._panel_updated = 0.0

    @property
    def connected(self) -> bool:
        return self._owner is not None

    def status(self) -> QuestStatus:
        snapshot = self.input_state.snapshot()
        return QuestStatus(
            connected=self.connected,
            tracking=snapshot.frame is not None,
            engaged=snapshot.frame.engaged if snapshot.frame else False,
            cameras=list(self.video.cameras().sources),
        )

    def _videos(self, owner: str, generation: str) -> list[Element]:
        primary = next(iter(self.video.cameras().sources), None)
        if primary is None:
            return []
        return [
            WebRTCVideoPlane(
                key="camera-composite",
                src=QuestRoute.VIDEO_OFFER.format(owner=owner, camera=primary)
                + f"?generation={generation}",
                iceServer=None,
                webRTCOptions={"iceServers": []},
                aspect=4 / 3,
                **self._panel_properties(),
            )
        ]

    def _panel_properties(self) -> QuestPanelProperties:
        fixed = self.panel.pose is not None and not self.panel.preferences.follow_head
        relative = self.panel.relative_pose()
        return {
            "height": self.config.base_height * self.panel.preferences.scale,
            "fixed": fixed,
            # Stock HUDPlane's non-fixed matrix path overwrites its aspect/height scale.
            # Use separate pose properties for head-follow, and a matrix only when fixed.
            "matrix": self.panel.matrix() if fixed else None,
            "position": relative[:3, 3].tolist(),
            "quaternion": pin.Quaternion(relative[:3, :3]).coeffs().tolist(),
            "distanceToCamera": 0,
        }

    async def _update_panel(self, socket: web.WebSocketResponse) -> None:
        event = Update(WebRTCVideoPlane(key="camera-composite", **self._panel_properties()))
        await socket.send_bytes(msgpack.packb(event.serialize(), use_bin_type=True))

    async def _layout(self, socket: web.WebSocketResponse, control: QuestLayoutControl) -> None:
        # Changing UI modes always drops accepted input and its rearm latch.
        self.input_state.clear()
        self.panel.release()
        if self.panel.viewer is not None:
            self.panel.remember()
            # Save the actual placement/scale reached through XR gestures.
            control.preferences.relative_pose = self.panel.preferences.relative_pose
            control.preferences.scale = self.panel.preferences.scale
        self.panel.preferences = control.preferences
        self.panel.arranging = control.arranging
        if control.recenter:
            self.panel.preferences.relative_pose = None
            self.panel.reset()
        # Preserve the current world pose when leaving head-follow. Resetting it
        # sends another HUD/follow update until a valid tracking frame arrives.
        # Entering follow uses the relative pose saved above at the same location.
        await self._update_panel(socket)
        await self._preferences(socket)

    async def _preferences(self, socket: web.WebSocketResponse) -> None:
        await socket.send_json(
            {
                "kind": "preferences",
                "arranging": self.panel.arranging,
                "preferences": self.panel.preferences.model_dump(),
            }
        )

    async def offer(
        self, owner: str, camera: str, video_generation: str | None, payload: QuestVideoOffer
    ) -> QuestVideoAnswer:
        if owner != self._owner or self._socket is None or self._socket.closed:
            raise ServiceConflict("Quest session closed")
        if video_generation != self._video_generation:
            raise ServiceConflict("Video layout changed")
        cameras = self.video.cameras()
        sources = cameras.sources
        if not sources or camera != next(iter(sources)):
            raise LookupError("Camera unavailable")

        names = list(sources)[:2]
        secondary = names[1] if len(names) > 1 else None

        def source() -> DisplayFrame | None:
            frames = [sources[name]() for name in names]
            rendered = [
                render_camera_ghost(
                    frame,
                    cameras.ghost_geometry(frame) if cameras.ghost_geometry else None,
                    now=time.perf_counter(),
                )
                if frame is not None and self.panel.preferences.show_ghost
                else frame
                for frame in frames
            ]
            composite = compose_camera_views(
                rendered[0],
                rendered[1] if secondary is not None else None,
                inset_fraction=self.config.wrist_fraction,
                inset_margin=self.config.wrist_margin,
                labels=(camera.upper(), secondary.upper() if secondary is not None else ""),
                include_inset=secondary is not None,
            )
            if composite is not None and self.panel.arranging:
                return annotate_camera_view(
                    composite,
                    (
                        "ARRANGE - ROBOT INPUT PAUSED",
                        "R trigger: move/rotate | R stick: size/distance",
                        "L click: recenter | X: ghost | Y: follow/place",
                        "R click: finish; release grips + A/B/X/Y",
                    ),
                )
            return composite

        offer = StreamOffer(
            camera=camera,
            stream="rgb",
            depth_far=CAMERA_DISPLAY_CONFIG.depth_ranges_meters[0],
            sdp=payload.sdp,
            type=payload.type,
        )
        generation = cameras.generation
        try:
            answer = await asyncio.to_thread(self.video.offer, offer, source)
        except (ValueError, RuntimeError) as exc:
            raise ServiceConflict("Camera stream unavailable; reconnecting") from exc
        if (
            owner != self._owner
            or generation != self.video.cameras().generation
            or video_generation != self._video_generation
            or self._socket is None
            or self._socket.closed
        ):
            await asyncio.to_thread(self.video.remove, answer.session_id)
            raise ServiceConflict("Camera runtime changed")
        old = self._streams.get(camera)
        self._streams[camera] = answer.session_id
        if old:
            await asyncio.to_thread(self.video.remove, old)
        return QuestVideoAnswer(sdp=answer.sdp, type=answer.type)

    async def _clear_streams(self) -> None:
        streams, self._streams = self._streams, {}
        for stream in streams.values():
            await asyncio.to_thread(self.video.remove, stream)

    @contextlib.asynccontextmanager
    async def connection(self, socket: web.WebSocketResponse) -> AsyncIterator[None]:
        """Reserve ownership before the HTTP upgrade, releasing it even if preparation fails."""
        if self.connected:
            raise ServiceConflict("Another Quest session is connected; close its tab first")
        self._owner, self._socket = secrets.token_urlsafe(24), socket
        self.panel = QuestPanel(self.config)
        self.input_state.clear()
        try:
            yield
        finally:
            self.input_state.clear()
            try:
                if socket.prepared:
                    await socket.close()
                await self._clear_streams()
            finally:
                self._owner, self._socket = None, None

    async def run(self, socket: web.WebSocketResponse) -> None:
        """Send the scene and process messages for the reserved viewer connection."""
        if socket is not self._socket or self._owner is None:
            raise ServiceConflict("Quest session closed")
        owner = self._owner
        self._generation = self.video.cameras().generation
        self._video_generation = secrets.token_hex(8)
        scene = Scene(
            bgChildren=[
                MotionControllers(stream=True, left=True, right=True, fps=60),
                *self._videos(owner, self._video_generation),
            ],
            grid=False,
            frameloop="always",
        )
        await socket.send_bytes(msgpack.packb(Set(scene).serialize(), use_bin_type=True))
        await self._receive(socket, owner)

    async def _receive(  # noqa: PLR0912 - dispatch validated clock, layout and controller messages
        self, socket: web.WebSocketResponse, owner: str
    ) -> None:
        nonce = secrets.token_hex(16)
        sent = time.monotonic()
        await socket.send_json(QuestClockChallenge(kind="clock", nonce=nonce))
        offset: float | None = None
        guard_capture: float | None = None
        maintenance = asyncio.create_task(self._maintain(socket, owner))
        try:
            async for message in socket:
                try:
                    if message.type is WSMsgType.TEXT:
                        raw = json.loads(message.data)
                        if isinstance(raw, dict) and raw.get("kind") == "layout":
                            control = QuestLayoutControl.model_validate(raw)
                            await self._layout(socket, control)
                            guard_capture = None
                            continue
                        guard = QuestGuard.model_validate_json(message.data)
                        if guard.kind == "clock" and guard.nonce == nonce and offset is None:
                            if time.monotonic() - sent > self.config.input_timeout:
                                break
                            # Lower bound: capture is never dated later than the client clock reply.
                            offset = sent - guard.client_ms / 1000
                        elif guard.kind == "frame" and offset is not None and guard.frame_ms:
                            guard_capture = guard.frame_ms / 1000 + offset
                            now = time.monotonic()
                            if (
                                0 <= now - guard_capture <= self.config.input_timeout
                                and now - self._panel_updated >= self.config.panel_update_seconds
                            ):
                                dt = min(now - self._panel_updated, 0.1)
                                self._panel_updated = now
                                if self.panel.update(guard, dt):
                                    await self._update_panel(socket)
                    elif message.type is WSMsgType.BINARY:
                        payload = msgpack.unpackb(message.data, raw=False)
                        if (
                            not isinstance(payload, dict)
                            or payload.get("etype") != "CONTROLLER_MOVE"
                        ):
                            continue
                        event = VuerControllerEvent.model_validate(payload)
                        if self.panel.arranging or offset is None or guard_capture is None:
                            self.input_state.clear()
                            continue
                        self.input_state.update(
                            event.value, min(event.ts / 1000 + offset, guard_capture)
                        )
                except (ValueError, TypeError, msgpack.UnpackException):
                    self.input_state.clear()
                    guard_capture = None
        finally:
            maintenance.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await maintenance

    async def _maintain(self, socket: web.WebSocketResponse, owner: str) -> None:
        retries = 0
        while not socket.closed:
            await asyncio.sleep(1)
            snapshot = self.input_state.snapshot()
            # Periodically remount only failed/reset video peers, retaining healthy streams.
            live = self.video.metrics()
            retries += 1
            cameras = self.video.cameras()
            generation = cameras.generation
            primary = next(iter(cameras.sources), None)
            expected = {primary} if primary is not None else set()
            unhealthy = expected != set(self._streams) or any(
                session not in live
                or live[session].connection_state in {"closed", "failed", "disconnected"}
                for session in self._streams.values()
            )
            if generation != self._generation or (unhealthy and retries % 5 == 0):
                changed = generation != self._generation
                self._generation = generation
                self._video_generation = secrets.token_hex(8)
                await self._clear_streams()
                videos = self._videos(owner, self._video_generation)
                event = (
                    Set(
                        Scene(
                            bgChildren=[
                                MotionControllers(stream=True, left=True, right=True, fps=60),
                                *videos,
                            ],
                            grid=False,
                            frameloop="always",
                        )
                    )
                    if changed
                    else Upsert(videos, to="bgChildren")
                )
                await socket.send_bytes(msgpack.packb(event.serialize(), use_bin_type=True))
            await socket.send_json(
                QuestViewerStatus(
                    kind="status",
                    tracking=snapshot.frame is not None,
                    engaged=snapshot.frame.engaged if snapshot.frame else False,
                    video=len(live),
                    arranging=self.panel.arranging,
                )
            )
            if self.panel.arranging:
                await self._preferences(socket)

    async def close(self) -> None:
        if self._socket is not None:
            await self._socket.close()
