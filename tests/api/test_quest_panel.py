"""Room placement and interaction interlock, with no headset required."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import msgpack
import numpy as np
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

from humanoid.config.quest import get_quest_config
from humanoid.hardware.teleop.quest.input import QuestInputState
from humanoid.hardware.teleop.quest.panel import QuestPanel
from humanoid.hardware.teleop.quest.server import create_app
from humanoid.hardware.teleop.quest.session import QuestSession
from humanoid.types.quest import QuestGuard, QuestLayoutControl
from tests.api.test_quest import _video_services, controller_frame


def _guard(*, head_x=0.0, pointer_x=0.0, **kwargs):
    viewer = np.eye(4)
    viewer[:3, 3] = [head_x, 1.6, 0]
    pointer = np.eye(4)
    pointer[0, 3] = pointer_x
    return QuestGuard(
        kind="frame",
        client_ms=1,
        frame_ms=1,
        viewer_pose=viewer.flatten(order="F").tolist(),
        pointer_pose=pointer.flatten(order="F").tolist(),
        **kwargs,
    )


def test_room_panel_stays_put_and_relative_preferences_survive_new_origin():
    panel = QuestPanel(get_quest_config())
    assert panel.update(_guard(), 0.03)
    assert panel.pose is not None
    initial = panel.pose.copy()
    assert not panel.update(_guard(head_x=1), 0.03)
    np.testing.assert_allclose(panel.pose, initial)
    panel.arranging = True
    panel.update(_guard(head_x=1, dragging=True), 0.03)
    panel.update(_guard(head_x=1, pointer_x=0.5, dragging=True, resize=1), 0.1)
    assert panel.preferences.scale > 1
    np.testing.assert_allclose(panel.pose[:3, 3], initial[:3, 3] + [0.5, 0, 0])
    relative = panel.relative_pose().copy()
    panel.reset()
    panel.arranging = False
    panel.update(_guard(head_x=5), 0.03)
    expected = np.eye(4)
    expected[:3, 3] = [5, 1.6, 0]
    assert panel.pose is not None
    np.testing.assert_allclose(panel.pose, expected @ relative)


def test_follow_head_retains_relative_placement_and_resize():
    panel = QuestPanel(get_quest_config())
    panel.preferences.follow_head = True
    panel.update(_guard(), 0.03)
    relative = panel.relative_pose().copy()
    panel.update(_guard(head_x=2), 0.03)
    assert panel.pose is not None and panel.viewer is not None
    np.testing.assert_allclose(panel.pose, panel.viewer @ relative)
    panel.arranging = True
    panel.update(_guard(head_x=2, distance=-1), 0.1)
    assert np.linalg.norm(panel.relative_pose()[:3, 3]) < np.linalg.norm(relative[:3, 3])


def test_unfollow_sends_fixed_world_pose_immediately_and_preserves_video():
    async def run():
        config = get_quest_config()
        session = QuestSession(config, QuestInputState(0.3), _video_services(MagicMock()))
        socket = AsyncMock()
        panel = session.panel
        panel.update(_guard(), 0.03)
        for _ in range(2):
            preferences = panel.preferences.model_copy(deep=True)
            preferences.follow_head = True
            await session._layout(
                socket, QuestLayoutControl(kind="layout", arranging=True, preferences=preferences)
            )
            panel.update(_guard(head_x=2), 0.03)
            assert panel.pose is not None
            followed_pose = panel.pose.copy()
            preferences = panel.preferences.model_copy(deep=True)
            preferences.follow_head = False
            await session._layout(
                socket, QuestLayoutControl(kind="layout", arranging=True, preferences=preferences)
            )
            # Do not depend on another tracking frame to leave native HUD mode.
            event = msgpack.unpackb(socket.send_bytes.call_args.args[0], raw=False)
            properties = event["data"]["nodes"][0]
            assert properties["fixed"] is True
            assert "src" not in properties
            np.testing.assert_allclose(
                np.array(properties["matrix"]).reshape(4, 4, order="F"), followed_pose
            )
            panel.update(_guard(head_x=3), 0.03)
            np.testing.assert_allclose(panel.pose, followed_pose)

    asyncio.run(run())


def test_arrangement_blocks_binary_motion_and_requires_fresh_neutral_rearm():
    async def run():
        backend = MagicMock()
        backend.camera_generation = 0
        backend.camera_frame_services = {}
        backend.stream_telemetry.snapshot.return_value = {}
        inputs = QuestInputState(0.3)
        config = get_quest_config()
        async with (
            TestServer(create_app(config, inputs, _video_services(backend))) as server,
            ClientSession(headers={"Host": f"localhost:{config.port}"}) as client,
            client.ws_connect(server.make_url("/ws")) as socket,
        ):
            await socket.receive()
            clock = await socket.receive_json()
            await socket.send_json(
                {"kind": "clock", "nonce": clock["nonce"], "client_ms": time.time() * 1000}
            )

            async def move(grip, *, x_held=False):
                now = time.time() * 1000
                frame = controller_frame(grip=grip).model_copy(deep=True)
                frame.leftState.aButton = x_held
                await socket.send_json({"kind": "frame", "client_ms": now, "frame_ms": now})
                await socket.send_bytes(
                    msgpack.packb(
                        {
                            "etype": "CONTROLLER_MOVE",
                            "ts": now,
                            "value": frame.model_dump(),
                        }
                    )
                )
                await asyncio.sleep(0.01)

            async def arrange(enabled):
                await socket.send_json({"kind": "layout", "arranging": enabled, "preferences": {}})
                update = msgpack.unpackb((await socket.receive()).data, raw=False)
                assert update["etype"] == "UPDATE"
                # Only transform/size properties change; no peer remount/signaling URL.
                assert "src" not in update["data"]["nodes"][0]
                assert (await socket.receive_json())["kind"] == "preferences"

            await move(False)
            await move(True)
            current = inputs.snapshot().frame
            assert current is not None and current.engaged
            await arrange(True)
            for grip in (False, True, False, True):
                await move(grip)
                assert inputs.snapshot().frame is None
            await arrange(False)
            await move(True)
            assert inputs.snapshot().frame is None
            await move(False, x_held=True)
            assert inputs.snapshot().frame is None  # A ghost-toggle press must not become homing.
            await move(False)
            await move(True)
            current = inputs.snapshot().frame
            assert current is not None and current.engaged
        assert inputs.snapshot().frame is None

    asyncio.run(run())
