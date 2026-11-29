"""Latest routed targets, historical optical frames, and immutable camera overlays."""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from humanoid.api.services.camera_ghost import CameraGhostService
from humanoid.config import ROBOT_CONFIGS
from humanoid.types.camera import CameraEncoding, CameraImage, CameraIntrinsics
from humanoid.types.camera_rendering import CameraGhost, GhostOutline, GripperGhostConfig
from humanoid.types.robot import RobotState, RobotToolCommand
from humanoid.utils.camera_rendering import project_camera_points, render_camera_ghost

BOX_CORNER_COUNT = 8


def image(timestamp=10.0, frame_id="camera"):
    return CameraImage(
        timestamp=timestamp,
        device_timestamp=100,
        timestamp_domain="device",
        frame_number=1,
        frame_id=frame_id,
        serial_number="test",
        encoding=CameraEncoding.RGB8,
        data=np.zeros((240, 320, 3), dtype=np.uint8),
        intrinsics=CameraIntrinsics(
            width=320,
            height=240,
            fx=200,
            fy=200,
            cx=160,
            cy=120,
            distortion_model="none",
            distortion_coefficients=(),
        ),
    )


def triangle_ghost(points: list[list[float]]) -> CameraGhost:
    outline = GhostOutline(
        points=np.array(points, dtype=float), edges=np.array([[0, 1], [1, 2], [2, 0]])
    )
    return CameraGhost(command_timestamp=10, state_timestamp=10, outlines=(outline,))


def test_outline_projection_and_source_immutability():
    frame = image()
    ghost = triangle_ghost([[0, 0, 1], [0.2, 0, 1], [0, 0.2, 1]])
    result = render_camera_ghost(frame, ghost, now=10)
    assert result.data[120, 180, 1] > result.data[120, 180, 0]  # Horizontal edge.
    assert result.data[140, 160, 1] > result.data[140, 160, 0]  # Vertical edge.
    assert not frame.data.any()
    assert result.timestamp == frame.timestamp


@pytest.mark.parametrize(
    "model,coefficients",
    [
        ("unknown", (0,) * 5),
        ("brown_conrady", ()),
        ("modified_brown_conrady", ()),
        ("inverse_brown_conrady", ()),
    ],
)
def test_unsupported_calibration_does_not_draw_a_target(model, coefficients):
    frame = image()
    frame = replace(
        frame,
        intrinsics=replace(
            frame.intrinsics, distortion_model=model, distortion_coefficients=coefficients
        ),
    )
    ghost = triangle_ghost([[0, 0, 1], [0.2, 0, 1], [0, 0.2, 1]])
    result = render_camera_ghost(frame, ghost, now=10)
    assert not result.data[:200].any()
    assert result.data[200:].any()  # Unavailable status remains visible.
    with pytest.raises(ValueError, match="Unsupported camera calibration"):
        project_camera_points(np.array([[0, 0, 1.0]]), frame.intrinsics)


@pytest.mark.parametrize(
    "model,expected",
    [
        ("none", [[507.958740, 126.365906], [65.555969, 408.183350], [404.731445, 397.131683]]),
        (
            "brown_conrady",
            [[505.924622, 127.738342], [69.995544, 405.513550], [404.096100, 395.899506]],
        ),
        (
            "modified_brown_conrady",
            [[505.919830, 127.741203], [69.985977, 405.519958], [404.094604, 395.896973]],
        ),
        (
            "inverse_brown_conrady",
            [[505.919830, 127.741203], [69.985977, 405.519958], [404.094604, 395.896973]],
        ),
    ],
)
def test_projection_matches_realsense_sdk(model, expected):
    # Reference pixels from pyrealsense2 2.59.1 on Triskel, using its wrist RGB
    # calibration. Nonzero radial AND tangential terms distinguish these models.
    intrinsics = CameraIntrinsics(
        width=640,
        height=480,
        fx=387.1024475097656,
        fy=386.8082580566406,
        cx=314.40753173828125,
        cy=242.40838623046875,
        distortion_model=model,
        distortion_coefficients=(
            -0.05414160341024399,
            0.058691345155239105,
            0.00041146008879877627,
            0.0012516409624367952,
            -0.01888035424053669,
        ),
    )
    points = np.array([[0.5, -0.3, 1], [-0.45, 0.3, 0.7], [0.07, 0.12, 0.3]])
    pixels = project_camera_points(points, intrinsics).reshape(-1, 2)
    np.testing.assert_allclose(pixels, expected, atol=0.0001, rtol=0)


@pytest.mark.parametrize("model", ["modified_brown_conrady", "inverse_brown_conrady"])
def test_zero_distortion_realsense_ghost_matches_pinhole(model):
    frame = image()
    ghost = triangle_ghost([[0, 0, 1], [0.2, 0, 1], [0, 0.2, 1]])
    calibrated = replace(
        frame,
        intrinsics=replace(
            frame.intrinsics, distortion_model=model, distortion_coefficients=(0.0,) * 5
        ),
    )
    expected = render_camera_ghost(frame, ghost, now=10)
    actual = render_camera_ghost(calibrated, ghost, now=10)
    np.testing.assert_array_equal(actual.data, expected.data)


def test_brown_projection_differs_from_undistorted():
    frame = image()
    ghost = triangle_ghost([[0.4, 0, 1], [0.6, 0, 1], [0.4, 0.2, 1]])
    distorted = replace(
        frame,
        intrinsics=replace(
            frame.intrinsics,
            distortion_model="brown_conrady",
            distortion_coefficients=(1, 0, 0, 0, 0),
        ),
    )
    a = render_camera_ghost(frame, ghost, now=10)
    b = render_camera_ghost(distorted, ghost, now=10)
    assert not np.array_equal(a.data, b.data)


def test_convex_outline_crossing_near_plane_is_clipped_without_mutation():
    frame = image()
    outline = GhostOutline(
        points=np.array([[-0.1, 0.1, -1], [0.1, 0.1, 1], [0, -0.1, 1]]),
        edges=np.array([[0, 1], [1, 2], [2, 0]]),
    )
    original = outline.points.copy()
    ghost = CameraGhost(command_timestamp=10, state_timestamp=10, outlines=(outline,))
    result = render_camera_ghost(frame, ghost, now=10)
    assert result.data[:200].any()
    np.testing.assert_array_equal(original, outline.points)
    behind = replace(outline, points=np.array([[-1, 0, -1], [1, 0, -1], [0, 1, -1]]))
    result = render_camera_ghost(frame, replace(ghost, outlines=(behind,)), now=10)
    assert not result.data[:200].any()


@pytest.fixture
def service():
    result = CameraGhostService(ROBOT_CONFIGS["triskel"], collect=False)
    yield result
    result.close()


def state_for(service, timestamp):
    q = next(iter(service.robot.config.homing_presets.values())).copy()
    return RobotState(
        timestamp=timestamp,
        joint_positions=q,
        joint_velocities=np.zeros(service.robot.model.nv),
        actuator_temperatures=np.zeros(0),
    )


@pytest.mark.parametrize("robot_name", ["panda", "so101"])
def test_robot_without_ghost_config_has_no_camera_ghost(robot_name):
    config = ROBOT_CONFIGS[robot_name]
    assert config.gripper is not None
    assert config.gripper.ghost is None
    service = CameraGhostService(config, collect=False)
    try:
        state = state_for(service, 10.0)
        service.observe(state, RobotToolCommand(10.0, pin.SE3.Identity()))
        assert not service._outlines
        assert service.geometry(image(10.0, config.tool.frame), now=10.0) is None
    finally:
        service.close()


@pytest.mark.parametrize("ghost", [None, GripperGhostConfig()])
def test_missing_or_empty_ghost_config_disables_triskel_overlay(ghost):
    original = ROBOT_CONFIGS["triskel"]
    assert original.gripper is not None
    config = replace(original, gripper=replace(original.gripper, ghost=ghost))
    service = CameraGhostService(config, collect=False)
    try:
        mount = next(iter(config.cameras.values())).simulation
        assert mount is not None
        camera = mount.rgb_frame
        service.observe(state_for(service, 10.0), RobotToolCommand(10.0, pin.SE3.Identity()))
        assert not service._outlines
        assert service.geometry(image(10.0, camera), now=10.0) is None
    finally:
        service.close()


def test_latest_command_updates_the_same_image_and_retains_commanded_gripper(service):
    now = time.perf_counter()
    state = state_for(service, now)
    mount = next(iter(service.robot.config.cameras.values())).simulation
    frame = image(now, mount.rgb_frame)
    optical = service.robot.get_frame_pose(frame.frame_id, state.joint_positions).copy()
    base = service.robot.get_base_pose(state.joint_positions).copy()
    target = base.inverse() * optical * pin.SE3(np.eye(3), np.array([0.0, 0.0, 0.6]))
    indices = service.robot.get_gripper_position_indices()
    closed = service.robot.model.lowerPositionLimit[indices].copy()
    opened = service.robot.model.upperPositionLimit[indices].copy()
    command = RobotToolCommand(now, target, closed)
    service.observe(state, command)
    first = service.geometry(frame)
    assert first is not None
    assert any(len(outline.points) > BOX_CORNER_COUNT for outline in first.outlines)
    assert {
        service.robot.model.frames[
            service.robot.visual_model.geometryObjects[index].parentFrame
        ].name
        for index in service._outlines
    } == {"finger_1_link", "finger_2_link"}
    assert {
        Path(service.robot.visual_model.geometryObjects[index].meshPath).name
        for index in service._outlines
    } == {"finger_1_fin.stl", "finger_2_fin.stl"}
    assert len(first.outlines) == len(service.robot.config.gripper.ghost.meshes)
    shifted = target.copy()
    shifted.translation += base.rotation.T @ optical.rotation @ np.array([0.1, 0, 0])
    service.observe(None, RobotToolCommand(now + 0.01, shifted, closed))
    moved = service.geometry(frame)
    assert moved is not None
    for a, b in zip(first.outlines, moved.outlines, strict=True):
        np.testing.assert_allclose(a.points + np.array([0.1, 0, 0]), b.points, atol=1e-8)
    service.observe(None, RobotToolCommand(now + 0.02, shifted, opened))
    second = service.geometry(frame)
    assert second is not None
    assert any(
        not np.allclose(a.points + np.array([0.1, 0, 0]), b.points)
        for a, b in zip(first.outlines, second.outlines, strict=True)
    )
    a = render_camera_ghost(frame, first, now=now)
    b = render_camera_ghost(frame, second, now=now)
    assert not np.array_equal(a.data[:200], b.data[:200])
    service.observe(None, command)  # Reordered transport cannot restore an older target.
    assert service.geometry(frame).command_timestamp == second.command_timestamp
    assert not frame.data.any()


def test_recorded_clock_preserves_feedback_freshness(service):
    state = state_for(service, 10.0)
    camera = next(iter(service.robot.config.cameras.values())).simulation.rgb_frame
    frame = image(state.timestamp, camera)
    service.observe(state, RobotToolCommand(9.0, pin.SE3.Identity()))
    assert service.geometry(frame, now=10.1) is not None
    assert service.geometry(frame, now=9.9) is None
    assert service.geometry(frame, now=10.0 + service.config.feedback_timeout + 0.01) is None


def test_moving_base_uses_image_time_camera_and_latest_command_frame(service):
    now = time.perf_counter()
    state = state_for(service, now - 0.05)
    latest = replace(state, timestamp=now, joint_positions=state.joint_positions.copy())
    latest.joint_positions[0] += 0.2  # Planar root translation, not a tool articulation.
    camera = next(iter(service.robot.config.cameras.values())).simulation.rgb_frame
    frame = image(state.timestamp, camera)
    optical = service.robot.get_frame_pose(camera, state.joint_positions).copy()
    command = RobotToolCommand(now, pin.SE3.Identity())
    service.observe(state, command)
    before = service.geometry(frame)
    assert before is not None
    old_base = service.robot.get_base_pose(state.joint_positions).copy()
    service.observe(latest, None)
    ghost = service.geometry(frame)
    new_base = service.robot.get_base_pose(latest.joint_positions)
    shift = optical.rotation.T @ (new_base.translation - old_base.translation)
    assert ghost is not None
    for a, b in zip(before.outlines, ghost.outlines, strict=True):
        np.testing.assert_allclose(a.points + shift, b.points, atol=1e-8)
    assert ghost.state_timestamp == state.timestamp
    assert service.geometry(replace(frame, timestamp=now - 10)) is None
    assert service.geometry(replace(frame, frame_id="missing")) is None
    service.close()
    assert service.geometry(frame) is None
