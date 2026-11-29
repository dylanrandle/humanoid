"""Read-only latest command and feedback history for calibrated camera overlays."""

import itertools
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pinocchio as pin

from humanoid.config.camera_rendering import CAMERA_GHOST_CONFIG
from humanoid.constants import DEFAULT_LCM_URL, Topic
from humanoid.middleware.subscriber import Subscriber
from humanoid.robots.base import Robot
from humanoid.types.camera import CameraImage
from humanoid.types.camera_rendering import CameraGhost, CameraGhostConfig, GhostOutline
from humanoid.types.robot import RobotConfig, RobotState, RobotToolCommand


class CameraGhostService:
    """Own kinematics and subscriptions; renderers only receive optical-space lines.

    Camera extrinsics use feedback near image receipt. Mobile command frames use
    the latest measured base, matching the visualizer and controller convention.
    A command is retained until superseded or this runtime's service is closed.
    """

    def __init__(
        self,
        robot_config: RobotConfig,
        *,
        lcm_url: str = DEFAULT_LCM_URL,
        config: CameraGhostConfig = CAMERA_GHOST_CONFIG,
        collect: bool = True,
    ) -> None:
        self.config = config
        self.robot = Robot(robot_config)
        self._lock = threading.Lock()
        self._states: deque[RobotState] = deque(maxlen=config.history_size)
        self._command: RobotToolCommand | None = None
        self._closed = False
        self._stop = threading.Event()
        self._outlines = self._ghost_outlines()
        self._subscriber = (
            Subscriber([Topic.ROBOT_STATE, Topic.ROBOT_TOOL_COMMAND], url=lcm_url)
            if collect
            else None
        )
        self._worker = threading.Thread(target=self._collect, daemon=True, name="camera-ghost")
        if collect:
            self._worker.start()

    def _ghost_outlines(self) -> dict[int, GhostOutline]:
        """Cache configured ghost geometry, including mimic-driven fingers.

        Primitive geometry uses its local bounds; meshes use the existing collision
        library's hull builder. This loads geometry once, not on the video path.
        """
        robot = self.robot
        gripper = robot.config.gripper
        ghost = gripper.ghost if gripper is not None else None
        if ghost is None or not ghost.meshes:
            return {}
        corners = np.array(list(itertools.product((0, 1), repeat=3)))
        edges = np.array(
            [
                (i, j)
                for i in range(8)
                for j in range(i + 1, 8)
                if np.count_nonzero(corners[i] != corners[j]) == 1
            ]
        )
        outlines = {}
        for index, geometry in enumerate(robot.visual_model.geometryObjects):
            if Path(geometry.meshPath).name not in ghost.meshes:
                continue
            shape = geometry.geometry
            if hasattr(shape, "buildConvexHull"):
                # The return value means the original mesh was already convex,
                # not whether hull construction succeeded.
                shape.buildConvexHull(True, "Qt")
                convex = shape.convex
                vertices = convex.points().copy()
                triangles = np.array(
                    [[convex.polygons(i)[j] for j in range(3)] for i in range(convex.num_polygons)]
                )
                mesh_edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
                outline_edges = np.unique(np.sort(mesh_edges, axis=1), axis=0)
            else:
                shape.computeLocalAABB()
                bounds = shape.aabb_local
                vertices = bounds.min_ + corners * (bounds.max_ - bounds.min_)
                outline_edges = edges
            outlines[index] = GhostOutline(points=vertices, edges=outline_edges)
        return outlines

    def _collect(self) -> None:
        assert self._subscriber is not None
        while not self._stop.wait(self.config.poll_seconds):
            self.observe(
                self._subscriber.receive(Topic.ROBOT_STATE),
                self._subscriber.receive(Topic.ROBOT_TOOL_COMMAND),
            )

    def observe(self, state: RobotState | None, command: RobotToolCommand | None) -> None:
        """Accept ordered finite feedback and routed commands at the transport boundary."""
        with self._lock:
            if self._closed:
                return
            if (
                state is not None
                and np.isfinite(state.timestamp)
                and state.joint_positions.shape == (self.robot.model.nq,)
                and np.isfinite(state.joint_positions).all()
                and (not self._states or state.timestamp > self._states[-1].timestamp)
            ):
                self._states.append(state)
            if command is None or not np.isfinite(command.timestamp):
                return
            if self._command is not None and command.timestamp <= self._command.timestamp:
                return
            matrix = command.pose.homogeneous
            rotation = matrix[:3, :3]
            if not (
                np.isfinite(matrix).all()
                and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                and np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
            ):
                return
            if command.gripper_positions is not None and (
                command.gripper_positions.shape != (len(self.robot.get_gripper_position_indices()),)
                or not np.isfinite(command.gripper_positions).all()
            ):
                return
            self._command = command

    def geometry(self, frame: CameraImage, *, now: float | None = None) -> CameraGhost | None:
        """Project the latest target; offline callers supply the recorded monotonic clock."""
        now = time.perf_counter() if now is None else now
        with self._lock:
            if self._closed or not self._states or self._command is None or not self._outlines:
                return None
            latest = self._states[-1]
            if not 0 <= now - latest.timestamp <= self.config.feedback_timeout:
                return None
            state = min(self._states, key=lambda sample: abs(sample.timestamp - frame.timestamp))
            if abs(state.timestamp - frame.timestamp) > self.config.state_tolerance:
                return None
            robot = self.robot
            if not robot.model.existFrame(frame.frame_id):
                return None
            # Copy Pinocchio placements before subsequent forward-kinematics calls.
            optical = robot.get_frame_pose(frame.frame_id, state.joint_positions).copy()
            q = latest.joint_positions.copy()
            command = self._command
            target = command.pose.copy()
            base = robot.get_base_pose(q)
            if base is not None:
                target = base * target
            if command.gripper_positions is not None:
                indices = robot.get_gripper_position_indices()
                q[indices] = np.clip(
                    command.gripper_positions,
                    robot.model.lowerPositionLimit[indices],
                    robot.model.upperPositionLimit[indices],
                )
            offset = optical.inverse() * target * robot.get_tool_pose(q).inverse()
            pin.updateGeometryPlacements(
                robot.model, robot.data, robot.visual_model, robot.visual_data, q
            )
            outlines = []
            for index, outline in self._outlines.items():
                placement = offset * robot.visual_data.oMg[index]
                outlines.append(
                    GhostOutline(
                        points=outline.points @ placement.rotation.T + placement.translation,
                        edges=outline.edges,
                    )
                )
            return CameraGhost(
                command_timestamp=command.timestamp,
                state_timestamp=state.timestamp,
                outlines=tuple(outlines),
            )

    def close(self) -> None:
        self._stop.set()
        if self._worker.is_alive():
            self._worker.join()
        if self._subscriber is not None:
            self._subscriber.close()
        with self._lock:
            self._closed = True
            self._states.clear()
            self._command = None
