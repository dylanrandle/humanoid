"""Geometry and timing passed to camera preview rendering."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, kw_only=True)
class GripperGhostConfig:
    """Gripper visual geometry selected for the camera command ghost.

    Mesh file basenames select visual geometry across the robot model. Parent
    frames and placements come from the model. Empty meshes disables the ghost.
    """

    meshes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(not name.strip() or "/" in name or "\\" in name for name in self.meshes) or len(
            set(self.meshes)
        ) != len(self.meshes):
            raise ValueError("Ghost meshes must be unique nonempty file basenames.")


@dataclass(frozen=True)
class GhostOutline:
    """Convex tool-part vertices and edge indices, in a documented caller frame."""

    points: np.ndarray
    edges: np.ndarray


@dataclass(frozen=True)
class CameraGhost:
    """Convex gripper outlines in optical coordinates (x right, y down, z forward)."""

    command_timestamp: float
    state_timestamp: float
    outlines: tuple[GhostOutline, ...] = ()


@dataclass(frozen=True)
class CameraGhostConfig:
    state_tolerance: float
    feedback_timeout: float
    history_size: int
    poll_seconds: float
    near_plane: float
    opacity: float
