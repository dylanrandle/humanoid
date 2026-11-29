"""Defaults for the latest-command camera overlay."""

from humanoid.types.camera_rendering import CameraGhostConfig

CAMERA_GHOST_CONFIG = CameraGhostConfig(
    state_tolerance=0.15,
    feedback_timeout=0.5,
    history_size=256,
    poll_seconds=0.01,
    near_plane=0.01,
    opacity=0.75,
)
