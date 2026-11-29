"""Session-local camera placement using stock Vuer's fixed/HUD plane properties."""

import math

import numpy as np

from humanoid.types.quest import MAX_PANEL_DISTANCE, QuestConfig, QuestGuard, QuestPanelPreferences


class QuestPanel:
    def __init__(self, config: QuestConfig) -> None:
        self.config = config
        self.preferences = QuestPanelPreferences()
        self.arranging = False
        self.pose: np.ndarray | None = None
        self.viewer: np.ndarray | None = None
        self._drag_pointer: np.ndarray | None = None
        self._drag_panel: np.ndarray | None = None

    def relative_pose(self) -> np.ndarray:
        if self.preferences.relative_pose is not None:
            return np.array(self.preferences.relative_pose).reshape(4, 4, order="F")
        pitch = -math.radians(self.config.base_down_degrees)
        c, s = math.cos(pitch), math.sin(pitch)
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
        pose[:3, 3] = [0, self.config.panel_distance * s, -self.config.panel_distance * c]
        return pose

    def reset(self) -> None:
        self.pose = self.viewer = self._drag_pointer = self._drag_panel = None

    def release(self) -> None:
        """A new arrange interaction must establish a new controller anchor."""
        self._drag_pointer = self._drag_panel = None

    def remember(self) -> None:
        if self.pose is not None and self.viewer is not None:
            relative = np.linalg.inv(self.viewer) @ self.pose
            if np.linalg.norm(relative[:3, 3]) <= MAX_PANEL_DISTANCE:
                self.preferences.relative_pose = relative.flatten(order="F").tolist()

    def update(self, guard: QuestGuard, dt: float) -> bool:
        """Apply only arrangement gestures; controller motion otherwise leaves room pose fixed."""
        if guard.viewer_pose is None:
            return False
        self.viewer = np.array(guard.viewer_pose).reshape(4, 4, order="F")
        changed = self.pose is None
        if self.pose is None or self.preferences.follow_head:
            self.pose = self.viewer @ self.relative_pose()
        if not self.arranging:
            return changed
        pointer = (
            np.array(guard.pointer_pose).reshape(4, 4, order="F")
            if guard.pointer_pose is not None
            else None
        )
        if guard.dragging and pointer is not None:
            if self._drag_pointer is None:
                self._drag_pointer, self._drag_panel = pointer, self.pose.copy()
            else:
                assert self._drag_panel is not None
                candidate = pointer @ np.linalg.inv(self._drag_pointer) @ self._drag_panel
                if np.linalg.norm(candidate[:3, 3] - self.viewer[:3, 3]) <= MAX_PANEL_DISTANCE:
                    self.pose = candidate
                    changed = True
        else:
            self._drag_pointer = self._drag_panel = None
        if abs(guard.resize) > self.config.panel_deadzone:
            self.preferences.scale = float(
                np.clip(self.preferences.scale + guard.resize * dt, 0.3, 4)
            )
            changed = True
        if abs(guard.distance) > self.config.panel_deadzone:
            direction = self.pose[:3, 3] - self.viewer[:3, 3]
            distance = np.linalg.norm(direction)
            if distance > 0:
                self.pose[:3, 3] = self.viewer[:3, 3] + direction / distance * np.clip(
                    distance + guard.distance * dt, 0.4, 5
                )
                self._drag_pointer = self._drag_panel = None
                changed = True
        if changed:
            self.remember()
        return changed

    def matrix(self) -> list[float]:
        pose = (
            self.relative_pose() if self.preferences.follow_head or self.pose is None else self.pose
        )
        return pose.flatten(order="F").tolist()
