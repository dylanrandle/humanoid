"""Render camera previews without modifying source images or calibration."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from humanoid.config.camera_rendering import CAMERA_GHOST_CONFIG
from humanoid.types.camera import CameraImage, CameraIntrinsics
from humanoid.types.camera_rendering import CameraGhost, CameraGhostConfig, GhostOutline
from humanoid.types.streaming import DisplayFrame

BROWN_DISTORTION_COEFFICIENTS = 5
_BROWN_MODELS = frozenset({"brown_conrady", "modified_brown_conrady", "inverse_brown_conrady"})


def _supports_projection(intrinsics: CameraIntrinsics) -> bool:
    return intrinsics.distortion_model == "none" or (
        intrinsics.distortion_model in _BROWN_MODELS
        and len(intrinsics.distortion_coefficients) == BROWN_DISTORTION_COEFFICIENTS
    )


def project_camera_points(points: np.ndarray, intrinsics: CameraIntrinsics) -> np.ndarray:
    """Project optical-space points to Nx1x2 pixels using the declared calibration.

    Modified/inverse Brown follow librealsense's rs2_project_point_to_pixel:
    tangential terms use radially scaled coordinates with the original radius.
    These models must not be passed to OpenCV as ordinary Brown distortion.
    Callers must clip geometry to positive depth before projection.
    """
    if not _supports_projection(intrinsics):
        raise ValueError(f"Unsupported camera calibration: {intrinsics.distortion_model}")
    if intrinsics.distortion_model in {"modified_brown_conrady", "inverse_brown_conrady"}:
        x, y = (points[:, :2] / points[:, 2, None]).T
        k1, k2, p1, p2, k3 = intrinsics.distortion_coefficients
        radius2 = x * x + y * y
        radial = 1 + k1 * radius2 + k2 * radius2**2 + k3 * radius2**3
        x, y = x * radial, y * radial
        dx = x + 2 * p1 * x * y + p2 * (radius2 + 2 * x * x)
        dy = y + 2 * p2 * x * y + p1 * (radius2 + 2 * y * y)
        return np.column_stack(
            (dx * intrinsics.fx + intrinsics.cx, dy * intrinsics.fy + intrinsics.cy)
        ).reshape(-1, 1, 2)
    camera = np.array(
        [[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1]],
        dtype=float,
    )
    distortion = np.array(
        intrinsics.distortion_coefficients if intrinsics.distortion_model != "none" else ()
    )
    projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera, distortion)
    return projected


def compose_camera_views(  # noqa: PLR0913 - source images and independent composition options
    primary: CameraImage | DisplayFrame | None,
    secondary: CameraImage | DisplayFrame | None,
    *,
    inset_fraction: float,
    inset_margin: float,
    labels: tuple[str, str],
    include_inset: bool,
) -> DisplayFrame | None:
    """Preserve source pixels and use the oldest available image's timestamp.

    The inset fraction scales both primary dimensions; margin is a fraction of
    its height. Labels identify the primary and secondary cameras when unavailable.
    Without an inset, pass through the primary frame. Return None if no image is available.
    """
    if not include_inset:
        return (
            DisplayFrame(data=primary.data, timestamp=primary.timestamp)
            if primary is not None
            else None
        )
    anchor = primary if primary is not None else secondary
    if anchor is None:
        return None
    image = (
        Image.fromarray(primary.data)
        if primary is not None
        else Image.new("RGB", (anchor.data.shape[1], anchor.data.shape[0]))
    )
    if primary is None:
        ImageDraw.Draw(image).text((20, 20), f"{labels[0]} UNAVAILABLE", fill="white")
    width, height = image.size
    inset_size = (
        max(1, round(width * inset_fraction)),
        max(1, round(height * inset_fraction)),
    )
    inset = Image.new("RGB", inset_size)
    if secondary is None:
        ImageDraw.Draw(inset).text((8, 8), f"{labels[1]} UNAVAILABLE", fill="white")
    else:
        secondary_image = Image.fromarray(secondary.data)
        secondary_image.thumbnail(inset_size)
        inset.paste(
            secondary_image,
            (
                (inset.width - secondary_image.width) // 2,
                (inset.height - secondary_image.height) // 2,
            ),
        )
    margin = max(1, round(height * inset_margin))
    origin = (max(0, width - inset.width - margin), margin)
    image.paste(inset, origin)
    ImageDraw.Draw(image).rectangle(
        (origin[0], origin[1], origin[0] + inset.width - 1, origin[1] + inset.height - 1),
        outline="white",
        width=2,
    )
    return DisplayFrame(
        data=np.asarray(image),
        timestamp=min(frame.timestamp for frame in (primary, secondary) if frame is not None),
    )


def render_camera_ghost(
    frame: CameraImage,
    ghost: CameraGhost | None,
    *,
    now: float,
    config: CameraGhostConfig = CAMERA_GHOST_CONFIG,
) -> DisplayFrame:
    """Draw a translucent command outline before composition, leaving raw pixels intact.

    Supports undistorted and RealSense Brown-Conrady RGB variants. Unknown distortion
    is reported unavailable instead of drawing a misleading projection. No depth
    occlusion is inferred. Image timestamps retain their original receipt meaning.
    """
    image = frame.data.copy()
    intrinsics = frame.intrinsics
    supported = _supports_projection(intrinsics)
    if ghost is None or not supported:
        label = "GHOST UNAVAILABLE" if supported else "GHOST: UNSUPPORTED CALIBRATION"
    else:
        overlay = image.copy()
        for outline in ghost.outlines:
            points = _clip_outline(outline, config.near_plane)
            if len(points) == 0:
                continue
            projected = project_camera_points(points, intrinsics)
            if not np.isfinite(projected).all():
                continue
            hull = cv2.convexHull(np.clip(projected, -(2**29), 2**29).astype(np.float32))
            # OpenCV clips these edges to the image in native code. Bounded int32
            # coordinates avoid overflow for geometry intersecting the near plane.
            cv2.polylines(
                overlay, [np.rint(hull).astype(np.int32)], True, (70, 240, 255), 2, cv2.LINE_AA
            )
        image = cv2.addWeighted(overlay, config.opacity, image, 1 - config.opacity, 0)
        label = (
            f"COMMAND {max(0, now - ghost.command_timestamp) * 1000:.0f} ms"
            f" | IMAGE {max(0, now - frame.timestamp) * 1000:.0f} ms"
        )
    cv2.putText(
        image,
        label,
        (8, image.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return DisplayFrame(data=image, timestamp=frame.timestamp)


def _clip_outline(outline: GhostOutline, near: float) -> np.ndarray:
    """Intersect convex edges with the optical near plane before projecting its silhouette."""
    points = outline.points
    inside = points[:, 2] >= near
    if inside.all():
        return points
    if not inside.any():
        return np.empty((0, 3))
    crossing = inside[outline.edges[:, 0]] != inside[outline.edges[:, 1]]
    a, b = points[outline.edges[crossing]].transpose(1, 0, 2)
    fractions = (near - a[:, 2]) / (b[:, 2] - a[:, 2])
    return np.concatenate((points[inside], a + fractions[:, None] * (b - a)))


def annotate_camera_view(frame: DisplayFrame, lines: tuple[str, ...]) -> DisplayFrame:
    """Put arrangement feedback in the video so it remains visible inside immersive XR."""
    image = Image.fromarray(frame.data)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 8 + 14 * len(lines)), fill=(15, 30, 45))
    for index, line in enumerate(lines):
        draw.text((8, 4 + 14 * index), line, fill="white")
    return DisplayFrame(data=np.asarray(image), timestamp=frame.timestamp)
