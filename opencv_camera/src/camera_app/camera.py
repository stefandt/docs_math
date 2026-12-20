"""Camera lifecycle, configuration and live preview."""

import sys
from dataclasses import dataclass

import cv2

from .config import CameraConfig


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or read."""


@dataclass(frozen=True, slots=True)
class CaptureInfo:
    """The values actually reported by the camera driver."""

    fourcc: str
    width: int
    height: int
    fps: float

    def __str__(self) -> str:
        return f"{self.fourcc}, {self.width}x{self.height} @ {self.fps:g} FPS"


def fourcc_to_string(value: int) -> str:
    """Convert OpenCV's numeric FOURCC representation to readable text."""

    chars = [chr((int(value) >> (8 * index)) & 0xFF) for index in range(4)]
    return "".join(chars).rstrip("\x00") or "????"


def capture_info(capture: cv2.VideoCapture) -> CaptureInfo:
    """Read the effective capture settings from an opened device."""

    return CaptureInfo(
        fourcc=fourcc_to_string(int(capture.get(cv2.CAP_PROP_FOURCC))),
        width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(capture.get(cv2.CAP_PROP_FPS)),
    )


def configure_capture(capture: cv2.VideoCapture, config: CameraConfig) -> CaptureInfo:
    """Request the configured format and return what the driver accepted."""

    capture.set(cv2.CAP_PROP_FOURCC, config.fourcc_code)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
    capture.set(cv2.CAP_PROP_FPS, config.fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, config.buffer_size)
    return capture_info(capture)


def open_capture(config: CameraConfig) -> cv2.VideoCapture:
    """Open and configure a camera, raising a useful error on failure."""

    capture = cv2.VideoCapture(config.device, config.backend_id)
    if not capture.isOpened():
        capture.release()
        raise CameraError(
            f"cannot open camera {config.device} with backend {config.backend}"
        )

    try:
        configure_capture(capture, config)
    except Exception:
        capture.release()
        raise
    return capture


def warm_up(capture: cv2.VideoCapture, frame_count: int) -> bool:
    """Discard initial frames and report whether the last read succeeded."""

    if frame_count == 0:
        return True
    ok = False
    for _ in range(frame_count):
        ok, _ = capture.read()
        if not ok:
            return False
    return ok


def format_mismatches(config: CameraConfig, info: CaptureInfo) -> list[str]:
    """Describe requested settings that the driver replaced with other values."""

    mismatches = []
    if info.fourcc != config.fourcc:
        mismatches.append(f"format {config.fourcc} -> {info.fourcc}")
    if (info.width, info.height) != (config.width, config.height):
        mismatches.append(
            f"resolution {config.width}x{config.height} -> {info.width}x{info.height}"
        )
    # Drivers often report e.g. 30.000030 for 30 FPS; 0 means "unknown", not a mismatch.
    if info.fps > 0 and abs(info.fps - config.fps) > 0.5:
        mismatches.append(f"fps {config.fps:g} -> {info.fps:g}")
    return mismatches


def window_closed(window_name: str) -> bool:
    """Return True once the user has closed the preview window."""

    return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1


def stream(
    capture: cv2.VideoCapture,
    window_name: str = "Live Stream",
    flip_code: int | None = None,
) -> int:
    """Display frames until ``q`` is pressed or the window is closed.

    ``flip_code`` is passed to ``cv2.flip`` (1 horizontal, 0 vertical, -1 both);
    ``None`` shows frames as captured. Returns the number of frames displayed.
    Raises ``CameraError`` if the camera stops delivering frames. The caller owns
    the capture and remains responsible for releasing it.
    """

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    displayed = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            raise CameraError(f"camera stopped delivering frames after {displayed} frames")
        if flip_code is not None:
            frame = cv2.flip(frame, flip_code)
        cv2.imshow(window_name, frame)
        displayed += 1
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break
        # imshow() would silently re-create a window closed with the title-bar button.
        if window_closed(window_name):
            break
    return displayed


def run_camera(config: CameraConfig, window_name: str = "Live Stream") -> int:
    """Run a complete camera session and always release native resources."""

    capture = open_capture(config)
    try:
        if not warm_up(capture, config.warmup_frames):
            raise CameraError("camera did not provide a frame during warm-up")
        info = capture_info(capture)
        print(f"Camera: {info}")
        mismatches = format_mismatches(config, info)
        if mismatches:
            print(f"Warning: driver changed {', '.join(mismatches)}", file=sys.stderr)
        return stream(capture, window_name, config.flip_code)
    finally:
        capture.release()
        cv2.destroyAllWindows()
