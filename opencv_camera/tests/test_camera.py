import numpy as np
import pytest

from camera_app import camera
from camera_app.camera import CameraError, CaptureInfo, format_mismatches, fourcc_to_string, warm_up
from camera_app.config import CameraConfig


def test_fourcc_to_string() -> None:
    assert fourcc_to_string(1196444237) == "MJPG"


def test_capture_info_is_readable() -> None:
    assert str(CaptureInfo("MJPG", 1280, 720, 30.0)) == "MJPG, 1280x720 @ 30 FPS"


class FakeCapture:
    def __init__(self, results: list[bool]) -> None:
        self.results = iter(results)

    def read(self) -> tuple[bool, object | None]:
        ok = next(self.results)
        return ok, object() if ok else None


def test_warm_up_reads_requested_number_of_frames() -> None:
    assert warm_up(FakeCapture([True, True]), 2) is True


def test_warm_up_stops_on_failed_frame() -> None:
    assert warm_up(FakeCapture([True, False, True]), 3) is False


class FakeVideo:
    """Returns the given frames, then reports a read failure."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = iter(frames)

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = next(self.frames, None)
        return frame is not None, frame


class FakeGui:
    """Records imshow() calls instead of opening a real window."""

    def __init__(self, keys: list[int] | None = None, visible: list[float] | None = None) -> None:
        self.shown: list[np.ndarray] = []
        self.keys = iter(keys or [])
        self.visible = iter(visible or [])

    def install(self, monkeypatch: pytest.MonkeyPatch) -> "FakeGui":
        monkeypatch.setattr(camera.cv2, "namedWindow", lambda *args: None)
        monkeypatch.setattr(camera.cv2, "imshow", lambda name, frame: self.shown.append(frame))
        monkeypatch.setattr(camera.cv2, "waitKey", lambda delay: next(self.keys, -1))
        monkeypatch.setattr(
            camera.cv2, "getWindowProperty", lambda name, prop: next(self.visible, 1.0)
        )
        return self


FRAME = np.arange(6, dtype=np.uint8).reshape(2, 3)


def test_stream_stops_on_q(monkeypatch: pytest.MonkeyPatch) -> None:
    gui = FakeGui(keys=[-1, ord("q")]).install(monkeypatch)
    assert camera.stream(FakeVideo([FRAME] * 5)) == 2
    assert len(gui.shown) == 2


def test_stream_stops_when_window_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeGui(visible=[1.0, 0.0]).install(monkeypatch)
    assert camera.stream(FakeVideo([FRAME] * 5)) == 2


def test_stream_raises_when_camera_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeGui().install(monkeypatch)
    with pytest.raises(CameraError, match="after 2 frames"):
        camera.stream(FakeVideo([FRAME, FRAME]))


@pytest.mark.parametrize("flip_code", [None, 1, 0, -1])
def test_stream_flips_frames(monkeypatch: pytest.MonkeyPatch, flip_code: int | None) -> None:
    gui = FakeGui(keys=[ord("q")]).install(monkeypatch)
    camera.stream(FakeVideo([FRAME]), flip_code=flip_code)
    flipped = {1: FRAME[:, ::-1], 0: FRAME[::-1], -1: FRAME[::-1, ::-1]}
    expected = FRAME if flip_code is None else flipped[flip_code]
    np.testing.assert_array_equal(gui.shown[0], expected)


def test_format_mismatches_reports_driver_changes() -> None:
    config = CameraConfig(width=1280, height=720, fps=30, fourcc="MJPG")
    assert format_mismatches(config, CaptureInfo("MJPG", 1280, 720, 30.00003)) == []
    assert format_mismatches(config, CaptureInfo("MJPG", 1280, 720, 0.0)) == []
    assert format_mismatches(config, CaptureInfo("YUYV", 640, 480, 15.0)) == [
        "format MJPG -> YUYV",
        "resolution 1280x720 -> 640x480",
        "fps 30 -> 15",
    ]
