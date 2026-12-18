from camera_app.camera import CaptureInfo, fourcc_to_string, warm_up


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
