import pytest

from camera_app.config import CameraConfig


def test_default_config_has_expected_camera_settings() -> None:
    config = CameraConfig()

    assert config.device == 0
    assert config.backend == "v4l2"
    assert config.fourcc == "MJPG"
    assert config.fourcc_code == 1196444237


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"height": -1},
        {"fps": 0},
        {"fourcc": "RGB"},
        {"buffer_size": 0},
        {"warmup_frames": -1},
        {"backend": "gstreamer"},
        {"flip": "x"},
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CameraConfig(**kwargs)


@pytest.mark.parametrize(("flip", "code"), [("none", None), ("h", 1), ("v", 0), ("both", -1)])
def test_flip_code_matches_cv2_flip(flip: str, code: int | None) -> None:
    assert CameraConfig(flip=flip).flip_code == code
