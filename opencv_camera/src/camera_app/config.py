"""Application configuration and validation."""

from dataclasses import dataclass

import cv2

_BACKENDS = {
    "any": cv2.CAP_ANY,
    "v4l2": cv2.CAP_V4L2,
}

# cv2.flip flipCode: 1 = horizontal (mirror), 0 = vertical, -1 = both (180° rotation).
_FLIP_CODES: dict[str, int | None] = {
    "none": None,
    "h": 1,
    "v": 0,
    "both": -1,
}

FLIP_CHOICES = tuple(_FLIP_CODES)


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Settings used to open and configure a camera capture."""

    device: int = 0
    backend: str = "v4l2"
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    fourcc: str = "MJPG"
    buffer_size: int = 1
    warmup_frames: int = 10
    flip: str = "none"

    def __post_init__(self) -> None:
        if self.device < 0:
            raise ValueError("device must be zero or a positive camera index")
        if self.backend not in _BACKENDS:
            choices = ", ".join(sorted(_BACKENDS))
            raise ValueError(f"backend must be one of: {choices}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if len(self.fourcc) != 4 or not self.fourcc.isascii():
            raise ValueError("fourcc must contain exactly four ASCII characters")
        if self.buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        if self.warmup_frames < 0:
            raise ValueError("warmup_frames cannot be negative")
        if self.flip not in _FLIP_CODES:
            raise ValueError(f"flip must be one of: {', '.join(FLIP_CHOICES)}")

    @property
    def backend_id(self) -> int:
        """Return the OpenCV backend constant for this configuration."""

        return _BACKENDS[self.backend]

    @property
    def fourcc_code(self) -> int:
        """Return the numeric FOURCC value expected by OpenCV."""

        return cv2.VideoWriter_fourcc(*self.fourcc)

    @property
    def flip_code(self) -> int | None:
        """Return the ``cv2.flip`` code, or ``None`` when frames are not flipped."""

        return _FLIP_CODES[self.flip]
