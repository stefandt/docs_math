"""OpenCV and backend diagnostics."""

from collections import defaultdict
from dataclasses import dataclass
from typing import TextIO

import cv2

from .camera import fourcc_to_string


@dataclass(frozen=True, slots=True)
class BackendTargets:
    """An OpenCV DNN backend and the targets available for it."""

    backend: str
    targets: tuple[str, ...]


def dnn_backend_targets() -> list[BackendTargets]:
    """Discover DNN backends and targets supported by this OpenCV build."""

    backend_names: defaultdict[int, list[str]] = defaultdict(list)
    target_names: defaultdict[int, list[str]] = defaultdict(list)
    for name in dir(cv2.dnn):
        value = getattr(cv2.dnn, name)
        if not isinstance(value, int):
            continue
        if name.startswith("DNN_BACKEND_"):
            backend_names[value].append(name)
        elif name.startswith("DNN_TARGET_"):
            target_names[value].append(name)

    result: list[BackendTargets] = []
    for backend_id, names in sorted(backend_names.items()):
        try:
            available = cv2.dnn.getAvailableTargets(backend_id)
        except cv2.error:
            available = ()
        targets = tuple(
            " / ".join(target_names.get(target_id, [str(target_id)]))
            for target_id in available
        )
        result.append(BackendTargets(" / ".join(names), targets))
    return result


def print_opencv_info(output: TextIO) -> None:
    """Print OpenCV build and acceleration information."""

    print(f"OpenCV: {cv2.__version__} | {cv2.__file__}", file=output)
    print("\n=== cv2.dnn доступні пари backend -> targets ===", file=output)
    for item in dnn_backend_targets():
        targets = ", ".join(item.targets) if item.targets else "(немає доступних target)"
        print(f"  {item.backend} -> {targets}", file=output)

    extra = [
        name
        for name in dir(cv2.dnn)
        if any(key in name.lower() for key in ("onnx", "ort", "engine", "provider"))
    ]
    print("\n=== Інші атрибути ONNX / engine у cv2.dnn ===", file=output)
    print(f"  {extra}", file=output)
    print("\n=== OpenCL ===", file=output)
    print(
        f"  haveOpenCL: {cv2.ocl.haveOpenCL()} | useOpenCL: {cv2.ocl.useOpenCL()}",
        file=output,
    )
    if cv2.ocl.haveOpenCL():
        device = cv2.ocl.Device.getDefault()
        print(f"  Device: {device.name()} | Vendor: {device.vendorName()}", file=output)


def print_ffmpeg_info(device: str, output: TextIO) -> None:
    """Probe a V4L2 device through OpenCV's FFmpeg backend."""

    print(f"\n=== CAP_FFMPEG ({device}) ===", file=output)
    capture = cv2.VideoCapture(device, cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            print("  opened=False (перевірте підключення usbipd або права video)", file=output)
            return
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        capture.set(cv2.CAP_PROP_FPS, 30)
        ok, frame = capture.read()
        fmt = fourcc_to_string(int(capture.get(cv2.CAP_PROP_FOURCC)))
        shape = None if not ok else frame.shape
        print(
            f"  opened=True | read={ok} | fmt={fmt} | shape={shape} | "
            f"fps={capture.get(cv2.CAP_PROP_FPS)}",
            file=output,
        )
    finally:
        capture.release()


# Backwards-compatible names for users of the original module.
def print_cv_info() -> None:
    import sys

    print_opencv_info(sys.stdout)


def print_ffmpeg_video0_info() -> None:
    import sys

    print_ffmpeg_info("/dev/video0", sys.stdout)
