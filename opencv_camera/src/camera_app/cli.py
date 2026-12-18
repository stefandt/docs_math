"""Command-line interface for the camera application."""

import argparse
import sys
from typing import Sequence

from .camera import CameraError, run_camera
from .config import CameraConfig
from .diagnostics import print_ffmpeg_info, print_opencv_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Show a live OpenCV camera preview")
    parser.add_argument("--device", type=int, default=0, help="camera index (default: 0)")
    parser.add_argument("--backend", choices=("any", "v4l2"), default="v4l2")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--fourcc",
        default="MJPG",
        metavar="CODE",
        help="four-character pixel format",
    )
    parser.add_argument("--buffer-size", type=int, default=1)
    parser.add_argument("--warmup-frames", type=int, default=10)
    parser.add_argument("--window-name", default="Live Stream")
    parser.add_argument(
        "--info",
        action="store_true",
        help="print OpenCV build diagnostics and exit",
    )
    parser.add_argument(
        "--ffmpeg-info",
        action="store_true",
        help="probe /dev/video0 through FFmpeg and exit",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.info:
        print_opencv_info(sys.stdout)
        return 0
    if args.ffmpeg_info:
        print_ffmpeg_info("/dev/video0", sys.stdout)
        return 0

    try:
        config = CameraConfig(
            device=args.device,
            backend=args.backend,
            width=args.width,
            height=args.height,
            fps=args.fps,
            fourcc=args.fourcc,
            buffer_size=args.buffer_size,
            warmup_frames=args.warmup_frames,
        )
        run_camera(config, args.window_name)
    except (CameraError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0
