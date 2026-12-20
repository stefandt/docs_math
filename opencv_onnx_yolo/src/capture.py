from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def resolve_v4l2_index(device: str | int) -> int:
    """Перетворює '/dev/video0' (або симлінк /dev/v4l/by-id/...) у числовий індекс V4L2."""
    if isinstance(device, int):
        return device
    if str(device).isdigit():
        return int(device)
    real = os.path.realpath(device)
    match = re.search(r"video(\d+)$", real)
    if not match:
        raise ValueError(f"V4L2: не вдалося визначити числовий індекс із '{device}' (resolved: '{real}')")
    return int(match.group(1))


def _decode_fourcc(code: int) -> str:
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))


class CaptureEngine(ABC):
    name: str
    is_live: bool = True

    @abstractmethod
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Повертає (True, writable BGR ndarray) або (False, None)."""

    @abstractmethod
    def release(self) -> None:
        """Коректно звільняє камеру або завершує дочірній процес."""

    def __enter__(self) -> "CaptureEngine":
        return self

    def __exit__(self, *args) -> None:
        self.release()


class V4L2Engine(CaptureEngine):
    """Пряме захоплення OpenCV через драйвер Linux V4L2 у режимі MJPG."""

    name = "V4L2"

    def __init__(
        self,
        device: str | int = "/dev/video0",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        pixel_format: str = "MJPG",
        warmup_frames: int = 3,
    ) -> None:
        index = resolve_v4l2_index(device)
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"V4L2: не вдалося відкрити /dev/video{index}")

        # Критично для WSL2 + usbipd-win: задаємо FOURCC (MJPG) ДО розміру, FPS та першого read()
        if pixel_format:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*pixel_format))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self.cap.set(cv2.CAP_PROP_FPS, float(fps))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_fmt = _decode_fourcc(int(self.cap.get(cv2.CAP_PROP_FOURCC)))
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        print(f"[V4L2] /dev/video{index}: {actual_fmt} {actual_w}x{actual_h} @ {actual_fps:.1f} FPS")

        if pixel_format and actual_fmt.strip().upper() != pixel_format.upper():
            print(
                f"[WARN] V4L2 повернув '{actual_fmt}' замість '{pixel_format}'. "
                "У WSL2 через usbipd-win формат YUYV часто обрізає кадри!"
            )

        for _ in range(max(0, warmup_frames)):
            self.cap.read()

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        return True, frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


class FFmpegSubprocessEngine(CaptureEngine):
    """Захоплення /dev/video* через системний ffmpeg CLI (обходить колізію input_format у CAP_FFMPEG)."""

    name = "FFmpeg"

    def __init__(
        self,
        device: str = "/dev/video0",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        pixel_format: str = "mjpeg",
    ) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("FFmpeg не знайдено. Встановіть: sudo apt install -y ffmpeg")

        self.width = int(width)
        self.height = int(height)
        self.frame_bytes = self.width * self.height * 3

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-f", "v4l2",
            *(["-input_format", pixel_format.lower()] if pixel_format else []),
            "-video_size", f"{self.width}x{self.height}",
            "-framerate", str(int(fps)),
            "-i", str(device),
            "-an",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "pipe:1",
        ]
        # stderr не перехоплюємо, щоб помилки ffmpeg одразу були видні у терміналі без deadlock
        self.proc: Optional[subprocess.Popen[bytes]] = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, bufsize=0
        )
        print(f"[FFmpeg] {device}: {pixel_format or 'auto'} {self.width}x{self.height} @ {fps} FPS -> bgr24 pipe")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.proc is None or self.proc.stdout is None:
            return False, None

        buf = bytearray(self.frame_bytes)
        view = memoryview(buf)
        received = 0
        try:
            while received < self.frame_bytes:
                n = self.proc.stdout.readinto(view[received:])
                if not n:
                    return False, None
                received += n
        finally:
            view.release()

        frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3))
        return True, frame

    def interrupt(self) -> None:
        """Завершує ffmpeg, щоб розблокувати read() в іншому потоці."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def release(self) -> None:
        if self.proc is None:
            return
        if self.proc.stdout is not None:
            try:
                self.proc.stdout.close()
            except OSError:
                pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None


class GStreamerEngine(CaptureEngine):
    """Захоплення /dev/video* через конвеєр GStreamer із вбудованим drop=true."""

    name = "GStreamer"

    def __init__(
        self,
        device: str = "/dev/video0",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        pixel_format: str = "mjpg",
    ) -> None:
        # mjpg: камера віддає JPEG (потрібен jpegdec); raw: камера віддає YUYV/NV12 без декодування
        if pixel_format.lower() in ("raw", "yuyv", "none"):
            caps = f"video/x-raw,width={int(width)},height={int(height)},framerate={int(fps)}/1 ! "
        else:
            caps = f"image/jpeg,width={int(width)},height={int(height)},framerate={int(fps)}/1 ! jpegdec ! "
        pipeline = (
            f"v4l2src device={device} ! {caps}"
            f"videoconvert ! video/x-raw,format=BGR ! "
            f"appsink drop=true max-buffers=1 sync=false"
        )
        self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            raise RuntimeError(
                "GStreamer: не вдалося відкрити конвеєр.\n"
                f"Pipeline: {pipeline}\n"
                "Перевірте: sudo apt install -y gstreamer1.0-plugins-base gstreamer1.0-plugins-good"
            )
        print(f"[GStreamer] {pipeline}")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        return True, frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


class FFmpegStreamOrFileEngine(CaptureEngine):
    """Нативний cv2.CAP_FFMPEG для відеофайлів (.mp4/.mkv) та мережевих потоків (RTSP/HTTP)."""

    name = "FFmpeg-Native"

    def __init__(self, source: str) -> None:
        self.is_live = source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://"))
        self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if not self.cap.isOpened():
            raise RuntimeError(f"FFmpeg (CAP_FFMPEG): не вдалося відкрити джерело '{source}'")
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        print(f"[FFmpeg-Native] {source}: {w}x{h} @ {fps:.1f} FPS")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        return True, frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


class ImageSourceEngine(CaptureEngine):
    """Одноразове читання статичного зображення для швидкого тесту без камери."""

    name = "Image"
    is_live = False

    def __init__(self, path: str | Path) -> None:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Не вдалося прочитати зображення: {path}")
        self._frame: Optional[np.ndarray] = img
        self._consumed = False
        print(f"[Image] {path}: {img.shape[1]}x{img.shape[0]}")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._consumed or self._frame is None:
            return False, None
        self._consumed = True
        return True, self._frame.copy()

    def release(self) -> None:
        self._frame = None


class ThreadedCapture(CaptureEngine):
    """Фоновий читач останнього кадру: усуває затримку, коли інференс повільніший за камеру."""

    def __init__(self, engine: CaptureEngine) -> None:
        self.engine = engine
        self.name = f"{engine.name}+Thread"
        self.is_live = engine.is_live

        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._last_returned_seq = -1
        self._eof = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.engine.read()
            if not ok or frame is None:
                with self._lock:
                    self._eof = True
                break
            with self._lock:
                self._latest = frame
                self._frame_seq += 1

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        deadline = time.monotonic() + 5.0
        while not self._stop.is_set():
            with self._lock:
                if self._latest is not None and self._frame_seq != self._last_returned_seq:
                    self._last_returned_seq = self._frame_seq
                    return True, self._latest  # _loop лише підміняє посилання, тож копія не потрібна
                if self._eof:
                    return False, None
            if time.monotonic() > deadline:
                return False, None
            time.sleep(0.002)
        return False, None

    def release(self) -> None:
        self._stop.set()
        interrupt = getattr(self.engine, "interrupt", None)
        if callable(interrupt):
            interrupt()  # розблокувати read(), що чекає на пайп
        self._thread.join(timeout=3.0)
        if self._thread.is_alive():
            # Звільняти VideoCapture, поки інший потік у read(), небезпечно — краще залишити демону.
            print("[WARN] Потік захоплення ще у read(); ресурс камери звільниться при виході процесу.")
            return
        self.engine.release()


def is_camera_source(source: str) -> bool:
    s = str(source).strip()
    return s.isdigit() or s.startswith("/dev/video") or s.startswith("/dev/v4l/")


# Нормалізація --pixel-format для кожного рушія: у V4L2 це FOURCC рівно з 4 символів,
# у ffmpeg — назва -input_format. "" означає «не задавати формат, хай камера вибере сама».
_PIXEL_FORMAT_ALIASES = {"mjpg": "mjpg", "mjpeg": "mjpg", "yuyv": "yuyv", "yuyv422": "yuyv", "yuy2": "yuyv",
                         "raw": "raw", "none": "none", "": "none"}
_V4L2_FOURCC = {"mjpg": "MJPG", "yuyv": "YUYV", "raw": "", "none": ""}
_FFMPEG_INPUT_FORMAT = {"mjpg": "mjpeg", "yuyv": "yuyv422", "raw": "", "none": ""}


def _canonical_pixel_format(pixel_format: str) -> str:
    key = str(pixel_format or "").strip().lower()
    if key not in _PIXEL_FORMAT_ALIASES:
        raise ValueError(f"Невідомий --pixel-format '{pixel_format}'. Дозволено: mjpg, yuyv, raw, none")
    return _PIXEL_FORMAT_ALIASES[key]


def v4l2_fourcc(pixel_format: str) -> str:
    """FOURCC для CAP_PROP_FOURCC ("" — не задавати)."""
    return _V4L2_FOURCC[_canonical_pixel_format(pixel_format)]


def ffmpeg_input_format(pixel_format: str) -> str:
    """Значення для ffmpeg -input_format ("" — прапорець не передавати)."""
    return _FFMPEG_INPUT_FORMAT[_canonical_pixel_format(pixel_format)]


def create_capture(
    source: str = "/dev/video0",
    engine: str = "v4l2",
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    threaded: bool = False,
    pixel_format: str = "mjpg",
) -> CaptureEngine:
    src_str = str(source).strip()

    if src_str.lower().startswith(("rtsp://", "rtsps://", "http://", "https://", "udp://")):
        cap: CaptureEngine = FFmpegStreamOrFileEngine(src_str)
    elif is_camera_source(src_str):
        eng = engine.lower()
        if eng == "v4l2":
            cap = V4L2Engine(device=src_str, width=width, height=height, fps=fps,
                             pixel_format=v4l2_fourcc(pixel_format))
        elif eng == "ffmpeg":
            device = f"/dev/video{src_str}" if src_str.isdigit() else src_str
            cap = FFmpegSubprocessEngine(device=device, width=width, height=height, fps=fps,
                                         pixel_format=ffmpeg_input_format(pixel_format))
        elif eng == "gstreamer":
            device = f"/dev/video{src_str}" if src_str.isdigit() else src_str
            cap = GStreamerEngine(device=device, width=width, height=height, fps=fps,
                                  pixel_format=_canonical_pixel_format(pixel_format))
        else:
            raise ValueError(f"Невідомий capture-engine '{engine}'. Дозволено: v4l2, ffmpeg, gstreamer")
    else:
        p = Path(src_str)
        if not p.exists():
            raise FileNotFoundError(f"Джерело не знайдено: {src_str}")
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            return ImageSourceEngine(p)
        cap = FFmpegStreamOrFileEngine(str(p))

    if threaded and cap.is_live:
        return ThreadedCapture(cap)
    return cap
