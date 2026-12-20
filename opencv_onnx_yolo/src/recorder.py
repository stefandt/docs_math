from __future__ import annotations

import time
from typing import Callable, List, Optional

import cv2
import numpy as np


class DeferredVideoWriter:
    """Запис відео, у якому FPS живого джерела вимірюється, а не вгадується.

    Для камери/RTSP перші кадри накопичуються, доки не набереться `calib_frames` кадрів
    або не мине `calib_seconds`; FPS = кадри / час між першим і останнім кадром
    (наскрізний цикл: захоплення + інференс + малювання + imshow). Лише тоді створюється
    VideoWriter і в нього скидається буфер. Для файлів FPS відомий одразу.
    """

    def __init__(
        self,
        path: str,
        fixed_fps: Optional[float] = None,
        calib_frames: int = 30,
        calib_seconds: float = 2.0,
        clock: Callable[[], float] = time.perf_counter,
        fourcc: str = "mp4v",
    ) -> None:
        self.path = path
        self.fixed_fps = fixed_fps if fixed_fps and fixed_fps > 0 else None
        self.calib_frames = max(2, int(calib_frames))
        self.calib_seconds = float(calib_seconds)
        self.clock = clock
        self.fourcc = fourcc
        self.fps: Optional[float] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._buffer: List[np.ndarray] = []
        self._t_first: Optional[float] = None
        self._t_last: Optional[float] = None

    def write(self, frame: np.ndarray) -> None:
        if self._writer is not None:
            self._writer.write(frame)
            return
        if self.fixed_fps is not None:
            self._open(self.fixed_fps, frame)
            self._writer.write(frame)
            return
        now = self.clock()
        if self._t_first is None:
            self._t_first = now
        self._t_last = now
        self._buffer.append(frame.copy())
        if len(self._buffer) >= self.calib_frames or (now - self._t_first) >= self.calib_seconds:
            self._flush()

    def _measured_fps(self) -> float:
        n = len(self._buffer)
        span = (self._t_last or 0.0) - (self._t_first or 0.0)
        if n < 2 or span <= 0:
            return 1.0
        return (n - 1) / span

    def _open(self, fps: float, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        self.fps = max(1.0, float(fps))
        self._writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*self.fourcc), self.fps, (w, h))

    def _flush(self) -> None:
        if not self._buffer:
            return
        self._open(self._measured_fps(), self._buffer[0])
        for f in self._buffer:
            self._writer.write(f)
        self._buffer.clear()

    @property
    def started(self) -> bool:
        return self._writer is not None or bool(self._buffer)

    def release(self) -> None:
        if self._writer is None:
            self._flush()
        if self._writer is not None:
            self._writer.release()
            self._writer = None
