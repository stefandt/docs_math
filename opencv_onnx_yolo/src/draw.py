from __future__ import annotations

import re
from typing import Sequence, Tuple

import cv2
import numpy as np

from .detectors import Detection


def color_for_class(class_id: int) -> Tuple[int, int, int]:
    """Повертає контрастний BGR-колір для заданого class_id."""
    hue = int((class_id * 37) % 180)
    hsv = np.uint8([[[hue, 210, 235]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_detections(
    frame_bgr: np.ndarray,
    detections: Sequence[Detection],
    line_thickness: int = 1,
) -> np.ndarray:
    """Малює bounding box-и, назви класів та confidence на кадрі."""
    canvas = frame_bgr
    h, w = canvas.shape[:2]

    for det in detections:
        x1 = int(np.clip(round(det.x1), 0, w - 1))
        y1 = int(np.clip(round(det.y1), 0, h - 1))
        x2 = int(np.clip(round(det.x2), 0, w - 1))
        y2 = int(np.clip(round(det.y2), 0, h - 1))

        color = color_for_class(det.class_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line_thickness)

        label = f"{det.class_name} {det.score:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.4
        font_thick = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thick)

        y_text_top = y1 - th - baseline - 2
        if y_text_top < 0:
            y_text_top = y1
            y_text_bot = min(h - 1, y1 + th + baseline + 2)
        else:
            y_text_bot = y1

        x_text_right = min(w - 1, x1 + tw + 4)
        cv2.rectangle(canvas, (x1, y_text_top), (x_text_right, y_text_bot), color, -1)

        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        text_color = (0, 0, 0) if luminance > 140 else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (x1 + 2, y_text_bot - baseline - 1),
            font,
            font_scale,
            text_color,
            font_thick,
            cv2.LINE_AA,
        )
    return canvas


def draw_hud(
    frame_bgr: np.ndarray,
    capture_name: str,
    detector_label: str,
    infer_ms: float,
    fps: float,
    num_det: int,
) -> np.ndarray:
    """Додає компактну напівпрозору панель телеметрії у верхньому лівому куті."""
    h, w = frame_bgr.shape[:2]
    # "(CUDAExecutionProvider, CPUExecutionProvider)" -> "(CUDA)": лишаємо основний провайдер ORT
    short_label = re.sub(r"\((\w+?)ExecutionProvider[^)]*\)", r"(\1)", detector_label)
    lines = [
        f"FPS: {fps:.1f} | {infer_ms:.1f} ms | Det: {num_det}",
        f"{capture_name} {w}x{h} | {short_label}",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.38
    thick = 1
    pad = 5
    line_h = 14

    max_w = max(cv2.getTextSize(line, font, font_scale, thick)[0][0] for line in lines)
    box_w = min(w - 10, max_w + pad * 2)
    box_h = line_h * len(lines) + pad

    x0, y0 = 4, 4
    x1, y1 = min(w, x0 + box_w), min(h, y0 + box_h)
    roi = frame_bgr[y0:y1, x0:x1]  # view: змінюємо лише маленьку ділянку, а не весь кадр
    dark = np.full_like(roi, (20, 20, 20))
    cv2.addWeighted(dark, 0.65, roi, 0.35, 0, dst=roi)

    for i, line in enumerate(lines):
        y = y0 + pad // 2 + (i + 1) * line_h - 3
        cv2.putText(frame_bgr, line, (x0 + pad, y), font, font_scale, (0, 255, 130), thick, cv2.LINE_AA)
    return frame_bgr
