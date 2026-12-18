from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class LetterboxInfo:
    """Метадані перетворення letterbox для точного зворотного мапування координат."""

    ratio_x: float
    ratio_y: float
    pad_left: int
    pad_top: int
    orig_shape: Tuple[int, int]   # (height, width)
    input_shape: Tuple[int, int]  # (height, width)


def normalize_imgsz(imgsz: int | Tuple[int, int]) -> Tuple[int, int]:
    """Перетворює int або (h, w) у пару (height, width)."""
    if isinstance(imgsz, int):
        if imgsz <= 0:
            raise ValueError(f"imgsz має бути додатним числом, отримано: {imgsz}")
        return (imgsz, imgsz)
    h, w = imgsz
    if h <= 0 or w <= 0:
        raise ValueError(f"imgsz має бути додатним, отримано: {imgsz}")
    return (int(h), int(w))


def letterbox(
    image_bgr: np.ndarray,
    new_shape: int | Tuple[int, int] = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
    scale_up: bool = True,
) -> Tuple[np.ndarray, LetterboxInfo]:
    """Масштабує кадр із збереженням пропорцій та додає сірі поля (padding).

    Для камери 640x480 та входу 640x640 додає точно по 80 px зверху й знизу
    без інтерполяції та втрати чіткості.
    """
    orig_h, orig_w = image_bgr.shape[:2]
    new_h, new_w = normalize_imgsz(new_shape)

    ratio = min(new_h / orig_h, new_w / orig_w)
    if not scale_up:
        ratio = min(ratio, 1.0)

    unpad_w = max(1, int(round(orig_w * ratio)))
    unpad_h = max(1, int(round(orig_h * ratio)))

    dw = (new_w - unpad_w) / 2.0
    dh = (new_h - unpad_h) / 2.0

    if (orig_w, orig_h) != (unpad_w, unpad_h):
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(image_bgr, (unpad_w, unpad_h), interpolation=interp)
    else:
        resized = image_bgr

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    # Захист від похибки округлення в 1 піксель для непарних розмірів
    if unpad_h + top + bottom != new_h:
        bottom += new_h - (unpad_h + top + bottom)
    if unpad_w + left + right != new_w:
        right += new_w - (unpad_w + left + right)

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )

    info = LetterboxInfo(
        ratio_x=unpad_w / float(orig_w),
        ratio_y=unpad_h / float(orig_h),
        pad_left=left,
        pad_top=top,
        orig_shape=(orig_h, orig_w),
        input_shape=(new_h, new_w),
    )
    return padded, info


def preprocess_image(
    image_bgr: np.ndarray,
    imgsz: int | Tuple[int, int] = 640,
) -> Tuple[np.ndarray, LetterboxInfo]:
    """Готує BGR-кадр у NCHW float32 [0, 1] RGB-тензор для YOLO ONNX.

    Однакова функція використовується і під час калібрування INT8, і під час
    робочого інференсу, щоб уникнути розбіжності препроцесингу.
    """
    padded_bgr, info = letterbox(image_bgr, new_shape=imgsz)
    rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    blob = rgb.astype(np.float32) * (1.0 / 255.0)
    blob = np.transpose(blob, (2, 0, 1))  # HWC -> CHW
    blob = np.expand_dims(blob, axis=0)   # CHW -> NCHW
    return np.ascontiguousarray(blob), info


def scale_boxes(boxes_xyxy: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Переводить координати [x1, y1, x2, y2] з простору letterbox у вихідний кадр."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy.reshape((-1, 4)).astype(np.float32)

    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] -= float(info.pad_left)
    out[:, [1, 3]] -= float(info.pad_top)
    out[:, [0, 2]] /= info.ratio_x
    out[:, [1, 3]] /= info.ratio_y

    orig_h, orig_w = info.orig_shape
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(orig_h))
    return out
