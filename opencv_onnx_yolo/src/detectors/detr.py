"""Сімейство DETR (RF-DETR, D-FINE): розтягування до квадрата, два виходи (бокси й логіти класів), без NMS.

RF-DETR додатково нормалізує вхід за ImageNet, D-FINE — ні.
Модель розпізнається за полем "arch" у .meta.json (його пише scripts/fetch_detr.py).
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .base import BaseDetector, Detection
from ..preprocess import LetterboxInfo, normalize_imgsz, scale_boxes

# arch -> чи нормалізувати вхід за ImageNet
IMAGENET_NORM = {"rfdetr": True, "dfine": False}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# Моделі COCO мають 91 стовпець класів (номери категорій COCO з пропусками). Ці номери пропущені;
# решта 80 за порядком збігається з config/coco80.names.
_COCO91_UNUSED = {0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
COCO91_IDS = np.array([i for i in range(91) if i not in _COCO91_UNUSED], dtype=np.int64)

# Кількість стовпців логітів -> які з них є класами. 366: Objects365, де стовпець 0 службовий ("None").
CLASS_COLUMNS = {91: COCO91_IDS, 366: np.arange(1, 366, dtype=np.int64)}


def preprocess_detr(
    image_bgr: np.ndarray, imgsz: int | Tuple[int, int], imagenet_norm: bool
) -> Tuple[np.ndarray, LetterboxInfo]:
    """BGR-кадр -> NCHW float32 RGB [0, 1], розтягнутий до imgsz; за потреби нормалізований за ImageNet."""
    in_h, in_w = normalize_imgsz(imgsz)
    orig_h, orig_w = image_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(image_bgr, scalefactor=1.0 / 255.0, size=(in_w, in_h), swapRB=True, crop=False)
    if imagenet_norm:
        blob = (blob - IMAGENET_MEAN) / IMAGENET_STD
    blob = np.ascontiguousarray(blob, dtype=np.float32)
    info = LetterboxInfo(
        ratio_x=in_w / float(orig_w),
        ratio_y=in_h / float(orig_h),
        pad_left=0,
        pad_top=0,
        orig_shape=(orig_h, orig_w),
        input_shape=(in_h, in_w),
    )
    return blob, info


def split_outputs(outputs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Знаходить серед виходів бокси (1, Q, 4) і логіти (1, Q, C) незалежно від їхнього порядку."""
    arrs = [np.asarray(o, dtype=np.float32) for o in outputs]
    boxes = [a for a in arrs if a.ndim == 3 and a.shape[0] == 1 and a.shape[2] == 4]
    logits = [a for a in arrs if a.ndim == 3 and a.shape[0] == 1 and a.shape[2] != 4]
    if len(boxes) != 1 or len(logits) != 1 or boxes[0].shape[1] != logits[0].shape[1]:
        raise ValueError(f"Очікувались виходи DETR (1, Q, 4) і (1, Q, C), отримано {[a.shape for a in arrs]}")
    return boxes[0][0], logits[0][0]


def decode_detr_output(
    boxes: np.ndarray,
    logits: np.ndarray,
    info: LetterboxInfo,
    conf_thres: float = 0.25,
    class_names: Optional[Sequence[str]] = None,
) -> List[Detection]:
    """Декодує бокси (Q, 4) cxcywh у частках [0, 1] і логіти (Q, C). Найкращий клас на запит, без NMS."""
    if logits.shape[1] in CLASS_COLUMNS:
        logits = logits[:, CLASS_COLUMNS[logits.shape[1]]]  # без службових і пропущених стовпців
    class_ids = np.argmax(logits, axis=1)
    best = logits[np.arange(logits.shape[0]), class_ids]
    scores = 1.0 / (1.0 + np.exp(-np.clip(best, -50.0, 50.0)))

    order = np.argsort(-scores, kind="stable")
    order = order[scores[order] >= conf_thres]
    if order.size == 0:
        return []

    in_h, in_w = info.input_shape
    cx, cy, bw, bh = boxes[order].T
    xyxy = np.stack([(cx - bw / 2) * in_w, (cy - bh / 2) * in_h, (cx + bw / 2) * in_w, (cy + bh / 2) * in_h], axis=1)
    xyxy = scale_boxes(xyxy, info)

    detections: List[Detection] = []
    for idx, (x1, y1, x2, y2) in zip(order, xyxy):
        cid = int(class_ids[idx])
        name = class_names[cid] if class_names and cid < len(class_names) else f"class_{cid}"
        detections.append(Detection(float(x1), float(y1), float(x2), float(y2), float(scores[idx]), cid, name))
    return detections


class DetrDetector(BaseDetector):
    """--iou тут не діє, бо NMS немає."""

    def preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, LetterboxInfo]:
        return preprocess_detr(image_bgr, self.imgsz, IMAGENET_NORM[self.meta["arch"]])

    def num_classes(self, outputs: Sequence[np.ndarray]) -> int:
        columns = split_outputs(outputs)[1].shape[1]
        return len(CLASS_COLUMNS.get(columns, range(columns)))

    def decode(self, outputs: Sequence[np.ndarray], info: LetterboxInfo) -> List[Detection]:
        boxes, logits = split_outputs(outputs)
        return decode_detr_output(boxes, logits, info, self.conf_thres, self.class_names)
