"""Родина DETR (RF-DETR, D-FINE; Apache-2.0): препроцесинг, декодер і детектори для cv2.dnn та onnxruntime.

Відмінності від YOLO: кадр розтягується до квадрата без полів, модель має два виходи (бокси й
логіти класів), NMS не потрібен. RF-DETR додатково нормалізує вхід за ImageNet, D-FINE — ні.
Модель розпізнається за полем "arch" у .meta.json (його пише scripts/fetch_detr.py).
"""
from __future__ import annotations

import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detector import Detection, YoloOpenCVDetector, YoloOrtDirectDetector
from .preprocess import LetterboxInfo, normalize_imgsz, scale_boxes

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


class _DetrMixin:
    """Спільний infer(); --iou тут не діє, бо NMS немає."""

    def forward_outputs(self, blob: np.ndarray) -> Sequence[np.ndarray]:
        raise NotImplementedError

    def infer(self, image_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        blob, info = preprocess_detr(image_bgr, self.imgsz, IMAGENET_NORM[self.meta["arch"]])
        t0 = time.perf_counter()
        outputs = self.forward_outputs(blob)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        boxes, logits = split_outputs(outputs)
        if not self._warned_classes and self.class_names:
            self._warned_classes = True
            n_cls = len(CLASS_COLUMNS.get(logits.shape[1], range(logits.shape[1])))
            if n_cls != len(self.class_names):
                print(
                    f"[WARN] Модель має {n_cls} класів, а у файлі назв {len(self.class_names)}: "
                    "підписи класів можуть бути хибними."
                )
        return decode_detr_output(boxes, logits, info, self.conf_thres, self.class_names), infer_ms


class DetrOpenCVDetector(_DetrMixin, YoloOpenCVDetector):
    """DETR через cv2.dnn."""

    def forward_outputs(self, blob: np.ndarray) -> Sequence[np.ndarray]:
        self.net.setInput(blob)
        return self.net.forward(self.net.getUnconnectedOutLayersNames())


class DetrOrtDetector(_DetrMixin, YoloOrtDirectDetector):
    """DETR через пакет onnxruntime (cpu або cuda)."""

    def forward_outputs(self, blob: np.ndarray) -> Sequence[np.ndarray]:
        return self.session.run(None, {self.input_name: blob})
