"""Сімейство YOLO (YOLOv8, YOLO11, YOLO26): letterbox, один вихід (1, 4+C, N), потрібен NMS."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .base import BaseDetector, Detection
from ..preprocess import LetterboxInfo, preprocess_image, scale_boxes


def _to_predictions_2d(raw_output: np.ndarray) -> np.ndarray:
    """Приводить вихід YOLOv8/YOLO11/YOLO26 до форми (num_candidates, 4 + num_classes)."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Очікується batch=1, отримано форму {arr.shape}")
        arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError(f"Несподівана розмірність виходу YOLO: {arr.shape}")

    # End-to-end вихід (N, 6): x1, y1, x2, y2, score, class_id. Без цієї перевірки class_id
    # читався б як оцінка класу і декодер мовчки видавав би хибні детекції.
    if arr.shape[1] == 6 and arr.shape[0] > 6:
        raise ValueError(
            f"Вихід {arr.shape} схожий на end-to-end модель без NMS (x1, y1, x2, y2, score, class_id), "
            "а декодер очікує (4+C, N). Переекспортуйте модель через scripts/export_yolo.py."
        )

    # Стандартний вихід YOLOv8/YOLO11/YOLO26: (4 + C, N), напр. (84, 8400), де (4 + C) < N
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    if arr.shape[1] < 5:
        raise ValueError(f"Недостатньо каналів у виході YOLO: {arr.shape}")
    return arr


def decode_yolov8_output(
    raw_output: np.ndarray,
    info: LetterboxInfo,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    class_names: Optional[Sequence[str]] = None,
    max_det: int = 300,
) -> List[Detection]:
    """Декодує вихідний тензор YOLOv8/YOLO11/YOLO26 (1, 4+C, N) або (1, N, 4+C) + class-aware NMS.

    Форма (1, N, 6) відхиляється: її не відрізнити від end-to-end виходу. Модель на 2 класи
    подавайте як (1, 6, N), саме так її експортує Ultralytics.
    """
    preds = _to_predictions_2d(raw_output)

    boxes_cxcywh = preds[:, :4]
    cls_scores = preds[:, 4:]

    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(preds.shape[0]), class_ids]

    keep = scores >= conf_thres
    if not np.any(keep):
        return []

    boxes_cxcywh = boxes_cxcywh[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    # Перетворення (cx, cy, w, h) -> (x1, y1, x2, y2)
    half_w = boxes_cxcywh[:, 2] * 0.5
    half_h = boxes_cxcywh[:, 3] * 0.5
    boxes_xyxy = np.stack(
        [
            boxes_cxcywh[:, 0] - half_w,
            boxes_cxcywh[:, 1] - half_h,
            boxes_cxcywh[:, 0] + half_w,
            boxes_cxcywh[:, 1] + half_h,
        ],
        axis=1,
    )
    boxes_xyxy = scale_boxes(boxes_xyxy, info)

    # Class-aware NMS через зсув координат за class_id. Бокси вже в координатах вихідного кадру,
    # тому зсув має перевищувати його розмір (стала 4096 зливала класи на великих фото).
    max_wh = float(max(info.orig_shape) + 1)
    offsets = (class_ids.astype(np.float32) * max_wh)[:, None]
    nms_xyxy = boxes_xyxy + offsets

    nms_boxes_xywh = [
        [float(b[0]), float(b[1]), float(max(0.0, b[2] - b[0])), float(max(0.0, b[3] - b[1]))]
        for b in nms_xyxy
    ]
    nms_scores = [float(s) for s in scores]

    raw_indices = cv2.dnn.NMSBoxes(nms_boxes_xywh, nms_scores, float(conf_thres), float(iou_thres))
    if raw_indices is None or len(raw_indices) == 0:
        return []

    indices = np.asarray(raw_indices).reshape(-1).tolist()
    # Сортування за спаданням впевненості та обмеження max_det
    indices.sort(key=lambda idx: float(scores[idx]), reverse=True)
    indices = indices[:max_det]

    detections: List[Detection] = []
    for idx in indices:
        cid = int(class_ids[idx])
        if class_names and 0 <= cid < len(class_names):
            cname = class_names[cid]
        else:
            cname = f"class_{cid}"
        x1, y1, x2, y2 = boxes_xyxy[idx]
        detections.append(
            Detection(
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                score=float(scores[idx]),
                class_id=cid,
                class_name=cname,
            )
        )
    return detections


class YoloDetector(BaseDetector):
    def preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, LetterboxInfo]:
        return preprocess_image(image_bgr, imgsz=self.imgsz)

    def forward_raw(self, blob: np.ndarray) -> np.ndarray:
        """Сирий вихід (1, 4+C, N); потрібен scripts/benchmark.py."""
        return self.runtime.forward(blob)[0]

    def num_classes(self, outputs: Sequence[np.ndarray]) -> int:
        return _to_predictions_2d(outputs[0]).shape[1] - 4

    def decode(self, outputs: Sequence[np.ndarray], info: LetterboxInfo) -> List[Detection]:
        return decode_yolov8_output(outputs[0], info, self.conf_thres, self.iou_thres, self.class_names)
