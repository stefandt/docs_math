"""Спільне для всіх детекторів: Detection, назви класів, .meta.json і BaseDetector."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..preprocess import LetterboxInfo, normalize_imgsz
from .runtime import OpenCVRuntime, OrtRuntime


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str


def load_class_names(path: str | Path | None) -> List[str]:
    if path is None:
        return []
    p = Path(path)
    if not p.exists():
        return []
    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def read_model_meta(model_path: str | Path) -> dict:
    meta_path = Path(model_path).with_suffix(".meta.json")
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def resolve_imgsz(
    imgsz: Optional[int | Tuple[int, int]],
    meta: dict,
    model_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int]:
    """Визначає (H, W) входу. Пріоритет: реальна форма моделі > meta.json > 640.

    Якщо користувач явно задав imgsz, що суперечить статичній формі моделі, це помилка:
    інакше OpenCV/ORT впадуть незрозумілою помилкою про розмір тензора.
    """
    if model_hw is None:
        shape = meta.get("input_shape")
        if isinstance(shape, list) and len(shape) == 4 and all(isinstance(v, int) and v > 0 for v in shape[2:]):
            model_hw = (int(shape[2]), int(shape[3]))
    if imgsz is not None:
        wanted = normalize_imgsz(imgsz)
        if model_hw is not None and wanted != model_hw:
            raise ValueError(
                f"--imgsz {wanted} не збігається зі статичним входом моделі {model_hw}. "
                "Приберіть --imgsz або експортуйте модель з потрібним розміром."
            )
        return wanted
    if model_hw is not None:
        return model_hw
    meta_imgsz = meta.get("imgsz", 640)
    return normalize_imgsz(tuple(meta_imgsz) if isinstance(meta_imgsz, list) else int(meta_imgsz))


class BaseDetector:
    """Спільний цикл: preprocess -> runtime.forward -> decode. Сімейство моделі задає три методи нижче."""

    def __init__(
        self,
        runtime: OpenCVRuntime | OrtRuntime,
        model_path: str | Path,
        meta: dict,
        imgsz: Tuple[int, int],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.runtime = runtime
        self.model_path = Path(model_path)
        self.meta = meta
        self.imgsz = imgsz
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.class_names = list(class_names) if class_names else []
        self._warned_classes = False

    @property
    def runtime_name(self) -> str:
        return self.runtime.name

    @property
    def backend_desc(self) -> str:
        return self.runtime.desc

    def preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, LetterboxInfo]:
        raise NotImplementedError

    def decode(self, outputs: Sequence[np.ndarray], info: LetterboxInfo) -> List[Detection]:
        raise NotImplementedError

    def num_classes(self, outputs: Sequence[np.ndarray]) -> int:
        raise NotImplementedError

    def infer(self, image_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        """Детекції та час самого forward у мс."""
        blob, info = self.preprocess(image_bgr)
        t0 = time.perf_counter()
        outputs = self.runtime.forward(blob)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        if not self._warned_classes and self.class_names:
            self._warned_classes = True
            n_cls = self.num_classes(outputs)
            if n_cls != len(self.class_names):
                print(
                    f"[WARN] Модель має {n_cls} класів, а у файлі назв {len(self.class_names)}: "
                    "підписи класів можуть бути хибними."
                )
        return self.decode(outputs, info), infer_ms
