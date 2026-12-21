"""Детектори. create_detector() поєднує сімейство моделі (YOLO або DETR) з рушієм (cv2.dnn або onnxruntime)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

from .base import BaseDetector, Detection, load_class_names, read_model_meta, resolve_imgsz
from .detr import IMAGENET_NORM, DetrDetector
from .yolo import YoloDetector
from .runtime import OpenCVRuntime, OrtRuntime, read_onnx_input_hw

__all__ = ["BaseDetector", "Detection", "create_detector", "load_class_names", "read_model_meta", "resolve_imgsz"]


def create_detector(
    model_path: str | Path,
    runtime: str = "opencv",
    dnn_engine: str = "auto",
    imgsz: Optional[int | Tuple[int, int]] = None,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    class_names: Optional[Sequence[str]] = None,
    threads: int = 0,
    device: str = "cpu",
) -> BaseDetector:
    """Детектор за runtime і архітектурою: "arch" у .meta.json ("rfdetr", "dfine") -> DETR, інакше YOLO."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Файл моделі не знайдено: {model_path}\n"
            "Спочатку отримайте модель: scripts/export_yolo.py (YOLO) або scripts/fetch_detr.py (DETR)"
        )
    if runtime == "opencv":
        if device != "cpu":
            raise ValueError("--device cuda підтримується лише з --runtime onnxruntime (OpenCV зібрано без CUDA)")
        engine = OpenCVRuntime(model_path, dnn_engine, threads)
    elif runtime == "onnxruntime":
        engine = OrtRuntime(model_path, threads, device)
    else:
        raise ValueError(f"Невідомий runtime '{runtime}'. Дозволено: opencv, onnxruntime")

    meta = read_model_meta(model_path)
    is_detr = meta.get("arch") in IMAGENET_NORM
    if not is_detr and "pred_boxes" in engine.output_names:  # декодер YOLO прочитав би логіти DETR як бокси
        raise ValueError(
            f"{model_path} — модель DETR, але поруч немає .meta.json з полем \"arch\". "
            "Завантажте її через scripts/fetch_detr.py."
        )
    model_hw = engine.input_hw
    if model_hw is None and not meta.get("input_shape"):
        model_hw = read_onnx_input_hw(model_path)

    detector_cls = DetrDetector if is_detr else YoloDetector
    return detector_cls(engine, model_path, meta, resolve_imgsz(imgsz, meta, model_hw), conf_thres, iou_thres, class_names)
