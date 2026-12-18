from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .preprocess import LetterboxInfo, normalize_imgsz, preprocess_image, scale_boxes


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


def _resolve_engine_constant(engine: str) -> Tuple[Optional[int], str]:
    engine_norm = engine.lower()
    mapping = {
        "ort": "ENGINE_ORT",
        "opencv": "ENGINE_OPENCV",
        "auto": "ENGINE_AUTO",
    }
    if engine_norm not in mapping:
        raise ValueError(f"Невідомий dnn-engine '{engine}'. Дозволено: auto, ort, opencv")

    if engine_norm == "auto":
        if hasattr(cv2.dnn, "ENGINE_ORT"):
            return int(getattr(cv2.dnn, "ENGINE_ORT")), "ENGINE_ORT (auto)"
        if hasattr(cv2.dnn, "ENGINE_AUTO"):
            return int(getattr(cv2.dnn, "ENGINE_AUTO")), "ENGINE_AUTO"
        return None, "legacy (default)"

    attr = mapping[engine_norm]
    if hasattr(cv2.dnn, attr):
        return int(getattr(cv2.dnn, attr)), attr
    return None, f"{attr} відсутня -> legacy fallback"


def load_opencv_onnx_net(model_path: str | Path, engine: str = "auto") -> Tuple[cv2.dnn.Net, str]:
    """Завантажує ONNX-модель у cv2.dnn з підтримкою нового API OpenCV 5.1 (ENGINE_ORT).

    Оскільки сигнатура передавання EngineType у Python-біндінгах OpenCV 5.x може
    відрізнятися між мінорними релізами, функція пробує сумісні варіанти виклику
    й виводить точний спосіб, який спрацював.
    """
    model_str = str(model_path)
    engine_id, engine_label = _resolve_engine_constant(engine)

    if engine_id is not None:
        attempts = [
            (
                f"readNetFromONNX(path, {engine_label})",
                lambda: cv2.dnn.readNetFromONNX(model_str, engine_id),
            ),
            (
                f"readNetFromONNX(path, engine={engine_label})",
                lambda: cv2.dnn.readNetFromONNX(model_str, engine=engine_id),
            ),
            (
                f"readNet(path, '', '', {engine_label})",
                lambda: cv2.dnn.readNet(model_str, "", "", engine_id),
            ),
            (
                f"readNet(path, '', '', engine={engine_label})",
                lambda: cv2.dnn.readNet(model_str, "", "", engine=engine_id),
            ),
        ]
        last_type_err: Optional[TypeError] = None
        for desc, loader in attempts:
            try:
                net = loader()
                return net, desc
            except TypeError as exc:
                last_type_err = exc
                continue
            except cv2.error as exc:
                raise RuntimeError(
                    f"Помилка OpenCV під час завантаження '{model_str}' через {desc}: {exc}\n"
                    "Підказка: для квантизованих INT8 ONNX-моделей використовуйте --dnn-engine ort "
                    "або --runtime onnxruntime. Запустіть scripts/inspect_opencv_dnn.py для перевірки API."
                ) from exc

        print(
            f"[WARN] Жодна сигнатура з {engine_label} не підійшла ({last_type_err}). "
            "Використовую стандартний readNetFromONNX(path)."
        )

    net = cv2.dnn.readNetFromONNX(model_str)
    # Якщо legacy backend/target доступні — встановлюємо CPU для стабільності
    if hasattr(cv2.dnn, "DNN_BACKEND_OPENCV") and hasattr(cv2.dnn, "getAvailableTargets"):
        try:
            targets = cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_OPENCV)
            if targets and hasattr(cv2.dnn, "DNN_TARGET_CPU") and cv2.dnn.DNN_TARGET_CPU in targets:
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except cv2.error:
            pass
    return net, "readNetFromONNX(path)"


def _to_predictions_2d(raw_output: np.ndarray) -> np.ndarray:
    """Приводить вихід YOLOv8/YOLO11 до форми (num_candidates, 4 + num_classes)."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Очікується batch=1, отримано форму {arr.shape}")
        arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError(f"Несподівана розмірність виходу YOLO: {arr.shape}")

    # Стандартний вихід YOLOv8/YOLO11: (4 + C, N), напр. (84, 8400), де (4 + C) < N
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
    """Декодує вихідний тензор YOLOv8/YOLO11 (1, 4+C, N) або (1, N, 4+C) + class-aware NMS."""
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

    # Class-aware NMS через зсув координат за class_id
    max_wh = 4096.0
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


class BaseYoloDetector:
    runtime_name: str
    backend_desc: str

    def __init__(
        self,
        model_path: str | Path,
        imgsz: Optional[int | Tuple[int, int]] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Файл моделі не знайдено: {self.model_path}\n"
                "Спочатку експортуйте модель: python scripts/export_yolo.py"
            )
        meta = read_model_meta(self.model_path)
        if imgsz is None:
            meta_imgsz = meta.get("imgsz", 640)
            self.imgsz = normalize_imgsz(
                tuple(meta_imgsz) if isinstance(meta_imgsz, list) else int(meta_imgsz)
            )
        else:
            self.imgsz = normalize_imgsz(imgsz)

        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.class_names = list(class_names) if class_names else []

    def forward_raw(self, blob: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def infer(self, image_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        blob, info = preprocess_image(image_bgr, imgsz=self.imgsz)
        t0 = time.perf_counter()
        raw_out = self.forward_raw(blob)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        detections = decode_yolov8_output(
            raw_out,
            info=info,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            class_names=self.class_names,
        )
        return detections, infer_ms


class YoloOpenCVDetector(BaseYoloDetector):
    """Інференс YOLO ONNX через OpenCV cv2.dnn (із підтримкою ENGINE_ORT у OpenCV 5.1)."""

    runtime_name = "opencv"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: Optional[int | Tuple[int, int]] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
        dnn_engine: str = "auto",
    ) -> None:
        super().__init__(model_path, imgsz, conf_thres, iou_thres, class_names)
        self.net, self.backend_desc = load_opencv_onnx_net(self.model_path, engine=dnn_engine)

    def forward_raw(self, blob: np.ndarray) -> np.ndarray:
        self.net.setInput(blob)
        out = self.net.forward()
        if isinstance(out, (tuple, list)):
            out = out[0]
        return np.asarray(out, dtype=np.float32)


class YoloOrtDirectDetector(BaseYoloDetector):
    """Прямий інференс через пакет onnxruntime (для порівняння й бенчмарку з OpenCV ENGINE_ORT)."""

    runtime_name = "onnxruntime"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: Optional[int | Tuple[int, int]] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(model_path, imgsz, conf_thres, iou_thres, class_names)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Пакет onnxruntime не встановлено у цьому середовищі. "
                "Використовуйте --runtime opencv (через вбудований ENGINE_ORT) "
                "або встановіть onnxruntime."
            ) from exc

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [self.session.get_outputs()[0].name]
        self.backend_desc = f"onnxruntime {ort.__version__} ({', '.join(self.session.get_providers())})"

    def forward_raw(self, blob: np.ndarray) -> np.ndarray:
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        return np.asarray(outputs[0], dtype=np.float32)


def create_detector(
    model_path: str | Path,
    runtime: str = "opencv",
    dnn_engine: str = "auto",
    imgsz: Optional[int | Tuple[int, int]] = None,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    class_names: Optional[Sequence[str]] = None,
) -> BaseYoloDetector:
    if runtime == "opencv":
        return YoloOpenCVDetector(
            model_path=model_path,
            imgsz=imgsz,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            class_names=class_names,
            dnn_engine=dnn_engine,
        )
    if runtime == "onnxruntime":
        return YoloOrtDirectDetector(
            model_path=model_path,
            imgsz=imgsz,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            class_names=class_names,
        )
    raise ValueError(f"Невідомий runtime '{runtime}'. Дозволено: opencv, onnxruntime")
