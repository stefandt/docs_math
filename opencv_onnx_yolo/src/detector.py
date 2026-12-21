from __future__ import annotations

import json
import re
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


def read_onnx_input_hw(model_path: str | Path) -> Optional[Tuple[int, int]]:
    """Статичні (H, W) першого входу ONNX через пакет onnx; None, якщо onnx немає або вхід динамічний.

    Потрібно для cv2.dnn без .meta.json: інакше розмір входу вгадується (640) і невідповідність
    --imgsz видно лише як незрозумілу помилку OpenCV про форму тензора.
    """
    try:
        import onnx
    except ImportError:
        return None
    try:
        model = onnx.load(str(model_path), load_external_data=False)
    except Exception:  # пошкоджений файл: хай про це скаже сам OpenCV при читанні мережі
        return None
    init_names = {init.name for init in model.graph.initializer}
    for inp in model.graph.input:
        if inp.name in init_names:
            continue
        dims = inp.type.tensor_type.shape.dim
        if len(dims) == 4 and all(d.HasField("dim_value") and d.dim_value > 0 for d in dims[2:]):
            return int(dims[2].dim_value), int(dims[3].dim_value)
        return None
    return None


def opencv_has_onnxruntime() -> bool:
    """True, якщо ЦЕЙ OpenCV зібрано з -DWITH_ONNXRUNTIME=ON.

    Наявність константи cv2.dnn.ENGINE_ORT нічого не доводить: вона є навіть у pip-колесах,
    де у getBuildInformation() написано "ONNX Runtime: NO". Тому дивимось на build info.
    """
    match = re.search(r"ONNX Runtime:\s*(\S+)", cv2.getBuildInformation())
    return bool(match) and match.group(1).upper().startswith("YES")


def _first_attr(*names: str) -> Tuple[Optional[int], Optional[str]]:
    for name in names:
        if hasattr(cv2.dnn, name):
            return int(getattr(cv2.dnn, name)), name
    return None, None


def resolve_engine(engine: str) -> Tuple[Optional[int], str]:
    """Перетворює --dnn-engine у числову константу EngineType та підпис.

    auto   -> ENGINE_AUTO (у OpenCV 5.1 це ENGINE_OPENCV); безпечний вибір за замовчуванням.
    opencv -> ENGINE_OPENCV (5.1) або ENGINE_NEW (5.0).
    ort    -> ENGINE_ORT; ПОМИЛКА, якщо OpenCV зібрано без ONNX Runtime
              (інакше OpenCV мовчки перейшов би на ENGINE_OPENCV лише з WARN у stderr).
    Повертає (None, ...) для OpenCV 4.x, де параметра engine немає.
    """
    key = engine.lower()
    if key not in ("auto", "opencv", "ort"):
        raise ValueError(f"Невідомий dnn-engine '{engine}'. Дозволено: auto, opencv, ort")

    if key == "ort":
        const, name = _first_attr("ENGINE_ORT")
        if const is None:
            raise RuntimeError("У цьому OpenCV немає cv2.dnn.ENGINE_ORT (потрібен OpenCV >= 5.0).")
        if not opencv_has_onnxruntime():
            raise RuntimeError(
                "ENGINE_ORT запитано, але цей OpenCV зібрано без ONNX Runtime "
                "('ONNX Runtime: NO' у cv2.getBuildInformation()).\n"
                "Зберіть OpenCV з -DWITH_ONNXRUNTIME=ON або використайте --dnn-engine opencv / --runtime onnxruntime."
            )
        return const, name

    if key == "opencv":
        const, name = _first_attr("ENGINE_OPENCV", "ENGINE_NEW")
    else:
        const, name = _first_attr("ENGINE_AUTO")
    if const is None:
        return None, "OpenCV 4.x (без вибору engine)"
    return const, name


def load_opencv_onnx_net(model_path: str | Path, engine: str = "auto") -> Tuple[cv2.dnn.Net, str]:
    """Завантажує ONNX у cv2.dnn. Сигнатура OpenCV 5.x: readNetFromONNX(onnxFile[, engine])."""
    model_str = str(model_path)
    engine_id, label = resolve_engine(engine)
    try:
        if engine_id is None:
            net = cv2.dnn.readNetFromONNX(model_str)
            # Лише для OpenCV 4.x: новий engine в 5.x не підтримує backend/target
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        else:
            net = cv2.dnn.readNetFromONNX(model_str, engine_id)
    except cv2.error as exc:
        raise RuntimeError(
            f"OpenCV не зміг завантажити '{model_str}' (engine={label}): {exc}\n"
            "Спробуйте --dnn-engine opencv або --runtime onnxruntime; "
            "scripts/inspect_opencv_dnn.py покаже, що вміє ваша збірка."
        ) from exc
    note = " (=ENGINE_OPENCV)" if label == "ENGINE_AUTO" and not opencv_has_onnxruntime() else ""
    return net, f"cv2.dnn {cv2.__version__} {label}{note}"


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
    runtime_name: str
    backend_desc: str

    def __init__(
        self,
        model_path: str | Path,
        imgsz: Optional[int | Tuple[int, int]] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
        model_hw: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Файл моделі не знайдено: {self.model_path}\n"
                "Спочатку експортуйте модель: python scripts/export_yolo.py"
            )
        self.meta = read_model_meta(self.model_path)
        self.imgsz = resolve_imgsz(imgsz, self.meta, model_hw)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.class_names = list(class_names) if class_names else []
        self._warned_classes = False

    def forward_raw(self, blob: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def infer(self, image_bgr: np.ndarray) -> Tuple[List[Detection], float]:
        blob, info = preprocess_image(image_bgr, imgsz=self.imgsz)
        t0 = time.perf_counter()
        raw_out = self.forward_raw(blob)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        if not self._warned_classes and self.class_names:
            self._warned_classes = True
            n_cls = _to_predictions_2d(raw_out).shape[1] - 4
            if n_cls != len(self.class_names):
                print(
                    f"[WARN] Модель має {n_cls} класів, а у файлі назв {len(self.class_names)}: "
                    "підписи класів можуть бути хибними."
                )
        detections = decode_yolov8_output(
            raw_out,
            info=info,
            conf_thres=self.conf_thres,
            iou_thres=self.iou_thres,
            class_names=self.class_names,
        )
        return detections, infer_ms


class YoloOpenCVDetector(BaseDetector):
    """Інференс YOLO ONNX через cv2.dnn (ENGINE_OPENCV за замовчуванням; ENGINE_ORT — за вибором)."""

    runtime_name = "opencv"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: Optional[int | Tuple[int, int]] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
        dnn_engine: str = "auto",
        threads: int = 0,
    ) -> None:
        model_hw = None
        if not read_model_meta(model_path).get("input_shape"):
            model_hw = read_onnx_input_hw(model_path)
        super().__init__(model_path, imgsz, conf_thres, iou_thres, class_names, model_hw=model_hw)
        if threads > 0:
            cv2.setNumThreads(int(threads))
        self.net, self.backend_desc = load_opencv_onnx_net(self.model_path, engine=dnn_engine)

    def forward_raw(self, blob: np.ndarray) -> np.ndarray:
        self.net.setInput(blob)
        out = self.net.forward()
        if isinstance(out, (tuple, list)):
            out = out[0]
        return np.asarray(out, dtype=np.float32)


class YoloOrtDirectDetector(BaseDetector):
    """Прямий інференс через пакет onnxruntime (еталон для порівняння з cv2.dnn)."""

    runtime_name = "onnxruntime"

    def __init__(
        self,
        model_path: str | Path,
        imgsz: Optional[int | Tuple[int, int]] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        class_names: Optional[Sequence[str]] = None,
        threads: int = 0,
        device: str = "cpu",
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Пакет onnxruntime не встановлено у цьому середовищі. "
                "Використайте --runtime opencv або `pip install onnxruntime`."
            ) from exc

        if not Path(model_path).exists():  # до створення сесії, щоб не показувати сиру помилку ORT
            raise FileNotFoundError(
                f"Файл моделі не знайдено: {model_path}\n"
                "Спочатку експортуйте модель: python scripts/export_yolo.py"
            )
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:
            sess_opts.intra_op_num_threads = int(threads)
        if device == "cuda":
            if hasattr(ort, "preload_dlls"):  # бібліотеки CUDA/cuDNN з pip-пакетів nvidia-*
                ort.preload_dlls()
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError(
                    f"CUDAExecutionProvider недоступний (є: {ort.get_available_providers()}). "
                    "Встановіть: pip uninstall -y onnxruntime && pip install 'onnxruntime-gpu[cuda,cudnn]'"
                )
            providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        elif device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError(f"Невідомий device '{device}'. Дозволено: cpu, cuda")
        self.session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
        if device == "cuda" and "CUDAExecutionProvider" not in self.session.get_providers():
            # ORT мовчки відкочується на CPU, якщо CUDA EP не ініціалізувався (немає libcudnn тощо)
            raise RuntimeError("Не вдалося ініціалізувати CUDAExecutionProvider; див. попередження ORT вище")
        inp = self.session.get_inputs()[0]
        dims = inp.shape
        model_hw = (int(dims[2]), int(dims[3])) if len(dims) == 4 and all(isinstance(d, int) for d in dims[2:]) else None
        super().__init__(model_path, imgsz, conf_thres, iou_thres, class_names, model_hw=model_hw)
        self.input_name = inp.name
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
    threads: int = 0,
    device: str = "cpu",
) -> BaseDetector:
    """Детектор за runtime і архітектурою: "arch" у .meta.json ("rfdetr", "dfine") -> DETR, інакше YOLO."""
    from .detr import IMAGENET_NORM, DetrOpenCVDetector, DetrOrtDetector  # тут, бо detr імпортує цей модуль

    is_detr = read_model_meta(model_path).get("arch") in IMAGENET_NORM
    if runtime == "opencv":
        if device != "cpu":
            raise ValueError("--device cuda підтримується лише з --runtime onnxruntime (OpenCV зібрано без CUDA)")
        cls = DetrOpenCVDetector if is_detr else YoloOpenCVDetector
        det = cls(model_path, imgsz, conf_thres, iou_thres, class_names, dnn_engine, threads)
        outputs = det.net.getUnconnectedOutLayersNames()
    elif runtime == "onnxruntime":
        cls = DetrOrtDetector if is_detr else YoloOrtDirectDetector
        det = cls(model_path, imgsz, conf_thres, iou_thres, class_names, threads, device)
        outputs = [o.name for o in det.session.get_outputs()]
    else:
        raise ValueError(f"Невідомий runtime '{runtime}'. Дозволено: opencv, onnxruntime")
    if not is_detr and "pred_boxes" in outputs:  # декодер YOLO прочитав би логіти DETR як бокси
        raise ValueError(
            f"{model_path} — модель DETR, але поруч немає .meta.json з полем \"arch\". "
            "Завантажте її через scripts/fetch_detr.py."
        )
    return det
