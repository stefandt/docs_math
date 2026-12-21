"""Рушії інференсу: cv2.dnn та onnxruntime. Нічого не знають про сімейство моделі (YOLO чи DETR).

Обидва мають однаковий інтерфейс: forward(blob) -> усі виходи моделі, name, desc, input_hw, output_names.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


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


class OpenCVRuntime:
    """cv2.dnn (ENGINE_OPENCV за замовчуванням; ENGINE_ORT — за вибором)."""

    name = "opencv"
    input_hw: Optional[Tuple[int, int]] = None  # cv2.dnn не повідомляє форму входу

    def __init__(self, model_path: str | Path, dnn_engine: str = "auto", threads: int = 0) -> None:
        if threads > 0:
            cv2.setNumThreads(int(threads))
        self.net, self.desc = load_opencv_onnx_net(model_path, engine=dnn_engine)
        self.output_names = list(self.net.getUnconnectedOutLayersNames())

    def forward(self, blob: np.ndarray) -> List[np.ndarray]:
        self.net.setInput(blob)
        return [np.asarray(o, dtype=np.float32) for o in self.net.forward(self.output_names)]


class OrtRuntime:
    """Пакет onnxruntime напряму (cpu або cuda)."""

    name = "onnxruntime"

    def __init__(self, model_path: str | Path, threads: int = 0, device: str = "cpu") -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Пакет onnxruntime не встановлено у цьому середовищі. "
                "Використайте --runtime opencv або `pip install onnxruntime`."
            ) from exc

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
        static = len(dims) == 4 and all(isinstance(d, int) for d in dims[2:])
        self.input_hw: Optional[Tuple[int, int]] = (int(dims[2]), int(dims[3])) if static else None
        self.input_name = inp.name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.desc = f"onnxruntime {ort.__version__} ({', '.join(self.session.get_providers())})"

    def forward(self, blob: np.ndarray) -> List[np.ndarray]:
        return [np.asarray(o, dtype=np.float32) for o in self.session.run(self.output_names, {self.input_name: blob})]
