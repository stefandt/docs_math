from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detector import read_model_meta
from src.preprocess import preprocess_image  # noqa: E402

CALIB_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Оператори пост-обробки голови детекції YOLOv8/YOLO11 (DFL, bbox decode, cls sigmoid).
# Обхід назад зупиняється на першому ж Conv/MatMul, щоб гарантовано не виключати backbone/neck.
HEAD_PASS_THROUGH_OPS = {
    "Concat",
    "Split",
    "Slice",
    "Reshape",
    "Transpose",
    "Softmax",
    "Sigmoid",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Constant",
    "Cast",
    "Identity",
    "Unsqueeze",
    "Squeeze",
    "Flatten",
    "Pad",
    "Clip",
    "Shape",
    "Gather",
    "Expand",
    "Tile",
}


def find_head_nodes_to_exclude(onnx_model, exclude_final_convs: bool = False) -> List[str]:
    """Знаходить вузли голови детекції (після останніх Conv), щоб захистити точність INT8.

    Працює без жорстко зашитих імен вузлів: стартує від graph.output і рухається назад
    лише через HEAD_PASS_THROUGH_OPS, зупиняючись перед Conv/MatMul.
    """
    graph = onnx_model.graph
    producer_by_tensor: Dict[str, object] = {}
    for node in graph.node:
        for out_name in node.output:
            if out_name:
                producer_by_tensor[out_name] = node

    queue: List[object] = []
    for graph_out in graph.output:
        prod = producer_by_tensor.get(graph_out.name)
        if prod is not None:
            queue.append(prod)

    excluded: Set[str] = set()
    visited_ids: Set[int] = set()
    boundary_convs: List[object] = []

    while queue:
        node = queue.pop(0)
        nid = id(node)
        if nid in visited_ids:
            continue
        visited_ids.add(nid)

        if node.op_type in HEAD_PASS_THROUGH_OPS:
            if node.name:
                excluded.add(node.name)
            for inp_name in node.input:
                prod = producer_by_tensor.get(inp_name)
                if prod is not None and id(prod) not in visited_ids:
                    queue.append(prod)
        elif node.op_type in ("Conv", "MatMul", "Gemm"):
            boundary_convs.append(node)

    if exclude_final_convs:
        for conv in boundary_convs:
            if conv.name:
                excluded.add(conv.name)

    return sorted(excluded)


def list_calib_images(calib_dir: Path, max_calib: int) -> List[Path]:
    if not calib_dir.exists():
        return []
    files = sorted(p for p in calib_dir.rglob("*") if p.is_file() and p.suffix.lower() in CALIB_EXTS)
    if max_calib > 0 and len(files) > max_calib:
        # Рівномірна вибірка по всьому списку
        idxs = np.linspace(0, len(files) - 1, num=max_calib, dtype=int)
        files = [files[i] for i in idxs]
    return files


def build_calibration_reader(
    image_paths: Sequence[Path],
    input_name: str,
    imgsz: int,
    synthetic_count: int = 0,
):
    from onnxruntime.quantization import CalibrationDataReader

    class YoloCalibrationDataReader(CalibrationDataReader):
        """Лінивий читач кадрів калібрування (не тримає сотні float32-тензорів у RAM)."""

        def __init__(self) -> None:
            self._paths = list(image_paths)
            self._synthetic_count = synthetic_count
            if not self._paths and self._synthetic_count <= 0:
                raise RuntimeError("Немає жодного кадру для калібрування!")
            self._idx = 0
            self._rng = np.random.default_rng(42)

        def get_next(self) -> Optional[Dict[str, np.ndarray]]:
            if self._paths:
                while self._idx < len(self._paths):
                    path = self._paths[self._idx]
                    self._idx += 1
                    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if img is None:
                        print(f"[WARN] Пропущено пошкоджене зображення: {path}")
                        continue
                    blob, _ = preprocess_image(img, imgsz=imgsz)
                    return {input_name: blob}
                return None

            if self._idx < self._synthetic_count:
                self._idx += 1
                fake = self._rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
                blob, _ = preprocess_image(fake, imgsz=imgsz)
                return {input_name: blob}
            return None

        def rewind(self) -> None:
            self._idx = 0
            self._rng = np.random.default_rng(42)

    return YoloCalibrationDataReader()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Квантизація YOLO ONNX (Static INT8 PTQ / Dynamic INT8 / FP16) для OpenCV 5.1 ENGINE_ORT"
    )
    parser.add_argument("--input", required=True, help="Шлях до вихідної FP32 моделі (напр. models/yolov8n.onnx)")
    parser.add_argument("--output", default=None, help="Шлях до результату (автоматично, якщо не задано)")
    parser.add_argument(
        "--mode",
        choices=["static", "dynamic", "fp16"],
        default="static",
        help="static (рекомендовано для YOLO INT8 на ARM64 CPU), dynamic або fp16",
    )
    parser.add_argument("--calib-dir", default="data/calib", help="Папка з реальними кадрами для калібрування")
    parser.add_argument("--max-calib", type=int, default=100, help="Макс. кількість кадрів калібрування")
    parser.add_argument(
        "--allow-synthetic-calib",
        action="store_true",
        help="ТІЛЬКИ для smoke-тесту: згенерувати випадкові кадри, якщо data/calib порожня",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Розмір входу (береться з .meta.json або 640)")
    parser.add_argument(
        "--format",
        choices=["qdq", "qoperator"],
        default="qdq",
        help="Формат вузлів статичної квантизації (qdq рекомендовано для точності й ORT)",
    )
    parser.add_argument(
        "--weight-type",
        choices=["qint8", "quint8"],
        default="qint8",
        help="Тип ваг INT8 (qint8 — симетричні ваги, рекомендовано для ARM64 NEON)",
    )
    parser.add_argument(
        "--activation-type",
        choices=["quint8", "qint8"],
        default="quint8",
        help="Тип активацій для static PTQ (quint8 широко сумісний; qint8 — для ARMv8.2+ DotProd)",
    )
    parser.add_argument(
        "--calib-method",
        choices=["minmax", "entropy", "percentile"],
        default="minmax",
        help="Метод оцінки діапазонів активацій",
    )
    parser.add_argument("--no-per-channel", action="store_true", help="Вимкнути per-channel квантизацію ваг")
    parser.add_argument("--reduce-range", action="store_true", help="Звузити діапазон до 7 біт (проти переповнення)")
    parser.add_argument("--skip-preprocess", action="store_true", help="Пропустити quant_pre_process")
    parser.add_argument(
        "--no-protect-head",
        action="store_true",
        help="НЕ виключати вузли пост-обробки голови детекції (може знизити точність боксів)",
    )
    parser.add_argument(
        "--exclude-final-convs",
        action="store_true",
        help="Додатково залишити у FP32 фінальний шар Conv голови (краща точність, трохи повільніше)",
    )
    parser.add_argument(
        "--exclude-nodes",
        default="",
        help="Додаткові імена вузлів через кому для виключення з квантизації",
    )
    parser.add_argument(
        "--list-nodes",
        action="store_true",
        help="Показати знайдені вузли голови та вийти без квантизації",
    )
    return parser.parse_args()


def _resolve_quant_type(name: str):
    from onnxruntime.quantization import QuantType
    return QuantType.QInt8 if name == "qint8" else QuantType.QUInt8


def _resolve_quant_format(name: str):
    from onnxruntime.quantization import QuantFormat
    return QuantFormat.QDQ if name == "qdq" else QuantFormat.QOperator


def _resolve_calib_method(name: str):
    from onnxruntime.quantization import CalibrationMethod
    return {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }[name]


def _default_output_path(input_path: Path, mode: str) -> Path:
    suffix = {
        "static": "_int8_static",
        "dynamic": "_int8_dynamic",
        "fp16": "_fp16",
    }[mode]
    return input_path.with_name(f"{input_path.stem}{suffix}.onnx")


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Вхідна модель не знайдена: {in_path}")

    out_path = Path(args.output) if args.output else _default_output_path(in_path, args.mode)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta = read_model_meta(in_path)
    imgsz = int(args.imgsz) if args.imgsz is not None else int(meta.get("imgsz", 640))

    try:
        import onnx
    except ImportError as exc:
        raise SystemExit(
            "Пакет onnx не встановлено. Виконайте квантизацію з середовища export-env:\n"
            "  ~/export-env/bin/pip install -r requirements-export.txt"
        ) from exc

    onnx_model = onnx.load(str(in_path))
    input_name = onnx_model.graph.input[0].name

    auto_excluded: List[str] = []
    if not args.no_protect_head:
        auto_excluded = find_head_nodes_to_exclude(
            onnx_model, exclude_final_convs=args.exclude_final_convs
        )
    manual_excluded = [n.strip() for n in args.exclude_nodes.split(",") if n.strip()]
    nodes_to_exclude = sorted(set(auto_excluded) | set(manual_excluded))

    if args.list_nodes:
        print(f"[INFO] Загалом вузлів у моделі: {len(onnx_model.graph.node)}")
        print(f"[INFO] Автоматично захищені вузли голови ({len(auto_excluded)}):")
        for name in auto_excluded:
            print("  -", name)
        return

    if args.mode == "fp16":
        try:
            from onnxconverter_common import float16
        except ImportError as exc:
            raise SystemExit(
                "Для режиму --mode fp16 встановіть onnxconverter-common:\n"
                "  ~/export-env/bin/pip install onnxconverter-common"
            ) from exc

        print(f"[INFO] Конвертація у FP16 (keep_io_types=True): {in_path} -> {out_path}")
        model_fp16 = float16.convert_float_to_float16(onnx_model, keep_io_types=True)
        onnx.save(model_fp16, str(out_path))
    else:
        try:
            from onnxruntime.quantization import quantize_dynamic, quantize_static
        except ImportError as exc:
            raise SystemExit(
                "Пакет onnxruntime не встановлено. Використовуйте ~/export-env/bin/python."
            ) from exc

        weight_type = _resolve_quant_type(args.weight_type)

        if args.mode == "dynamic":
            print(
                f"[INFO] Dynamic INT8 квантизація: {in_path} -> {out_path} | "
                f"weight={args.weight_type}, per_channel={not args.no_per_channel}, "
                f"excluded={len(nodes_to_exclude)}"
            )
            quantize_dynamic(
                model_input=str(in_path),
                model_output=str(out_path),
                weight_type=weight_type,
                per_channel=not args.no_per_channel,
                reduce_range=args.reduce_range,
                nodes_to_exclude=nodes_to_exclude or None,
            )
        else:
            calib_files = list_calib_images(Path(args.calib_dir), args.max_calib)
            synthetic_count = 0
            if not calib_files:
                if not args.allow_synthetic_calib:
                    raise SystemExit(
                        f"Папка калібрування '{args.calib_dir}' порожня!\n"
                        "Зберіть 50–100 реальних кадрів командою:\n"
                        "  python scripts/collect_calib.py --count 80\n"
                        "або (лише для перевірки працездатності) додайте --allow-synthetic-calib."
                    )
                print(
                    "[WARN] Використовуються СИНТЕТИЧНІ випадкові кадри для калібрування! "
                    "Це підходить лише для smoke-тесту — точність детекції буде низькою."
                )
                synthetic_count = 16
            else:
                print(f"[INFO] Знайдено {len(calib_files)} реальних кадрів калібрування у {args.calib_dir}")

            work_input = in_path
            temp_file_path: Optional[Path] = None
            try:
                if not args.skip_preprocess:
                    try:
                        from onnxruntime.quantization.shape_inference import quant_pre_process

                        import os
                        fd, tmp_name = tempfile.mkstemp(suffix="_preproc.onnx")
                        os.close(fd)
                        Path(tmp_name).unlink(missing_ok=True)
                        temp_file_path = Path(tmp_name)
                        print("[INFO] Запуск quant_pre_process (shape inference & graph optimization)...")
                        quant_pre_process(str(in_path), str(temp_file_path), skip_symbolic_shape=True)
                        work_input = temp_file_path
                        # Оновлюємо input_name та імена вузлів голови після препроцесингу
                        pre_model = onnx.load(str(work_input))
                        input_name = pre_model.graph.input[0].name
                        if not args.no_protect_head:
                            auto_excluded = find_head_nodes_to_exclude(
                                pre_model, exclude_final_convs=args.exclude_final_convs
                            )
                            nodes_to_exclude = sorted(set(auto_excluded) | set(manual_excluded))
                    except Exception as exc:
                        print(f"[WARN] quant_pre_process не вдався ({exc}); продовжую без нього.")
                        work_input = in_path

                reader = build_calibration_reader(
                    image_paths=calib_files,
                    input_name=input_name,
                    imgsz=imgsz,
                    synthetic_count=synthetic_count,
                )

                act_type = _resolve_quant_type(args.activation_type)
                q_format = _resolve_quant_format(args.format)
                c_method = _resolve_calib_method(args.calib_method)

                print(
                    f"[INFO] Static INT8 PTQ: {work_input.name} -> {out_path} | "
                    f"format={args.format}, w={args.weight_type}, a={args.activation_type}, "
                    f"calib={args.calib_method}, per_channel={not args.no_per_channel}, "
                    f"excluded_head_nodes={len(nodes_to_exclude)}"
                )
                quantize_static(
                    model_input=str(work_input),
                    model_output=str(out_path),
                    calibration_data_reader=reader,
                    quant_format=q_format,
                    activation_type=act_type,
                    weight_type=weight_type,
                    per_channel=not args.no_per_channel,
                    reduce_range=args.reduce_range,
                    calibrate_method=c_method,
                    nodes_to_exclude=nodes_to_exclude or None,
                )
            finally:
                if temp_file_path is not None and temp_file_path.exists():
                    temp_file_path.unlink(missing_ok=True)

    # Оновлюємо meta.json поруч із новою моделлю
    new_meta = dict(meta)
    new_meta.update({
        "imgsz": imgsz,
        "precision": "fp16" if args.mode == "fp16" else "int8",
        "quant_mode": args.mode,
        "quant_format": args.format if args.mode == "static" else None,
        "weight_type": args.weight_type if args.mode != "fp16" else "fp16",
        "activation_type": args.activation_type if args.mode == "static" else None,
        "excluded_nodes_count": len(nodes_to_exclude) if args.mode != "fp16" else 0,
        "source_model": str(in_path),
    })
    meta_out = out_path.with_suffix(".meta.json")
    meta_out.write_text(json.dumps(new_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    in_mb = in_path.stat().st_size / (1024 * 1024)
    out_mb = out_path.stat().st_size / (1024 * 1024)
    ratio = in_mb / max(out_mb, 1e-6)
    print(f"[DONE] {in_mb:.2f} МБ -> {out_mb:.2f} МБ (стиснення {ratio:.2f}x) | мета: {meta_out}")


if __name__ == "__main__":
    main()
