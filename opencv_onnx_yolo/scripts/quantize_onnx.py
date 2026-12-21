"""Квантизація YOLO ONNX: Static INT8 PTQ (QDQ), Dynamic INT8, FP16.

Запускати у export-env (onnx + onnxruntime + opencv). Результат — звичайний .onnx, який
читає і cv2.dnn, і onnxruntime.

Головне про «захист голови». Голова YOLOv8/YOLO11 після останніх згорток cls/box містить
DFL (Reshape -> Transpose -> Softmax -> Conv 1x1 з одним вихідним каналом), декодування боксів
(Slice/Sub/Add/Div/Mul/Concat) і Sigmoid для класів. Ці вузли дрібні, але чутливі до
округлення, тому за замовчуванням лишаються у FP32 (--protect tail). Без цього Sigmoid класів
у перевірці на реальній YOLOv8n давав нульові оцінки всіх класів (див. docs/REVIEW.md).
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detectors import read_model_meta, resolve_imgsz  # noqa: E402
from src.preprocess import preprocess_image  # noqa: E402

CALIB_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COMPUTE_OPS = ("Conv", "MatMul", "Gemm")


def find_head_nodes_to_exclude(onnx_model, protect: str = "tail") -> List[str]:
    """Імена вузлів «хвоста» детекції, які лишаються у FP32.

    protect:
      none        — нічого не захищати;
      tail        — усе між фінальними згортками cls/box і виходом, включно з DFL-Conv;
      tail+final  — додатково самі фінальні згортки (cv2.*.2 і cv3.*.2): трохи точніше, трохи повільніше.

    Алгоритм (без жорстких імен вузлів): іти назад від виходів графа через усі вузли; зупинитись
    на обчислювальному вузлі (Conv/MatMul/Gemm) з >1 вихідним каналом — це «фінальна згортка».
    DFL-Conv має рівно 1 вихідний канал (ваги 1x16x1x1), тому потрапляє у хвіст, а не в межу.
    Евристика перевірена на YOLOv8n і YOLO11n; для інших архітектур перегляньте --list-nodes.
    """
    if protect not in ("none", "tail", "tail+final"):
        raise ValueError(f"protect: none | tail | tail+final, отримано '{protect}'")
    if protect == "none":
        return []

    graph = onnx_model.graph
    producer = {out: node for node in graph.node for out in node.output if out}
    out_channels = {init.name: int(init.dims[0]) for init in graph.initializer if len(init.dims) >= 1}

    def is_boundary(node) -> bool:
        if node.op_type not in COMPUTE_OPS or len(node.input) < 2:
            return False
        return out_channels.get(node.input[1], 2) > 1

    tail: set[str] = set()
    boundary: set[str] = set()
    seen: set[int] = set()
    stack = [producer[o.name] for o in graph.output if o.name in producer]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if is_boundary(node):
            if node.name:
                boundary.add(node.name)
            continue
        if node.name:
            tail.add(node.name)
        stack.extend(producer[i] for i in node.input if i in producer)

    return sorted(tail | boundary if protect == "tail+final" else tail)


def list_calib_images(calib_dir: Path, max_calib: int) -> List[Path]:
    if not calib_dir.exists():
        return []
    files = sorted(p for p in calib_dir.rglob("*") if p.is_file() and p.suffix.lower() in CALIB_EXTS)
    if max_calib > 0 and len(files) > max_calib:
        idxs = np.linspace(0, len(files) - 1, num=max_calib, dtype=int)  # рівномірна вибірка
        files = [files[i] for i in idxs]
    return files


def build_calibration_reader(image_paths: Sequence[Path], input_name: str, imgsz: Tuple[int, int],
                             synthetic_count: int = 0):
    from onnxruntime.quantization import CalibrationDataReader

    class YoloCalibrationDataReader(CalibrationDataReader):
        """Ліниво читає кадри; препроцесинг ТОЙ САМИЙ, що й у робочому інференсі (src.preprocess)."""

        def __init__(self) -> None:
            if not image_paths and synthetic_count <= 0:
                raise RuntimeError("Немає жодного кадру для калібрування!")
            self._idx = 0
            self._rng = np.random.default_rng(42)

        def get_next(self) -> Optional[Dict[str, np.ndarray]]:
            if image_paths:
                while self._idx < len(image_paths):
                    path = image_paths[self._idx]
                    self._idx += 1
                    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if img is None:
                        print(f"[WARN] Пропущено пошкоджене зображення: {path}")
                        continue
                    return {input_name: preprocess_image(img, imgsz=imgsz)[0]}
                return None
            if self._idx < synthetic_count:
                self._idx += 1
                fake = self._rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
                return {input_name: preprocess_image(fake, imgsz=imgsz)[0]}
            return None

        def rewind(self) -> None:
            self._idx = 0
            self._rng = np.random.default_rng(42)

    return YoloCalibrationDataReader()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Квантизація YOLO ONNX (static INT8 QDQ / dynamic INT8 / FP16)")
    p.add_argument("--input", required=True, help="FP32 модель, напр. models/yolov8n.onnx")
    p.add_argument("--output", default=None, help="Результат (за замовчуванням <input>_int8_static.onnx тощо)")
    p.add_argument("--mode", choices=["static", "dynamic", "fp16"], default="static")
    p.add_argument("--calib-dir", default="data/calib", help="Папка з калібрувальними зображеннями")
    p.add_argument("--max-calib", type=int, default=64,
                   help="Макс. кількість кадрів (рівномірна вибірка). Для percentile/entropy беріть 16-32: "
                        "вони тримають гістограми всіх тензорів у RAM")
    p.add_argument("--allow-synthetic-calib", action="store_true", help="ЛИШЕ smoke-тест: випадкові кадри")
    p.add_argument("--imgsz", type=int, default=None, help="Розмір входу (за замовчуванням із моделі/meta.json)")
    p.add_argument("--format", choices=["qdq", "qoperator"], default="qdq")
    p.add_argument("--weight-type", choices=["qint8", "quint8"], default="qint8")
    p.add_argument("--activation-type", choices=["quint8", "qint8"], default="quint8",
                   help="Тип активацій. Який швидший на вашому CPU — міряйте benchmark.py, не гадайте")
    p.add_argument("--calib-method", choices=["minmax", "entropy", "percentile"], default="minmax")
    p.add_argument("--no-per-channel", action="store_true", help="Вимкнути per-channel квантизацію ваг")
    p.add_argument("--reduce-range", action="store_true", help="7-бітний діапазон ваг (для старих x86 без VNNI)")
    p.add_argument("--skip-preprocess", action="store_true", help="Пропустити quant_pre_process")
    p.add_argument("--protect", choices=["none", "tail", "tail+final"], default="tail",
                   help="Які вузли голови лишити у FP32 (див. docstring)")
    p.add_argument("--exclude-nodes", default="", help="Додаткові імена вузлів через кому")
    p.add_argument("--list-nodes", action="store_true", help="Показати вузли, що лишаться FP32, і вийти")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"Вхідна модель не знайдена: {in_path}")
    suffix = {"static": "_int8_static", "dynamic": "_int8_dynamic", "fp16": "_fp16"}[args.mode]
    out_path = Path(args.output) if args.output else in_path.with_name(f"{in_path.stem}{suffix}.onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    missing = []
    for pkg in ("onnx", "onnxruntime"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise SystemExit(
            f"У цьому середовищі немає пакета(ів): {', '.join(missing)}.\n"
            "Встановіть їх в onnx-env (це не зачепить ваш cv2):\n"
            "  ~/onnx-env/bin/pip install -r requirements-runtime.txt"
        )
    import onnx

    meta = read_model_meta(in_path)
    if meta.get("arch"):
        raise SystemExit(f"[ERROR] {in_path}: квантизація підтримує лише YOLO (інший препроцесинг і голова).")
    manual = [n.strip() for n in args.exclude_nodes.split(",") if n.strip()]

    with tempfile.TemporaryDirectory(prefix="yolo_quant_") as tmp:
        work = in_path
        if args.mode != "fp16" and not args.skip_preprocess:
            try:
                from onnxruntime.quantization.shape_inference import quant_pre_process
                work = Path(tmp) / "preproc.onnx"
                quant_pre_process(str(in_path), str(work), skip_symbolic_shape=True)
            except Exception as exc:  # noqa: BLE001
                print(f"[WARN] quant_pre_process не вдався ({exc}); працюю з вихідним графом.")
                work = in_path

        model = onnx.load(str(work))
        inp = model.graph.input[0]
        input_name = inp.name
        dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        model_hw = (int(dims[2]), int(dims[3])) if len(dims) == 4 and dims[2] > 0 and dims[3] > 0 else None
        try:
            # (H, W): несквадратну модель калібруємо кадрами її форми; imgsz у meta може бути списком
            imgsz = resolve_imgsz(args.imgsz, meta, model_hw)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

        auto = find_head_nodes_to_exclude(model, args.protect)
        nodes_to_exclude = sorted(set(auto) | set(manual))
        if args.list_nodes:
            print(f"[INFO] Вузлів у графі: {len(model.graph.node)}; FP32 лишаться {len(nodes_to_exclude)}:")
            by_name = {n.name: n for n in model.graph.node}
            for name in nodes_to_exclude:
                print(f"  - {by_name[name].op_type:10s} {name}" if name in by_name else f"  - {name}")
            return

        if args.mode == "fp16":
            # Конвертер із самого ORT: onnxconverter-common 1.16 ламає YOLOv8 на вузлах Resize
            # ("Type (tensor(float)) of output arg ... Resize_output_0 ... does not match tensor(float16)")
            ## from onnxconverter_common import float16
            from onnxruntime.transformers.float16 import convert_float_to_float16
            print("[INFO] FP16 (keep_io_types=True). Прискорює на GPU (--device cuda); на більшості CPU лише зменшує файл.")
            onnx.save(convert_float_to_float16(model, keep_io_types=True), str(out_path))
        else:
            from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                                  quantize_dynamic, quantize_static)
            wt = QuantType.QInt8 if args.weight_type == "qint8" else QuantType.QUInt8
            if args.mode == "dynamic":
                print("[WARN] Dynamic INT8 для Conv-мереж часто повільніший за FP32 і може не завантажитись у "
                      "cv2.dnn (ConvInteger). Для YOLO використовуйте static.")
                quantize_dynamic(str(work), str(out_path), weight_type=wt, per_channel=not args.no_per_channel,
                                 reduce_range=args.reduce_range, nodes_to_exclude=nodes_to_exclude or None)
            else:
                files = list_calib_images(Path(args.calib_dir), args.max_calib)
                synthetic = 0
                if not files:
                    if not args.allow_synthetic_calib:
                        raise SystemExit(
                            f"Папка калібрування '{args.calib_dir}' порожня.\n"
                            "  python scripts/fetch_calib_coco128.py        # 128 різноманітних кадрів COCO\n"
                            "  python scripts/collect_calib.py --count 40   # + кадри вашої камери\n"
                            "(лише для smoke-тесту: --allow-synthetic-calib)")
                    print("[WARN] СИНТЕТИЧНІ кадри: точність детекції буде низькою, це лише перевірка працездатності.")
                    synthetic = 16
                else:
                    print(f"[INFO] Калібрування на {len(files)} кадрах із {args.calib_dir}")
                method = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
                          "percentile": CalibrationMethod.Percentile}[args.calib_method]
                print(f"[INFO] Static INT8 {args.format}: w={args.weight_type} a={args.activation_type} "
                      f"calib={args.calib_method} per_channel={not args.no_per_channel} "
                      f"protect={args.protect} (FP32 вузлів: {len(nodes_to_exclude)})")
                quantize_static(
                    model_input=str(work), model_output=str(out_path),
                    calibration_data_reader=build_calibration_reader(files, input_name, imgsz, synthetic),
                    quant_format=QuantFormat.QDQ if args.format == "qdq" else QuantFormat.QOperator,
                    activation_type=QuantType.QInt8 if args.activation_type == "qint8" else QuantType.QUInt8,
                    weight_type=wt, per_channel=not args.no_per_channel, reduce_range=args.reduce_range,
                    calibrate_method=method, nodes_to_exclude=nodes_to_exclude or None,
                )

    new_meta = dict(meta)
    new_meta.update({
        "imgsz": imgsz[0] if imgsz[0] == imgsz[1] else list(imgsz),
        "precision": "fp16" if args.mode == "fp16" else "int8",
        "quant_mode": args.mode,
        "quant_format": args.format if args.mode == "static" else None,
        "weight_type": None if args.mode == "fp16" else args.weight_type,
        "activation_type": args.activation_type if args.mode == "static" else None,
        "calib_method": args.calib_method if args.mode == "static" else None,
        "protect": args.protect,
        "fp32_nodes": 0 if args.mode == "fp16" else len(nodes_to_exclude),
        "source_model": in_path.name,
    })
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(new_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    a, b = in_path.stat().st_size / 2**20, out_path.stat().st_size / 2**20
    print(f"[DONE] {a:.2f} МБ -> {b:.2f} МБ ({a / max(b, 1e-6):.2f}x) | {out_path}")
    print("[NEXT] Обов'язково перевірте точність: python scripts/benchmark.py --models "
          f"{in_path} {out_path} --images data/eval")


if __name__ == "__main__":
    main()
