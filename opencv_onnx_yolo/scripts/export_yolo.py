from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Експорт моделі YOLOv8/YOLO11 у статичний ONNX для OpenCV 5.1 ENGINE_ORT та квантизації"
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Назва або шлях моделі Ultralytics (напр. yolov8n.pt, yolo11n.pt, yolov8s.pt)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Квадратний розмір входу (320/416/640)")
    parser.add_argument("--opset", type=int, default=17, help="Версія ONNX opset (рекомендовано 17)")
    parser.add_argument(
        "--output",
        default=None,
        help="Шлях вихідного .onnx файлу (за замовчуванням models/<name>.onnx)",
    )
    parser.add_argument("--no-simplify", action="store_true", help="Вимкнути спрощення графа (onnxslim)")
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Динамічний batch/shape (не рекомендовано для INT8-квантизації та OpenCV DNN)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Пакет ultralytics не встановлено.\n"
            "ВАЖЛИВО: встановлюйте його в ОКРЕМЕ середовище, щоб не перезаписати кастомний OpenCV 5.1:\n"
            "  python3 -m venv ~/export-env\n"
            "  ~/export-env/bin/pip install -r requirements-export.txt\n"
            "  ~/export-env/bin/python scripts/export_yolo.py"
        ) from exc

    model_stem = Path(args.model).stem
    out_path = Path(args.output) if args.output else Path("models") / f"{model_stem}.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Завантаження {args.model}...")
    model = YOLO(args.model)

    print(
        f"[INFO] Експорт у ONNX: imgsz={args.imgsz}, opset={args.opset}, "
        f"simplify={not args.no_simplify}, dynamic={args.dynamic}"
    )
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
        dynamic=args.dynamic,
        half=False,
    )
    exported_path = Path(str(exported))
    if exported_path.resolve() != out_path.resolve():
        shutil.copy2(exported_path, out_path)
        print(f"[INFO] Скопійовано у {out_path}")

    meta = {
        "model_name": model_stem,
        "source_weights": args.model,
        "imgsz": int(args.imgsz),
        "opset": int(args.opset),
        "precision": "fp32",
        "dynamic": bool(args.dynamic),
    }

    try:
        import onnx

        onnx_model = onnx.load(str(out_path))
        onnx.checker.check_model(onnx_model)
        inp = onnx_model.graph.input[0]
        out = onnx_model.graph.output[0]
        inp_shape = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
        out_shape = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
        meta["input_name"] = inp.name
        meta["input_shape"] = inp_shape
        meta["output_name"] = out.name
        meta["output_shape"] = out_shape
        print(f"[OK] ONNX валідний | input: {inp.name} {inp_shape} | output: {out.name} {out_shape}")
    except ImportError:
        print("[WARN] Пакет onnx не встановлено — перевірку onnx.checker пропущено.")

    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[DONE] Збережено: {out_path} ({size_mb:.2f} МБ) та {meta_path}")


if __name__ == "__main__":
    main()
