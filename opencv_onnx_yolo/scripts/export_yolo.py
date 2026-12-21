"""Експорт YOLOv8 / YOLO11 / YOLO26 (Ultralytics) у статичний ONNX для cv2.dnn та квантизації.

Запускати у середовищі export-env (ultralytics, onnx, onnxslim). Усі тимчасові файли
(завантажені .pt, проміжний .onnx) лежать у тимчасовій папці і прибираються: у корені
проєкту та поточній директорії нічого зайвого не лишається.

Ліцензія: ваги й код Ultralytics — AGPL-3.0. Для комерційного/закритого використання
перегляньте умови або візьміть модель з дозвільною ліцензією (потрібен інший декодер виходу).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Експорт YOLOv8/YOLO11/YOLO26 у статичний ONNX (1x3xHxW)")
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Назва офіційної ваги (yolov8n.pt, yolo11n.pt, yolo26m.pt ...) або шлях до власного .pt",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Квадратний розмір входу, кратний 32 (320/416/640)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (17 перевірено з OpenCV 5.1 і ORT)")
    parser.add_argument("--output", default=None, help="Куди зберегти .onnx (за замовчуванням models/<name>.onnx)")
    parser.add_argument("--no-simplify", action="store_true", help="Не спрощувати граф (onnxslim)")
    parser.add_argument("--keep-weights", action="store_true", help="Зберегти вихідний .pt у models/weights/")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.imgsz % 32 != 0:
        raise SystemExit(f"--imgsz має бути кратним 32 (stride YOLO), отримано {args.imgsz}")
    try:
        from ultralytics import YOLO
        import onnx
    except ImportError as exc:
        raise SystemExit(
            f"Не вистачає пакета: {exc.name}.\n"
            "Встановіть у ОКРЕМЕ середовище (щоб не затерти ваш OpenCV):\n"
            "  python3 -m venv .venv-export && .venv-export/bin/pip install -r requirements-export.txt\n"
            "  .venv-export/bin/python scripts/export_yolo.py"
        ) from exc

    project_root = Path(__file__).resolve().parent.parent
    weights_arg = Path(args.model)
    local_weights = weights_arg.resolve() if weights_arg.suffix == ".pt" and weights_arg.exists() else None
    stem = weights_arg.stem
    out_path = Path(args.output).resolve() if args.output else project_root / "models" / f"{stem}.onnx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="yolo_export_") as tmp:
        os.chdir(tmp)  # ultralytics качає .pt та пише .onnx у поточну директорію
        try:
            weights = str(local_weights) if local_weights else args.model
            print(f"[INFO] Завантаження {weights} ...")
            model = YOLO(weights)
            print(f"[INFO] Експорт: imgsz={args.imgsz}, opset={args.opset}, simplify={not args.no_simplify}")
            # nms=None: сирий вихід (1, 4+C, N). Для YOLO26 nms=False дав би end-to-end (1, N, 6),
            # який src/detectors/yolo.py не підтримує.
            exported = Path(
                str(model.export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                                 simplify=not args.no_simplify, dynamic=False, half=False, nms=None))
            ).resolve()
            shutil.move(str(exported), str(out_path))
            if args.keep_weights and local_weights is None:
                pt = Path(tmp) / weights_arg.name
                if pt.exists():
                    wdir = project_root / "models" / "weights"
                    wdir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(pt), str(wdir / pt.name))
            nc = len(getattr(model, "names", {}) or {})
            try:
                import ultralytics
                ul_version = ultralytics.__version__
            except Exception:  # noqa: BLE001
                ul_version = "unknown"
        finally:
            os.chdir(cwd)

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    inp, out = onnx_model.graph.input[0], onnx_model.graph.output[0]
    in_shape = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
    out_shape = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
    print(f"[OK] ONNX валідний | input {inp.name} {in_shape} | output {out.name} {out_shape}")

    ok_layout = len(out_shape) == 3 and out_shape[1] == 4 + nc
    if not ok_layout:
        print(
            f"[WARN] Очікувався вихід (1, 4+{nc}, N), а отримано {out_shape}. Декодер у src/detectors/yolo.py "
            "підтримує лише сирий вихід YOLOv8/YOLO11/YOLO26, а не end-to-end (1, N, 6), як у YOLOv10."
        )

    meta = {
        "model_name": stem,
        "source_weights": args.model,
        "ultralytics_version": ul_version,
        "license": "AGPL-3.0 (Ultralytics)",
        "imgsz": int(args.imgsz),
        "opset": int(args.opset),
        "precision": "fp32",
        "num_classes": nc,
        "input_name": inp.name,
        "input_shape": in_shape,
        "output_name": out.name,
        "output_shape": out_shape,
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {out_path} ({out_path.stat().st_size / 2**20:.2f} МБ) + {meta_path.name}")


if __name__ == "__main__":
    main()
