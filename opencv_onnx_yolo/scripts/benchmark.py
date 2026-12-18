from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detector import create_detector, decode_yolov8_output, load_class_names
from src.preprocess import preprocess_image


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = a.reshape(-1).astype(np.float64)
    vb = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Бенчмарк та перевірка точності FP32 vs INT8 моделей у OpenCV 5.1 (ENGINE_ORT)"
    )
    parser.add_argument("--models", nargs="+", required=True, help="Один або декілька .onnx файлів")
    parser.add_argument("--image", default=None, help="Тестове зображення (або синтетичне, якщо не вказано)")
    parser.add_argument("--runtime", choices=["opencv", "onnxruntime"], default="opencv")
    parser.add_argument("--dnn-engine", choices=["auto", "ort", "opencv"], default="auto")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=5, help="Прогрівальних прогонів")
    parser.add_argument("--runs", type=int, default=30, help="Вимірюваних прогонів")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--classes", default="config/coco80.names")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = load_class_names(args.classes)

    if args.image:
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Не вдалося відкрити зображення: {args.image}")
    else:
        print("[WARN] --image не вказано — використовую тестове синтетичне зображення 640x480.")
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)

    ref_output: Optional[np.ndarray] = None
    ref_name: Optional[str] = None

    header = f"{'Модель':<28} {'МБ':>6} {'Mean мс':>9} {'P50 мс':>8} {'P95 мс':>8} {'FPS':>7} {'Det':>4} {'CosSim':>8} {'MAE':>9}"
    print("\n" + header)
    print("-" * len(header))

    for m_path_str in args.models:
        m_path = Path(m_path_str)
        detector = create_detector(
            model_path=m_path,
            runtime=args.runtime,
            dnn_engine=args.dnn_engine,
            imgsz=args.imgsz,
            conf_thres=args.conf,
            iou_thres=args.iou,
            class_names=class_names,
        )
        blob, info = preprocess_image(img, imgsz=detector.imgsz)

        # Прогрів
        for _ in range(max(0, args.warmup)):
            detector.forward_raw(blob)

        times_ms = []
        raw_out = None
        for _ in range(max(1, args.runs)):
            t0 = time.perf_counter()
            raw_out = detector.forward_raw(blob)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        assert raw_out is not None
        dets = decode_yolov8_output(raw_out, info, args.conf, args.iou, class_names)
        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        p50_ms = float(np.percentile(arr, 50))
        p95_ms = float(np.percentile(arr, 95))
        fps = 1000.0 / max(mean_ms, 1e-6)
        size_mb = m_path.stat().st_size / (1024 * 1024)

        if ref_output is None:
            ref_output = raw_out
            ref_name = m_path.name
            cos_str = "ref"
            mae_str = "ref"
        elif raw_out.shape == ref_output.shape:
            cos = cosine_similarity(ref_output, raw_out)
            mae = float(np.mean(np.abs(ref_output.astype(np.float64) - raw_out.astype(np.float64))))
            cos_str = f"{cos:.4f}"
            mae_str = f"{mae:.5f}"
        else:
            cos_str = "shape!"
            mae_str = "shape!"

        short_name = m_path.name if len(m_path.name) <= 28 else ("…" + m_path.name[-27:])
        print(
            f"{short_name:<28} {size_mb:>6.2f} {mean_ms:>9.2f} {p50_ms:>8.2f} "
            f"{p95_ms:>8.2f} {fps:>7.1f} {len(dets):>4d} {cos_str:>8} {mae_str:>9}"
        )

    if ref_name and len(args.models) > 1:
        print(f"\n[INFO] Еталон для CosSim/MAE: {ref_name} (чим ближче CosSim до 1.0000, тим точніша квантизація).")


if __name__ == "__main__":
    main()
