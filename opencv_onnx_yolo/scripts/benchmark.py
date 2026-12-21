"""Бенчмарк швидкості та ТОЧНОСТІ (FP32 еталон проти квантизованих моделей / інших рушіїв).

Перша модель у --models — еталон. Для кожної наступної друкуються:
  * латентність інференсу (без препроцесингу і NMS): mean / p50 / p95, мс;
  * recall / precision детекцій відносно еталона (той самий клас, IoU >= 0.5), середній IoU і |Δscore|;
  * похибка «сирого» виходу окремо для боксів (px) і оцінок класів (0..1).
Для точності потрібні РЕАЛЬНІ зображення, які НЕ входили в калібрування (--images data/eval).
Для швидкості достатньо одного зображення. Результати швидкості справедливі лише для CPU, на якому
запущено бенчмарк: x86 і ARM64 поводяться по-різному, міряйте на цільовому пристрої.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.detectors import create_detector, load_class_names, read_model_meta  # noqa: E402
from src.detectors.yolo import decode_yolov8_output  # noqa: E402
from src.metrics import AgreementStats, split_raw_diff  # noqa: E402
from src.preprocess import preprocess_image  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(path: Optional[str], limit: int) -> List[np.ndarray]:
    if not path:
        return []
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.suffix.lower() in IMG_EXTS)
    imgs = []
    for f in files[:limit] if limit > 0 else files:
        im = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if im is not None:
            imgs.append(im)
    return imgs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Бенчмарк і порівняння точності ONNX-моделей YOLO")
    p.add_argument("--models", nargs="+", required=True, help="Перша — еталон (FP32), далі порівнювані")
    p.add_argument("--images", default=None, help="Файл або папка зображень для оцінки точності (не з calib!)")
    p.add_argument("--max-images", type=int, default=32)
    p.add_argument("--runtimes", nargs="+", choices=["opencv", "onnxruntime"], default=["opencv"],
                   help="Можна кілька: кожна модель проганяється у кожному рушії")
    p.add_argument("--dnn-engine", choices=["auto", "opencv", "ort"], default="auto")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="Для onnxruntime: cpu або cuda")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--classes", default="config/coco80.names")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for mp in args.models:
        if read_model_meta(mp).get("arch"):
            raise SystemExit(f"[ERROR] {mp}: benchmark.py підтримує лише YOLO. Швидкість DETR: main.py --headless")
    names = load_class_names(args.classes)
    imgs = collect_images(args.images, args.max_images)
    if not imgs:
        print("[WARN] --images не задано: швидкість міряється на синтетичному кадрі, ТОЧНІСТЬ не оцінюється.")
        imgs = [np.random.default_rng(0).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)]
        accuracy = False
    else:
        # Порівнювати є з чим, якщо комбінацій модель×рушій більше однієї (зокрема одна модель на cv2.dnn і ORT)
        accuracy = len(args.models) * len(args.runtimes) > 1
        print(f"[INFO] Зображень для оцінки: {len(imgs)}")

    ref_dets = ref_raw = None  # еталонні детекції / сирі виходи для кожного рушія окремо не порівнюємо
    header = (f"{'Модель':<26} {'Рушій':<12} {'МБ':>6} {'mean мс':>8} {'p50':>7} {'p95':>7} "
              f"{'recall':>7} {'prec':>6} {'mIoU':>6} {'|Δs|':>6} {'box px':>7} {'cls Δ':>6}")
    print("\n" + header + "\n" + "-" * len(header))

    for rt in args.runtimes:
        for mi, mp in enumerate(args.models):
            det = create_detector(mp, runtime=rt, dnn_engine=args.dnn_engine, conf_thres=args.conf,
                                  iou_thres=args.iou, class_names=names, threads=args.threads,
                                  device=args.device)
            blobs = [preprocess_image(im, det.imgsz) for im in imgs]
            for _ in range(max(0, args.warmup)):
                det.forward_raw(blobs[0][0])
            times = []
            for k in range(max(1, args.runs)):
                blob = blobs[k % len(blobs)][0]
                t0 = time.perf_counter()
                det.forward_raw(blob)
                times.append((time.perf_counter() - t0) * 1000.0)
            t = np.asarray(times)

            raws = [det.forward_raw(b) for b, _ in blobs]
            dets = [decode_yolov8_output(r, info, args.conf, args.iou, names) for r, (_, info) in zip(raws, blobs)]
            cols = ["ref"] * 6
            if mi == 0 and rt == args.runtimes[0]:
                ref_dets, ref_raw = dets, raws
            elif accuracy and ref_dets is not None:
                st = AgreementStats()
                box_e, cls_e = [], []
                for rd, cd, rr, cr in zip(ref_dets, dets, ref_raw, raws):
                    st.add(rd, cd)
                    if rr.shape == cr.shape:  # сирі виходи моделей з різним imgsz напряму не порівняти
                        d = split_raw_diff(rr, cr)
                        box_e.append(d["box_mae_px"])
                        cls_e.append(d["cls_max_abs"])
                cols = [f"{st.recall:.3f}", f"{st.precision:.3f}", f"{st.mean_iou:.3f}", f"{st.mean_dscore:.3f}",
                        f"{np.mean(box_e):.2f}" if box_e else "n/a", f"{np.max(cls_e):.2f}" if cls_e else "n/a"]
            else:
                cols = ["-"] * 6
            label = {"opencv": f"cv2.dnn/{args.dnn_engine}", "onnxruntime": f"ort/{args.device}"}[rt]
            nm = Path(mp).name if len(Path(mp).name) <= 26 else "…" + Path(mp).name[-25:]
            print(f"{nm:<26} {label:<12} {Path(mp).stat().st_size / 2**20:>6.1f} {t.mean():>8.1f} "
                  f"{np.percentile(t, 50):>7.1f} {np.percentile(t, 95):>7.1f} "
                  + " ".join(f"{c:>{w}}" for c, w in zip(cols, (7, 6, 6, 6, 7, 6))))

    print("\nrecall/prec: частки збігів детекцій з еталоном (клас співпав, IoU>=0.5); "
          "box px: середня |Δ| координат у впевнених кандидатів; cls Δ: макс. |Δ| оцінок класів.")


if __name__ == "__main__":
    main()
