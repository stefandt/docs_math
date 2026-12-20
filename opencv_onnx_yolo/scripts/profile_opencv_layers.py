"""Пошаровий профіль cv2.dnn (ENGINE_OPENCV): де саме йде час у FP32 та INT8.

Для чого. Гіпотеза: INT8 у ENGINE_OPENCV повільніший за FP32, бо QDQ-вузли не зливаються
в цілочисельні оператори, і між згортками лишаються окремі шари Dequantize/Quantize та float-активації.
Скрипт нічого не доводить сам, він знімає факти: який шар скільки часу займає в кожній моделі.

Що вимірюється.
  * Один «прогін» = net.forward() з уже встановленим входом. Перші --warmup прогонів відкидаються.
  * Для кожного шару береться МЕДІАНА його часу за --runs прогонів (стійко до викидів).
  * Час шару береться з net.getPerfProfile(): масив тіків, по одному елементу на шар,
    частота тіків = cv2.getTickFrequency() (в OpenCV 5.1 це 1e9, тобто нс). Перевіряється скриптом.
  * «Сума шарів» порівнюється з виміряним часом forward(): розбіжність показує накладні витрати
    поза шарами (копіювання, розподіл пам'яті). Якщо вона велика, висновки по шарах ненадійні.

Приклад (на ARM, у ~/onnx-env, з реальним кадром):
  ~/onnx-env/bin/python scripts/profile_opencv_layers.py \
      --models models/yolov8n.onnx models/yolov8n_int8.onnx \
      --image data/eval/coco128_000000000529.jpg --threads 0 --runs 20 --csv out/prof_n_t0.csv
  ~/onnx-env/bin/python scripts/profile_opencv_layers.py \
      --models models/yolov8n.onnx models/yolov8n_int8.onnx \
      --image data/eval/coco128_000000000529.jpg --threads 1 --runs 10

--threads 0 = залишити значення OpenCV за замовчуванням; N>0 = cv2.setNumThreads(N).
Порівняння 0 проти 1 показує, чи повільність INT8 пов'язана з паралелізацією, а не з набором шарів.
--no-opt вимикає dispatch-оптимізації (NEON_DOTPROD тощо): порівняння з прогоном без нього показує,
чи використовує ядро Conv2Int8 такий код.
Працює лише з ENGINE_OPENCV: ENGINE_ORT всередині OpenCV не віддає пошарового профілю.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocess import preprocess_image  # noqa: E402

Q_TYPES = {"QuantizeLinear", "DequantizeLinear"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Пошаровий профіль cv2.dnn ENGINE_OPENCV для FP32/INT8 моделей")
    p.add_argument("--models", nargs="+", required=True, help="Одна або кілька .onnx (зазвичай FP32 і INT8)")
    p.add_argument("--image", default=None, help="Реальний кадр; без нього вхід = випадковий тензор")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--threads", type=int, default=0, help="0 = за замовчуванням OpenCV; N = cv2.setNumThreads(N)")
    p.add_argument("--no-opt", action="store_true",
                   help="cv2.setUseOptimized(False): вимкнути dispatch-гілки (напр. NEON_DOTPROD), лишити baseline. "
                        "Якщо час Conv2Int8 не змінився, його ядро не використовує dispatch-код")
    p.add_argument("--top", type=int, default=12, help="Скільки найдовших шарів друкувати")
    p.add_argument("--csv", default=None, help="Куди зберегти таблицю шарів (model,layer,type,median_ms)")
    return p.parse_args()


def make_input(image: Optional[str], imgsz: int) -> np.ndarray:
    if image:
        im = cv2.imread(image, cv2.IMREAD_COLOR)
        if im is None:
            raise SystemExit(f"[ERROR] Не вдалося прочитати зображення: {image}")
        blob, _ = preprocess_image(im, imgsz)
        return blob
    rng = np.random.default_rng(0)
    return rng.random((1, 3, imgsz, imgsz), dtype=np.float32)


def load_net(path: str) -> cv2.dnn.Net:
    if not hasattr(cv2.dnn, "ENGINE_OPENCV"):
        raise SystemExit("[ERROR] У цьому OpenCV немає cv2.dnn.ENGINE_OPENCV (потрібен OpenCV 5.1; у 5.0 це ENGINE_NEW).")
    try:
        return cv2.dnn.readNetFromONNX(path, cv2.dnn.ENGINE_OPENCV)
    except cv2.error as exc:
        raise SystemExit(f"[ERROR] OpenCV не завантажив '{path}': {exc}")


def profile_model(path: str, blob: np.ndarray, runs: int, warmup: int) -> Dict:
    net = load_net(path)
    for _ in range(max(warmup, 1)):
        net.setInput(blob)
        net.forward()
    # Імена шарів беремо ПІСЛЯ першого forward(): рушій перебудовує граф (наприклад, додає шари
    # TransformLayout), і до цього кількість шарів не збігається з довжиною getPerfProfile().
    names: Tuple[str, ...] = net.getLayerNames()
    types = [net.getLayer(n).type for n in names]

    tick_ns = 1e9 / cv2.getTickFrequency()
    per_layer: List[List[float]] = [[] for _ in names]
    wall: List[float] = []
    for _ in range(runs):
        net.setInput(blob)
        t0 = time.perf_counter()
        net.forward()
        wall.append((time.perf_counter() - t0) * 1e3)
        _, ticks = net.getPerfProfile()
        ticks = np.asarray(ticks).reshape(-1)
        if ticks.size != len(names):
            raise SystemExit(
                f"[ERROR] getPerfProfile повернув {ticks.size} значень, а шарів {len(names)}: "
                "пошаровий профіль у цій збірці недоступний."
            )
        for i, t in enumerate(ticks):
            per_layer[i].append(float(t) * tick_ns / 1e6)  # мс

    med = [statistics.median(v) for v in per_layer]
    return {
        "path": path,
        "names": names,
        "types": types,
        "layer_ms": med,
        "wall_ms": statistics.median(wall),
        "wall_p95_ms": float(np.percentile(wall, 95)),
        "wall_all": wall,
    }


def by_type(res: Dict) -> Dict[str, Tuple[int, float]]:
    acc: Dict[str, List[float]] = defaultdict(list)
    for t, ms in zip(res["types"], res["layer_ms"]):
        acc[t].append(ms)
    return {t: (len(v), sum(v)) for t, v in acc.items()}


def print_report(res: Dict, top: int) -> None:
    total = sum(res["layer_ms"])
    print(f"\n=== {res['path']} ===")
    print(f"forward() медіана {res['wall_ms']:.2f} мс (p95 {res['wall_p95_ms']:.2f}); "
          f"сума шарів {total:.2f} мс ({100 * total / res['wall_ms']:.0f} % від forward); шарів: {len(res['names'])}")
    q_ms = sum(ms for t, ms in zip(res["types"], res["layer_ms"]) if t in Q_TYPES)
    q_n = sum(1 for t in res["types"] if t in Q_TYPES)
    print(f"Quantize/Dequantize окремими шарами: {q_n} шт., {q_ms:.2f} мс ({100 * q_ms / total:.1f} % суми шарів)")
    print(f"{'тип шару':<20}{'кільк.':>7}{'мс':>10}{'%':>7}")
    for t, (n, ms) in sorted(by_type(res).items(), key=lambda kv: -kv[1][1]):
        print(f"{t:<20}{n:>7}{ms:>10.2f}{100 * ms / total:>7.1f}")
    print(f"Топ-{top} найдовших шарів:")
    order = sorted(range(len(res["names"])), key=lambda i: -res["layer_ms"][i])[:top]
    for i in order:
        print(f"  {res['layer_ms'][i]:>8.3f} мс  {res['types'][i]:<18} {res['names'][i]}")


def print_comparison(a: Dict, b: Dict) -> None:
    ta, tb = by_type(a), by_type(b)
    print(f"\n=== Порівняння: {Path(a['path']).name} (A) проти {Path(b['path']).name} (B) ===")
    print(f"forward(): A {a['wall_ms']:.2f} мс, B {b['wall_ms']:.2f} мс, B/A = {b['wall_ms'] / a['wall_ms']:.2f}")
    print(f"{'тип шару':<20}{'A, мс':>10}{'B, мс':>10}{'B-A, мс':>10}")
    keys = sorted(set(ta) | set(tb), key=lambda k: -abs(tb.get(k, (0, 0.0))[1] - ta.get(k, (0, 0.0))[1]))
    for k in keys:
        ma, mb = ta.get(k, (0, 0.0))[1], tb.get(k, (0, 0.0))[1]
        print(f"{k:<20}{ma:>10.2f}{mb:>10.2f}{mb - ma:>10.2f}")


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        cv2.setNumThreads(args.threads)
    if args.no_opt:
        cv2.setUseOptimized(False)
    blob = make_input(args.image, args.imgsz)
    print(f"OpenCV {cv2.__version__}; потоків cv2: {cv2.getNumThreads()}; useOptimized={cv2.useOptimized()}; "
          f"вхід: {'кадр ' + args.image if args.image else 'випадковий тензор'}; "
          f"runs={args.runs}, warmup={args.warmup}")

    results = [profile_model(m, blob, args.runs, args.warmup) for m in args.models]
    for r in results:
        print_report(r, args.top)
    if len(results) >= 2:
        print_comparison(results[0], results[1])

    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "layer", "type", "median_ms"])
            for r in results:
                for n, t, ms in zip(r["names"], r["types"], r["layer_ms"]):
                    w.writerow([Path(r["path"]).name, n, t, f"{ms:.4f}"])
        print(f"\nТаблицю шарів збережено: {out}")


if __name__ == "__main__":
    main()
