"""Завантажує випадкову вибірку зображень Open Images V7 (validation) для калібрування INT8.

Навіщо: модель yolov8s-oiv7 навчена на 601 класі Open Images. Кадри COCO (80 класів)
погано покривають розподіли її активацій, тому калібрування на них дає більшу втрату точності.
Калібрувальна і оцінювальна вибірки не перетинаються (одна випадкова перестановка, фіксований seed).

Джерела (ліцензія зображень — CC BY 2.0, див. https://storage.googleapis.com/openimages/web/factsfigures_v7.html):
  список ID:  https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv
  зображення: https://open-images-dataset.s3.amazonaws.com/validation/<ImageID>.jpg
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

IDS_URL = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
IMG_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"


def fetch(url: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def download(image_id: str, dst: Path) -> bool:
    if dst.exists():
        return True
    try:
        data = fetch(IMG_URL.format(image_id))
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] {image_id}: {e}")
        return False
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
        print(f"[WARN] {image_id}: не декодується, пропускаю")
        return False
    dst.write_bytes(data)
    return True


def fill(ids: list[str], out: Path, count: int, workers: int) -> list[str]:
    """Завантажує `count` зображень із черги `ids`; повертає невикористаний залишок черги."""
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    while done < count and ids:
        batch, ids = ids[: count - done], ids[count - done:]
        with ThreadPoolExecutor(workers) as ex:
            ok = ex.map(lambda i: download(i, out / f"oiv7_{i}.jpg"), batch)
            done += sum(ok)
    print(f"[DONE] {done} зображень -> {out}")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Завантаження Open Images V7 (validation) для калібрування")
    parser.add_argument("--output-dir", default="data/calib_oiv7", help="Калібрувальні кадри")
    parser.add_argument("--eval-dir", default="data/eval_oiv7", help="Окремі кадри для перевірки точності")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    print(f"[INFO] Список ID: {IDS_URL}")
    rows = csv.DictReader(io.StringIO(fetch(IDS_URL, timeout=120).decode("utf-8")))
    ids = [r["ImageID"] for r in rows]
    random.Random(args.seed).shuffle(ids)
    print(f"[INFO] У validation {len(ids)} зображень, беру {args.count} + {args.eval_count}")

    ids = fill(ids, Path(args.output_dir), args.count, args.workers)
    fill(ids, Path(args.eval_dir), args.eval_count, args.workers)


if __name__ == "__main__":
    main()
