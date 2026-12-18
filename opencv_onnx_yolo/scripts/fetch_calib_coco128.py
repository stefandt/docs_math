"""Завантажує COCO128 (128 різноманітних зображень, 80 класів) для калібрування INT8.

Чому це кращий початок, ніж кадри з кімнатної камери: калібрування оцінює діапазони активацій
для ВСІХ класів, а камера в одній кімнаті бачить 2–5 класів. Для вашої сцени краще змішати:
128 кадрів COCO + 30–50 кадрів з вашої камери (scripts/collect_calib.py).
Дані: https://github.com/ultralytics/assets/releases (ліцензія набору — див. coco128 README).
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Завантаження COCO128 у data/calib")
    parser.add_argument("--output-dir", default="data/calib", help="Калібрувальні кадри")
    parser.add_argument("--eval-dir", default="data/eval", help="Окремі кадри для перевірки точності (не з калібрування!)")
    parser.add_argument("--eval-count", type=int, default=32, help="Скільки кадрів відкласти у --eval-dir")
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()

    out, ev = Path(args.output_dir), Path(args.eval_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zpath = Path(tmp) / "coco128.zip"
        print(f"[INFO] Завантаження {args.url} ...")
        urllib.request.urlretrieve(args.url, zpath)  # noqa: S310 (фіксований https-URL)
        names = []
        with zipfile.ZipFile(zpath) as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                name = Path(info.filename)
                if name.suffix.lower() in {".jpg", ".jpeg", ".png"} and "images" in name.parts:
                    names.append((info, name.name))
            n_eval = max(0, min(args.eval_count, len(names) - 1))
            split = len(names) - n_eval
            for k, (info, base) in enumerate(names):
                target = (out if k < split else ev) / f"coco128_{base}"  # лише ім'я файлу: без path traversal
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"[DONE] калібрування: {split} -> {out}; перевірка: {n_eval} -> {ev}")


if __name__ == "__main__":
    main()
