"""Завантажує готову модель DETR (RF-DETR або D-FINE, FP32 ONNX) у models/ і пише поруч .meta.json.

Джерело: https://huggingface.co/onnx-community (конвертація оригінальних моделей, ліцензія Apache-2.0).
Версії файлів зафіксовано, цілісність перевіряється за SHA-256. Потрібна лише стандартна бібліотека.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

# модель: (arch, репозиторій, ревізія, SHA-256 файлу onnx/model.onnx, вхід, класів, ліцензія)
MODELS = {
    "rfdetr_nano": ("rfdetr", "onnx-community/rfdetr_nano-ONNX", "eae21cee0687a91bcf9fa071605c48d7705d2d91",
                    "9cbac6b11ce34a03034e4d5a24cfac5f18632fd6761d1311dd640232088d7fee", 384, 80,
                    "Apache-2.0 (Roboflow RF-DETR)"),
    "rfdetr_small": ("rfdetr", "onnx-community/rfdetr_small-ONNX", "63463b68b200177d1fea7015f11f3cebb0ba4eeb",
                     "121cc1476a7b69d865ca4bdc2bca59a3239020d227e4c3f35a811bef81aeb7f1", 512, 80,
                     "Apache-2.0 (Roboflow RF-DETR)"),
    "rfdetr_medium": ("rfdetr", "onnx-community/rfdetr_medium-ONNX", "8553cefdd984bbaeb9d9ca8743d6a6a1c3e29dce",
                      "768928acf337ac86d069c9d55a929e11e563c1e1d272a3ffc9366248d66b2654", 576, 80,
                      "Apache-2.0 (Roboflow RF-DETR)"),
    "dfine_m_obj365": ("dfine", "onnx-community/dfine_m_obj365-ONNX", "f78e69849ffb6dfacbc648b61a11b3af83a06204",
                       "2fb7d73e2df5be2b1032381d191d6d26d1bca44b23d3eb79af1cbd9e3b19356c", 640, 365,
                       "Apache-2.0 (D-FINE)"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Завантаження DETR ONNX у models/")
    parser.add_argument("--model", choices=list(MODELS), required=True, help="Яку модель завантажити")
    args = parser.parse_args()

    arch, repo, revision, sha256, imgsz, num_classes, license_name = MODELS[args.model]
    url = f"https://huggingface.co/{repo}/resolve/{revision}/onnx/model.onnx"
    out = Path(__file__).resolve().parent.parent / "models" / f"{args.model}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)

    part = out.with_suffix(".onnx.part")
    print(f"[INFO] Завантаження {url} ...")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, part.open("wb") as fh:  # noqa: S310 (фіксований https-URL)
            while chunk := resp.read(1 << 20):
                digest.update(chunk)
                fh.write(chunk)
        if digest.hexdigest() != sha256:
            raise SystemExit(f"[ERROR] SHA-256 не збігається: {digest.hexdigest()} (очікувався {sha256})")
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)

    meta = {
        "model_name": out.stem,
        "arch": arch,
        "source_weights": f"{repo}@{revision}",
        "license": license_name,
        "imgsz": imgsz,
        "precision": "fp32",
        "num_classes": num_classes,
    }
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {out} ({out.stat().st_size / 2**20:.2f} МБ) + {meta_path.name}")


if __name__ == "__main__":
    main()
