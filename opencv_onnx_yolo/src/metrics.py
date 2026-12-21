"""Метрики порівняння двох наборів детекцій (еталон FP32 проти INT8/іншого рушія).

Чому не косинусна схожість «сирого» виходу: у тензорі (1, 4+C, N) перші 4 канали — координати
боксів у пікселях (0..640), решта — оцінки класів (0..1). Норма вектора визначається майже
повністю координатами, тому CosSim ≈ 0.99 може приховувати втрату всіх класів. Тут порівнюємо
саме те, що бачить користувач, — детекції.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from .detectors import Detection


def iou_xyxy(a: Detection, b: Detection) -> float:
    """IoU двох боксів. a, b: Detection з x1<x2, y1<y2 у пікселях. Результат у [0, 1]."""
    iw = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    ih = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = iw * ih
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class AgreementStats:
    """Накопичувані підсумки порівняння. Усі лічильники — невід'ємні цілі."""

    n_ref: int = 0        # детекцій в еталоні
    n_cur: int = 0        # детекцій у досліджуваній моделі
    n_match: int = 0      # пар (той самий клас, IoU >= iou_thr)
    sum_iou: float = 0.0  # сума IoU по парах
    sum_dscore: float = 0.0  # сума |score_ref - score_cur| по парах

    def add(self, ref: Sequence[Detection], cur: Sequence[Detection], iou_thr: float = 0.5) -> None:
        self.n_ref += len(ref)
        self.n_cur += len(cur)
        used: set[int] = set()
        for r in sorted(ref, key=lambda d: -d.score):
            best, best_iou = -1, iou_thr
            for j, c in enumerate(cur):
                if j in used or c.class_id != r.class_id:
                    continue
                v = iou_xyxy(r, c)
                if v >= best_iou:
                    best, best_iou = j, v
            if best >= 0:
                used.add(best)
                self.n_match += 1
                self.sum_iou += best_iou
                self.sum_dscore += abs(r.score - cur[best].score)

    @property
    def recall(self) -> float:
        """Частка еталонних детекцій, знайдених у cur. Діапазон [0, 1]; 1.0 для порожнього еталона."""
        return self.n_match / self.n_ref if self.n_ref else 1.0

    @property
    def precision(self) -> float:
        """Частка детекцій cur, що мають пару в еталоні. Діапазон [0, 1]."""
        return self.n_match / self.n_cur if self.n_cur else 1.0

    @property
    def mean_iou(self) -> float:
        return self.sum_iou / self.n_match if self.n_match else 0.0

    @property
    def mean_dscore(self) -> float:
        return self.sum_dscore / self.n_match if self.n_match else 0.0


def split_raw_diff(ref: np.ndarray, cur: np.ndarray) -> dict:
    """Окремі похибки «сирого» виходу (1, 4+C, N): боксів (px) і оцінок класів (0..1)."""
    r = np.asarray(ref, dtype=np.float64).reshape(ref.shape[-2], ref.shape[-1])
    c = np.asarray(cur, dtype=np.float64).reshape(cur.shape[-2], cur.shape[-1])
    # Бокси порівнюємо лише там, де еталон впевнений (max-score > 0.25): решта — шум фону
    conf = r[4:].max(axis=0) > 0.25
    box_err = float(np.abs(r[:4, conf] - c[:4, conf]).mean()) if conf.any() else 0.0
    cls_err = float(np.abs(r[4:] - c[4:]).max())
    return {"box_mae_px": box_err, "cls_max_abs": cls_err}
