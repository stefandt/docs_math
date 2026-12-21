from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.capture import create_capture
from src.detectors import create_detector, load_class_names
from src.draw import draw_detections, draw_hud
from src.recorder import DeferredVideoWriter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO / DETR ONNX інференс у реальному часі через OpenCV cv2.dnn (камера / відео / фото / RTSP)"
    )
    parser.add_argument("--model", default="models/yolo26m.onnx", help="Шлях до .onnx моделі")
    parser.add_argument(
        "--source",
        default="/dev/video0",
        help="Камера (/dev/video0), відеофайл (.mp4), зображення (.jpg) або RTSP-потік",
    )
    parser.add_argument(
        "--engine",
        choices=["v4l2", "ffmpeg", "gstreamer"],
        default="v4l2",
        help="Рушій захоплення для локальної камери /dev/video*",
    )
    parser.add_argument("--width", type=int, default=640, help="Ширина кадру камери")
    parser.add_argument("--height", type=int, default=480, help="Висота кадру камери")
    parser.add_argument("--fps", type=int, default=30, help="Бажаний FPS камери")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Розмір входу YOLO. Зазвичай не потрібен: береться зі статичної форми моделі; "
        "якщо задано і не збігається — помилка",
    )
    parser.add_argument(
        "--runtime",
        choices=["opencv", "onnxruntime"],
        default="opencv",
        help="opencv (cv2.dnn) або прямий пакет onnxruntime (для порівняння)",
    )
    parser.add_argument(
        "--dnn-engine",
        choices=["auto", "ort", "opencv"],
        default="auto",
        help="Рушій cv2.dnn: auto (=ENGINE_OPENCV у 5.1), opencv, ort (лише якщо OpenCV зібрано з "
        "-DWITH_ONNXRUNTIME=ON, інакше буде помилка). Ігнорується для --runtime onnxruntime",
    )
    parser.add_argument("--threads", type=int, default=0, help="Кількість CPU-потоків (0 = за замовчуванням рушія)")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Пристрій для --runtime onnxruntime: cpu або cuda (GPU NVIDIA, потрібен onnxruntime-gpu)",
    )
    parser.add_argument(
        "--pixel-format",
        default="mjpg",
        help="Формат камери: mjpg (за замовчуванням; потрібен у WSL2+usbipd), yuyv/raw або none",
    )
    parser.add_argument(
        "--flip",
        choices=["none", "h", "v", "both"],
        default="none",
        help="Віддзеркалити кадр до інференсу: h — по горизонталі (якщо камера дає дзеркальне зображення), "
        "v — по вертикалі, both — поворот на 180°",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Поріг впевненості")
    parser.add_argument("--iou", type=float, default=0.45, help="Поріг IoU для NMS (DETR його не використовує)")
    parser.add_argument("--classes", default="config/coco80.names", help="Файл із назвами класів")
    parser.add_argument(
        "--threaded",
        action="store_true",
        help="Фонове читання останнього кадру (прибирає лаг при повільному інференсі)",
    )
    parser.add_argument("--headless", action="store_true", help="Не відкривати вікно cv2.imshow")
    parser.add_argument("--max-frames", type=int, default=0, help="Зупинитися після N кадрів (0 = без ліміту)")
    parser.add_argument("--save", default=None, help="Зберегти ОСТАННІЙ оброблений кадр (зручно для --source фото)")
    parser.add_argument("--warmup", type=int, default=2, help="Прогрівальні інференси до вимірювань (не рахуються)")
    parser.add_argument("--record", default=None, help="Записати відео з боксами (напр. output.mp4)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    class_names = load_class_names(args.classes)
    try:
        detector = create_detector(
            model_path=args.model,
            runtime=args.runtime,
            dnn_engine=args.dnn_engine,
            imgsz=args.imgsz,
            conf_thres=args.conf,
            iou_thres=args.iou,
            class_names=class_names,
            threads=args.threads,
            device=args.device,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"[ERROR] {exc}") from None
    print(
        f"[Model] {args.model} | imgsz={detector.imgsz} | "
        f"runtime={detector.runtime_name} | {detector.backend_desc}"
    )

    try:
        cap = create_capture(
            source=args.source,
            engine=args.engine,
            width=args.width,
            height=args.height,
            fps=args.fps,
            threaded=args.threaded,
            pixel_format=args.pixel_format,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc

    writer: Optional[DeferredVideoWriter] = None
    window_title = f"{detector.model_path.stem} ({cap.name} | {detector.runtime_name})"
    show_window = not args.headless

    if show_window:
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    flip_code = {"none": None, "h": 1, "v": 0, "both": -1}[args.flip]
    infer_times: list[float] = []
    t_start: Optional[float] = None
    prev_t = time.perf_counter()
    fps_smooth = 0.0
    frame_idx = 0
    last_frame = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if frame_idx == 0:
                    print("[ERROR] Не вдалося прочитати жодного кадру з джерела.")
                else:
                    print(f"[INFO] Потік завершено після {frame_idx} кадрів.")
                break

            if flip_code is not None:
                # До інференсу: бокси, показ, --save і --record узгоджені з розвернутим кадром
                frame = cv2.flip(frame, flip_code)

            if frame_idx == 0:
                for _ in range(max(0, args.warmup)):
                    detector.infer(frame)  # прогрів: перший виклик у ORT/OpenCV значно повільніший
                t_start = time.perf_counter()
                prev_t = t_start

            detections, infer_ms = detector.infer(frame)
            infer_times.append(infer_ms)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_t, 1e-6)
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)
            prev_t = now

            draw_detections(frame, detections)
            draw_hud(
                frame,
                capture_name=cap.name,
                detector_label=detector.backend_desc,
                infer_ms=infer_ms,
                fps=fps_smooth,
                num_det=len(detections),
            )

            last_frame = frame
            frame_idx += 1

            if args.record:
                if writer is None:
                    # Файл: FPS із контейнера. Живе джерело: FPS вимірюється за першими кадрами
                    # наскрізно (захоплення + інференс + показ), інакше відео програється надто швидко.
                    fixed_fps = None
                    if not cap.is_live and hasattr(cap, "cap"):
                        fixed_fps = cap.cap.get(cv2.CAP_PROP_FPS) or float(args.fps)
                    writer = DeferredVideoWriter(args.record, fixed_fps=fixed_fps)
                writer.write(frame)

            if args.headless:
                top_str = ", ".join(f"{d.class_name}:{d.score:.2f}" for d in detections[:5])
                print(
                    f"[Frame {frame_idx:04d}] infer={infer_ms:.1f}ms | fps={fps_smooth:.1f} | "
                    f"det={len(detections)}" + (f" ({top_str})" if top_str else "")
                )

            if show_window:
                cv2.imshow(window_title, frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\n[INFO] Зупинено користувачем (Ctrl+C).")
    finally:
        if infer_times:
            arr = np.asarray(infer_times)
            total = max(time.perf_counter() - (t_start or time.perf_counter()), 1e-9)
            print(
                f"[Summary] кадрів={len(arr)} | infer mean={arr.mean():.1f} мс, "
                f"p50={np.percentile(arr, 50):.1f}, p95={np.percentile(arr, 95):.1f} | "
                f"наскрізний FPS={len(arr) / total:.1f}"
            )
        if args.save and last_frame is not None:
            out_path = Path(args.save)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), last_frame)
            print(f"[INFO] Збережено кадр: {out_path}")
        if writer is not None:
            writer.release()
            print(f"[INFO] Збережено відео: {args.record} ({writer.fps or 0:.1f} FPS)")
        cap.release()
        if show_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
