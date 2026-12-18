from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.capture import create_capture


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Збір різноманітних кадрів для калібрування статичної INT8-квантизації YOLO"
    )
    parser.add_argument("--source", default="/dev/video0", help="Камера (/dev/video0) або відеофайл")
    parser.add_argument("--engine", choices=["v4l2", "ffmpeg", "gstreamer"], default="v4l2")
    parser.add_argument("--output-dir", default="data/calib", help="Папка для збереження кадрів")
    parser.add_argument("--count", type=int, default=80, help="Кількість кадрів для збереження")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.5,
        help="Мінімальна пауза між збереженнями (секунд, для живої камери)",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--headless", action="store_true", help="Без вікна; зберігає автоматично кожні --interval с")
    parser.add_argument("--auto", action="store_true", help="У вікні теж зберігати автоматично (за замовчуванням лише SPACE)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = create_capture(
        source=args.source,
        engine=args.engine,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )

    is_video_file = not args.source.startswith("/dev/video") and Path(args.source).is_file()
    save_stride = 1
    if is_video_file and hasattr(cap, "cap"):
        total = int(cap.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > args.count > 0:
            save_stride = max(1, total // args.count)
            print(f"[INFO] У відео ~{total} кадрів -> беремо кожен {save_stride}-й.")

    window_title = "Calibration Capture (SPACE=save, q=quit)"
    show_window = not args.headless
    if show_window:
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)

    saved = 0
    seen = 0
    last_save = 0.0

    print(
        f"[INFO] Збираємо {args.count} кадрів у {out_dir}. "
        "Змінюйте ракурс, освітлення та об'єкти. Краще змішати з COCO128: scripts/fetch_calib_coco128.py"
    )

    try:
        while saved < args.count:
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"[INFO] Потік завершено. Збережено {saved} кадрів.")
                break

            seen += 1
            now = time.monotonic()
            should_save = False

            if is_video_file:
                if (seen - 1) % save_stride == 0:
                    should_save = True
            elif args.headless:
                if now - last_save >= args.interval:
                    should_save = True

            if show_window:
                preview = frame.copy()
                cv2.putText(
                    preview,
                    f"Saved: {saved}/{args.count} (SPACE=capture, q=quit)",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow(window_title, preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    should_save = True
                elif args.auto and not is_video_file and args.interval > 0 and now - last_save >= args.interval:
                    should_save = True

            if should_save:
                out_file = out_dir / f"calib_{saved:04d}.jpg"
                cv2.imwrite(str(out_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
                last_save = now
                print(f"[{saved:03d}/{args.count:03d}] {out_file}")
    except KeyboardInterrupt:
        print("\n[INFO] Зупинено користувачем.")
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()

    print(f"[DONE] Збережено {saved} кадрів у {out_dir}")


if __name__ == "__main__":
    main()
