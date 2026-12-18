"""Compatibility entry point; use ``python -m camera_app`` for new code."""

from src.camera_app.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
