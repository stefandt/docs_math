# Camera app

Небольшое приложение для просмотра видеопотока с камеры через OpenCV. Код разделён на конфигурацию, работу с камерой, диагностику и CLI;
## Запуск

```bash
python -m pip install -e '.[dev]'
camera-app
```

По умолчанию используется `/dev/video0` через V4L2, формат MJPG, разрешение `1280x720` и 30 FPS. Для завершения просмотра нажмите `q`.

Примеры:

```bash
camera-app --device 1 --width 640 --height 480 --fps 30
camera-app --backend any --fourcc YUYV
camera-app --info
camera-app --ffmpeg-info
python -m camera_app --help
```

Из корня репозитория также можно использовать совместимый запуск:

```bash
python main.py
```

## Проверка

```bash
pytest
ruff check .
```
