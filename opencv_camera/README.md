# Camera app

Невеликий застосунок для перегляду відеопотоку з камери через OpenCV. Код поділено на конфігурацію, роботу з камерою, діагностику та CLI.

## Запуск

```bash
python -m pip install -e '.[dev]'
camera-app
```

OpenCV не входить в обов'язкові залежності: pip-пакет `opencv-python` перекрив би власну збірку OpenCV (наприклад, із GStreamer чи ONNX Runtime). Якщо OpenCV у системі немає, встановіть його разом із застосунком: `python -m pip install -e '.[dev,opencv]'`.

За замовчуванням використовується `/dev/video0` через V4L2, формат MJPG, роздільність `1280x720` і 30 FPS. Щоб завершити перегляд, натисніть `q` або закрийте вікно. Якщо драйвер замінив запитаний формат, роздільність чи FPS, застосунок виводить попередження; якщо камера перестала віддавати кадри, завершується з кодом 1.

Приклади:

```bash
camera-app --device 1 --width 640 --height 480 --fps 30
camera-app --backend any --fourcc YUYV
camera-app --flip h          # дзеркально по горизонталі; v — по вертикалі, both — поворот на 180°
camera-app --device 2 --ffmpeg-info
camera-app --info
python -m camera_app --help
```

З кореня репозиторію також можна запустити застосунок у сумісний спосіб:

```bash
python main.py
```

## Перевірка

```bash
pytest
ruff check .
```
