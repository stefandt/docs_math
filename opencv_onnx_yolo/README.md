# YOLO + OpenCV 5.1 ONNX Runtime (`ENGINE_ORT`) для WSL2 ARM64

Готовий проєкт для експорту, **INT8-квантизації** та запуску **YOLOv8n** у реальному часі через вашу кастомну збірку **OpenCV 5.1** із вбудованим **ONNX Runtime (`ENGINE_ORT`)** і трьома рушіями захоплення камери (`v4l2`, `ffmpeg`, `gstreamer`).

## Чому обрано `YOLOv8n`

* **Баланс швидкості й точності на ARM64 CPU:** ~3.2M параметрів (~12 МБ у FP32 ONNX і ~3–4 МБ після INT8-квантизації) — комфортно працює без GPU завдяки `NEON SGEMM/SGEMV` та `TBB` у вашому OpenCV 5.1.
* **Точний збіг із камерою `640×480`:** `letterbox` до `640×640` додає лише по `80 px` зверху й знизу без розмиття й інтерполяції.
* **Проста сумісність з OpenCV DNN та INT8:** один чистий вихідний тензор `(1, 84, 8400)` без вбудованого NMS усередині графа; NMS виконується на стороні Python/OpenCV (`cv2.dnn.NMSBoxes`, class-aware).
* За потреби можна експортувати легшу `yolo11n.pt` або точнішу `yolov8s.pt` тим самим скриптом (`--model yolo11n.pt`) — декодер підтримує їх без змін. *(Примітка: моделі Ultralytics поширюються під ліцензією AGPL-3.0.)*

## Структура проєкту

```text
yolo_opencv_onnx/
├── main.py                      # Запуск детекції (камера / файл / фото / RTSP)
├── config/coco80.names          # 80 класів COCO
├── models/                      # Сюди зберігаються *.onnx та *.meta.json
├── data/
│   ├── calib/                   # Кадри для калібрування статичної INT8-квантизації
│   └── samples/                 # Тестові фото/відео
├── src/
│   ├── capture.py               # 3 рушії (V4L2 MJPG, FFmpeg subprocess, GStreamer) + ThreadedCapture
│   ├── preprocess.py            # Точний letterbox (BGR->RGB, float32 /255, NCHW) + scale_boxes
│   ├── detector.py              # OpenCV 5.1 ENGINE_ORT / ENGINE_OPENCV + прямий onnxruntime
│   └── draw.py                  # Малювання боксів, міток і HUD
├── scripts/
│   ├── inspect_opencv_dnn.py    # Перевірка точних сигнатур ENGINE_ORT у вашому OpenCV 5.1
│   ├── export_yolo.py           # Експорт yolov8n/yolo11n -> статичний ONNX (opset 17)
│   ├── collect_calib.py         # Збір 50–100 кадрів із камери для INT8 PTQ
│   ├── quantize_onnx.py         # Static INT8 (QDQ/QOperator + захист голови), Dynamic INT8, FP16
│   └── benchmark.py             # Порівняння FP32 vs INT8 (МБ, ms, p95, FPS, CosSim/MAE)
└── tests/test_pipeline.py       # Юніт-тести препроцесингу, декодера, NMS і захисту голови
```

---

## Покроковий запуск (WSL2 `aarch64`)

### 0. Критичне правило: НЕ перезапишіть свій OpenCV 5.1!

Пакет `ultralytics` тягне за собою `opencv-python` із PyPI. Якщо встановити його прямо в `/home/stepandatsko/onnx-env`, він **перезапише вашу кастомну збірку OpenCV 5.1** (із `avdevice: YES` і `ONNX Runtime 1.25.1`).

Тому використовуйте **два роздільні середовища**:
* **`~/export-env`** — для експорту й квантизації (`ultralytics`, `onnx`, `onnxruntime`).
* **`/home/stepandatsko/onnx-env`** — чисте середовище для запуску OpenCV 5.1 (`ENGINE_ORT`).

### 1. Перевірте вашу збірку OpenCV 5.1

```bash
/home/stepandatsko/onnx-env/bin/python scripts/inspect_opencv_dnn.py
```

Скрипт покаже константи `ENGINE_ORT`, `ENGINE_OPENCV`, точні сигнатури `readNetFromONNX` / `readNet` та секції `Video I/O` / `ONNX Runtime`.

### 2. Створіть `export-env` і експортуйте `YOLOv8n` у ONNX

```bash
python3 -m venv ~/export-env
~/export-env/bin/pip install --upgrade pip
~/export-env/bin/pip install -r requirements-export.txt

# Експорт у статичний ONNX (1x3x640x640, opset 17)
~/export-env/bin/python scripts/export_yolo.py --model yolov8n.pt --imgsz 640 --opset 17
```

*(Якщо CPU недостатньо швидкий для `640×640`, можна експортувати швидшу версію `--imgsz 320 --output models/yolov8n_320.onnx` або `--model yolo11n.pt`.)*

### 3. Зберіть калібрувальні кадри для INT8-квантизації

Для якісної **статичної INT8-квантизації (PTQ)** потрібно 50–100 різноманітних реальних кадрів саме з вашої камери (різні ракурси, об'єкти, освітлення):

```bash
# Збір 80 кадрів із вебкамери у data/calib/ (MJPG 640x480 через V4L2)
/home/stepandatsko/onnx-env/bin/python scripts/collect_calib.py --source /dev/video0 --engine v4l2 --count 80 --interval 0.5
```

### 4. Виконайте квантизацію ONNX (`scripts/quantize_onnx.py`)

**Варіант A — Рекомендований: Static INT8 PTQ (`QDQ`, захист голови детекції)**
```bash
~/export-env/bin/python scripts/quantize_onnx.py \
  --input models/yolov8n.onnx \
  --output models/yolov8n_int8.onnx \
  --mode static \
  --format qdq \
  --weight-type qint8 \
  --activation-type quint8 \
  --calib-dir data/calib
```

> **Чому увімкнений захист голови (`--protect-head` за замовчуванням):** квантизація фінальних вузлів `DFL` / `Softmax` / `Sigmoid` / `Concat` у YOLOv8 різко погіршує точність боксів і впевненості. Скрипт автоматично рухається назад від виходу графа й зупиняється перед `Conv`, залишаючи важкий `backbone`/`neck` у INT8, а пост-обробку голови — у FP32. Якщо точність усе одно просяде, додайте `--exclude-final-convs`.
>
> **Про `quint8` vs `qint8` для активацій:** `weight=qint8` + `activation=quint8` працює стабільно практично на будь-якому ARM64/x86 CPU. Якщо ваш ARM64-процесор підтримує `DotProd` (ARMv8.2+), спробуйте `--activation-type qint8` і порівняйте швидкість у `benchmark.py`.

**Варіант B — Швидка Dynamic INT8 (без калібрувальних кадрів, для перевірки)**
```bash
~/export-env/bin/python scripts/quantize_onnx.py \
  --input models/yolov8n.onnx \
  --output models/yolov8n_int8_dyn.onnx \
  --mode dynamic
```

*(Увага: для згорткових мереж YOLO динамічна квантизація часто повільніша або менш ефективна, ніж статична PTQ.)*

**Варіант C — Лише зменшення розміру у 2× без втрати точності (`FP16`)**
```bash
~/export-env/bin/pip install onnxconverter-common
~/export-env/bin/python scripts/quantize_onnx.py --input models/yolov8n.onnx --mode fp16
```

**Діагностика вузлів, що виключаються:**
```bash
~/export-env/bin/python scripts/quantize_onnx.py --input models/yolov8n.onnx --list-nodes
```

### 5. Порівняйте FP32 та INT8 (`scripts/benchmark.py`)

```bash
/home/stepandatsko/onnx-env/bin/python scripts/benchmark.py \
  --models models/yolov8n.onnx models/yolov8n_int8.onnx \
  --image data/calib/calib_0000.jpg \
  --runtime opencv \
  --dnn-engine ort \
  --runs 30
```

Звертайте увагу на **CosSim** (близько `0.95–0.999` для здорової квантизації; якщо впав нижче `0.85` — спробуйте `--exclude-final-convs`, більше реальних кадрів у `data/calib` або `--calib-method entropy`).

### 6. Запустіть детекцію в реальному часі

```bash
# Основний рекомендований режим (V4L2 MJPG + OpenCV ENGINE_ORT + фоновий читач кадрів)
/home/stepandatsko/onnx-env/bin/python main.py \
  --model models/yolov8n_int8.onnx \
  --source /dev/video0 \
  --engine v4l2 \
  --dnn-engine ort \
  --threaded

# Резервний рушій FFmpeg (через subprocess, без колізії input_format)
/home/stepandatsko/onnx-env/bin/python main.py --model models/yolov8n.onnx --engine ffmpeg --dnn-engine ort --threaded

# Рушій GStreamer (конвеєр із appsink drop=true)
/home/stepandatsko/onnx-env/bin/python main.py --model models/yolov8n.onnx --engine gstreamer --dnn-engine ort

# Тест на одному фото без камери (headless)
/home/stepandatsko/onnx-env/bin/python main.py \
  --model models/yolov8n.onnx \
  --source data/calib/calib_0000.jpg \
  --headless \
  --save output_test.jpg

# Відеофайл або RTSP-потік (автоматично використовує нативний cv2.CAP_FFMPEG)
/home/stepandatsko/onnx-env/bin/python main.py --model models/yolov8n.onnx --source rtsp://USER:PASS@IP:554/stream
```

### 7. Запуск юніт-тестів

```bash
/home/stepandatsko/onnx-env/bin/python -m unittest discover -s tests -v
```

---

## Часті проблеми (WSL2 + OpenCV 5.1)

| Симптом | Причина | Рішення |
| :--- | :--- | :--- |
| Видно лише верхні ~10% кадру | Камера впала у важкий нестиснений `YUYV` через `usbipd-win` | Використовуйте `--engine v4l2` (вмикає `MJPG` до ширини/висоти/FPS) і перевірте лог `[V4L2] /dev/video0: MJPG 640x480 @ 30.0 FPS` |
| `ENGINE_OPENCV` падає на INT8-моделі | Legacy-парсер OpenCV не підтримує частину QDQ/INT8 операторів | Передавайте `--dnn-engine ort` (використовує вбудований ONNX Runtime 1.25.1) |
| Помилка сигнатури `readNetFromONNX` | Різний порядок аргументів у Python-біндінгах OpenCV 5.x | Запустіть `scripts/inspect_opencv_dnn.py` — `detector.py` автоматично перебирає 4 варіанти виклику |
| `libonnxruntime.so: cannot open shared object file` | Динамічний лінкер не бачить папку `lib` зі збірки ORT | Додайте: `export LD_LIBRARY_PATH=/home/stepandatsko/build-ort/3rdparty/onnxruntime/onnxruntime-linux-aarch64-1.25.1/lib:$LD_LIBRARY_PATH` |
| Затримка (лаг) 1–3 секунди на відео | Камера віддає 30 FPS, а інференс повільніший за 33 мс | Додайте прапорець `--threaded` (тримає лише останній кадр) або перейдіть на `--imgsz 320` + INT8 |
