# YOLO + OpenCV 5.1 ONNX Runtime (`ENGINE_ORT`) для WSL2 ARM64

Готовий проєкт для експорту, **INT8-квантизації** та запуску **YOLOv8n** у реальному часі через кастомну збірку **OpenCV 5.1** із вбудованим **ONNX Runtime (`ENGINE_ORT`)** і трьома рушіями захоплення камери (`v4l2`, `ffmpeg`, `gstreamer`).

***

## Збірка OpenCV 5.1 із сирців (WSL2 ARM64, ONNX Runtime)

### Способи встановлення

| Спосіб | Що отримуєте | Обмеження | Коли брати |
| :----- | :----------- | :-------- | :--------- |
| `pip install opencv-python` | готовий модуль Python | без CUDA; GStreamer зазвичай вимкнений; немає C++ заголовків | швидкий прототип |
| `apt install libopencv-dev` | C++ пакети дистрибутива | версія дистрибутива, часто 4.x | не потрібні нові можливості |
| **збірка з сирців** | потрібна версія та набір бекендів |  | **GStreamer, ONNX Runtime, CUDA** |

> Не змішуйте власну збірку з пакетом `opencv-python` в одному середовищі: пакет із PyPI може перекрити вашу кастомну бібліотеку.

### 1\. Залежності

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git pkg-config \
  libjpeg-dev libpng-dev libtiff-dev libwebp-dev libopenjp2-7-dev \
  ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
  libavdevice-dev libv4l-dev v4l-utils \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-tools gstreamer1.0-libav gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
  libgtk-3-dev libtbb-dev libeigen3-dev \
  python3-dev python3-numpy python3-venv
```

### 2\. Сирці

Версії `opencv` та `opencv_contrib` повинні мати однаковий тег (`5.1.0`):

```bash
cd ~
git clone --depth 1 --branch 5.1.0 [https://github.com/opencv/opencv.git](https://github.com/opencv/opencv.git) opencv-5.1
git clone --depth 1 --branch 5.1.0 [https://github.com/opencv/opencv_contrib.git](https://github.com/opencv/opencv_contrib.git) opencv_contrib-5.1
ls opencv_contrib-5.1/modules | head   # список не має бути порожнім
```

### 3\. Конфігурація\, компіляція та встановлення

```bash
cmake -S opencv-5.1 -B build-ort -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DOPENCV_EXTRA_MODULES_PATH=$HOME/opencv_contrib-5.1/modules \
  -DWITH_FFMPEG=ON -DOPENCV_FFMPEG_ENABLE_LIBAVDEVICE=ON \
  -DWITH_GSTREAMER=ON -DWITH_V4L=ON -DWITH_GTK=ON \
  -DWITH_TBB=ON -DWITH_EIGEN=ON \
  -DWITH_ONNXRUNTIME=ON \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF 2>&1 | tee cmake.log
```

У кінці `cmake.log` має бути рядок `Generating done`. Лише після цього запускайте збірку та встановлення:

```bash
cmake --build build-ort            # якщо бракує пам'яті або процес отримує Killed: додайте -j4 або -j2
sudo cmake --install build-ort
sudo ldconfig
```

| Прапорець CMake | Навіщо |
| :-------------- | :----- |
| `OPENCV_EXTRA_MODULES_PATH` | додаткові модулі з `opencv_contrib` |
| `WITH_FFMPEG` | файли, RTSP, HTTP, UDP |
| `OPENCV_FFMPEG_ENABLE_LIBAVDEVICE` | захоплення пристроїв через FFmpeg (для файлів і RTSP не потрібен) |
| `WITH_GSTREAMER` | конвеєри GStreamer |
| `WITH_V4L` | камери Linux напряму (`CAP_V4L2`) |
| `WITH_GTK` | вікна `cv2.imshow` |
| `WITH_TBB` / `WITH_EIGEN` | багатопотоковість та оптимізовані обчислення |
| `WITH_ONNXRUNTIME` | рушій `ENGINE_ORT` у OpenCV DNN (для самого відео не потрібен) |

`BUILD_LIST` не задавайте — він обмежує набір модулів. Після видалення каталогу `build-ort` передавайте всі прапорці повторно.

### 4\. Перевірка збірки

```bash
cd /tmp
python3 -c "import cv2; print(cv2.__version__, cv2.__file__)"
python3 -c "import cv2; print(cv2.getBuildInformation())" \
  | grep -A10 -E "Video I/O|GUI|ONNX Runtime"
ls /usr/local/include/opencv5/opencv2/videoio.hpp
```

Якщо під час запуску Python з'явиться `libonnxruntime.so: cannot open shared object file`, додайте шлях до `lib` зі збірки ORT:

```bash
export LD_LIBRARY_PATH=/home/stepandatsko/build-ort/3rdparty/onnxruntime/onnxruntime-linux-aarch64-1.25.1/lib:$LD_LIBRARY_PATH
```

### 5\. Інші пристрої \(довідково\)

* **Raspberry Pi (64 біт):** ті самі кроки, компілюйте з `-j2`. Для CSI-камери додайте пакет `gstreamer1.0-libcamera`.
* **Jetson:** для CUDA-рушія OpenCV додайте `-DWITH_CUDA=ON -DWITH_CUDNN=ON -DOPENCV_DNN_CUDA=ON` (потрібні CUDA, cuDNN і `opencv_contrib`; конфігурація для OpenCV 5.1 на Jetson тут окремо не перевірялася).

***

## Варіанти захоплення відеопотоку, прокидання камери у WSL2 та вибір MJPEG

### Механізми отримання даних (`cv::VideoCapture`)

| Механізм | Джерела | Можливості | Обмеження |
| :------- | :------ | :--------- | :-------- |
| `CAP_V4L2` | USB-камери в Linux | прямий доступ до драйвера; формат, розмір, FPS, експозиція; сирі кадри; `waitAny` для кількох камер | лише Linux; не для мережі |
| `CAP_FFMPEG` | файли, RTSP, HTTP, RTMP, UDP; пристрої з `avdevice` | багато кодеків і протоколів; тайм-аути; апаратне декодування там, де його підтримує FFmpeg | менше контролю над конвеєром і буферами |
| `CAP_GSTREAMER` | будь-яке, для чого є елемент: CSI, RTSP, файли | довільний конвеєр; апаратні елементи платформи; керування чергою | складніше налагоджувати; залежить від плагінів |
| Послідовність зображень | `img_%04d.png` | відтворюваність для тестів | не є живим потоком |
| SDK виробника, `CAP_ARAVIS` | промислові камери GigE/USB3 Vision | тригер, синхронізація, апаратні параметри | потрібен окремий SDK або бібліотека |
| DeepStream (NVIDIA) | потоки на Jetson та dGPU | декодування, інференс і трекінг на GPU без зайвих копій | не є `VideoCapture`; лише NVIDIA |

* **V4L2 (USB-камера в Linux):** схема роботи `камера → драйвер → черга буферів mmap → декодування MJPEG або перетворення YUYV → cv::Mat (BGR)`. Формат `MJPG` потрібно виставляти **до** ширини, висоти та FPS, а фактично прийняті значення перевіряти через `cap.get()`. Метод `grab()` забирає буфер, `retrieve()` декодує його, `read()` виконує обидві дії.

    ```cpp
    cv::VideoCapture cap(0, cv::CAP_V4L2);
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, 30);
    ```
* **FFmpeg (файли та мережеві потоки):** параметри передаються через змінну середовища до відкриття `VideoCapture`:

    ```bash
    # RTSP через TCP: менше пошкоджених кадрів, можлива трохи більша затримка
    export OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"
    ```

    > Ключ `input_format` у `OPENCV_FFMPEG_CAPTURE_OPTIONS` OpenCV трактує як назву демуксера, а не як формат пікселів камери — тому `input_format;mjpeg` для `/dev/video0` не працює.
* **GStreamer (конвеєри):** для живих джерел `drop=true max-buffers=1 sync=false` залишає лише найсвіжіший кадр (для файлів `drop=true` не ставити):
    * *RTSP (H.264, програмний декодер):* `rtspsrc location=rtsp://host:554/stream latency=100 ! decodebin ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false`
    * *RTSP на Jetson (апаратний H.264):* `rtspsrc location=rtsp://host:554/stream latency=100 ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false`
    * *CSI на Jetson:* `nvarguscamerasrc ! video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false`
    * *CSI на Raspberry Pi:* `libcamerasrc ! video/x-raw,width=640,height=480,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false` *(CSI-сенсор віддає сирі дані Bayer, тому дебаєризацію виконують ISP і `libcamera` / Argus.)*

**Що обирати під задачу:**

| Задача | Рекомендація |
| :----- | :----------- |
| USB-камера в Linux | `CAP_V4L2`, `MJPG` для великих кадрів або через `usbipd` |
| Файл або IP-камера (простий код) | `CAP_FFMPEG` |
| CSI-камера | GStreamer: `nvarguscamerasrc` або `libcamerasrc` |
| RTSP на Jetson | GStreamer з `nvv4l2decoder` |
| Багато потоків і YOLO на NVIDIA | DeepStream |
| Камера ноутбука у WSL2 (без `vhci_hcd`) | локальний мережевий потік із Windows (`HTTP MJPEG` / `UDP MPEG-TS`) |

***

### Як прокидати камеру у WSL2 (`usbipd`)

1. **У Windows PowerShell** переглядаємо список USB-пристроїв (`usbipd list`) і підключаємо камеру за її `BUSID` (`1-2`) до WSL2:

    ```powershell
    usbipd attach --wsl --busid 1-2
    ```
2. **У WSL2** перевіряємо, що з'явився пристрій `/dev/video0`, та дивимося всі підтримувані формати, роздільності й частоти кадрів:

    ```bash
    v4l2-ctl -d /dev/video0 --list-formats-ext
    ```
3. **За потреби перевіряємо захоплення сирих `MJPG`-кадрів без OpenCV** (корисно, якщо приходять `corrupted data` або неповні кадри):

    ```bash
    v4l2-ctl -d /dev/video0 \
      --set-fmt-video=width=640,height=480,pixelformat=MJPG
    timeout 15 v4l2-ctl -d /dev/video0 --stream-mmap \
      --stream-count=30 --stream-to=/tmp/test.mjpg
    ls -l /tmp/test.mjpg
    ```

> **Особливість WSL2 + `usbipd` (`vhci_hcd`):** під час активного ізохронного відеопотоку з `/dev/video0` віртуальний USB-драйвер `vhci_hcd` може засипати `dmesg` повідомленнями `vhci_get_frame_number: ... callbacks suppressed` / `usb usb1: Not yet implemented` (сотні разів на секунду). Щоб повністю уникнути `usbipd`/`vhci_hcd` під час тривалої розробки, камеру від'єднують у PowerShell (`usbipd detach --busid 1-2`) і транслюють із Windows по мережі через `FFmpeg` (DirectShow):
>
> ```powershell
> ffmpeg -list_devices true -f dshow -i dummy
> ffmpeg -f dshow -video_size 640x480 -framerate 30 `
>   -i video="CAMERA NAME" -c:v mjpeg -q:v 5 `
>   -f mpjpeg -listen 1 [http://0.0.0.0:8090/video](http://0.0.0.0:8090/video)
> ```
>
> У WSL2 такий потік відкривається через `CAP_FFMPEG` за адресою `http://IP_WINDOWS:8090/video` (IP хоста Windows повертає `ip route show default`). Оскільки потік не має пароля, не відкривайте порт у публічних мережах.

***

### Чому режим `MJPEG` (пропускна здатність USB)

Для **нестисненого** відеопотоку швидкість передачі даних $R$ (байт/с) та максимальна теоретична частота кадрів $f\_{\\max}$ на шині визначаються формулами:

$$R = W \\cdot H \\cdot b \\cdot f, \\qquad f\_{\\max} = \\frac{U}{W \\cdot H \\cdot b}$$

де $W, H$ — ширина та висота кадру (пікселі), $b$ — байтів на піксель (`YUYV`: $b = 2$, `BGR`: $b = 3$), $f$ — частота кадрів (1/с), а $U = 24{,}576 \\times 10^6$ байт/с (\~`196,6 Мбіт/с`) — максимальна доступна смуга ізохронної кінцевої точки **USB 2.0 High Speed**.

| Режим `YUYV` ($b = 2$) | $R$ при `30 FPS`, МБ/с | $R$ при `30 FPS`, Мбіт/с | Теоретичне $f\_{\\max}$ на USB 2.0 |
| :------------------- | :------------------: | :--------------------: | :------------------------------: |
| `640×480` | `18,4` | `147` | `40,0 FPS` |
| `1280×720` | `55,3` | `442` | `13,3 FPS` |
| `1920×1080` | `124,4` | `995` | `5,9 FPS` |

**Чому обрано саме `MJPEG` (`MJPG`), а не `YUYV`:**

1. На роздільностях `1280×720` і `1920×1080` нестиснений `YUYV` при `30 FPS` фізично перевищує межу ізохронної передачі USB 2.0 (`24,6 МБ/с`).
2. Навіть у режимі **`640×480`** (де `YUYV` теоретично вкладається у смугу USB 2.0: `18,4 МБ/с` проти `24,6 МБ/с`), при прокиданні через віртуалізований TCP/IP-стек **`usbipd-win` + `vhci_hcd`** цей потік дає втрату пакетів, помилки `corrupted data` і проблему, коли на екрані видно лише верхні \~10-60% кадру.
3. **`MJPEG`** стискає кожен кадр апаратно в самій камері ще до передачі по USB, різко зменшуючи трафік ціною невеликого декодування JPEG на CPU — саме це дозволило стабільно отримати **`[V4L2] /dev/video0: MJPG 640x480 @ 30.0 FPS`**.

**Вплив черги й багатопотоковості (`--threaded`):** якщо отримання кадру займає $T\_c$, обробка/інференс — $T\_p$, а в черзі накопичується $n$ буферів, то однопотокова і двопотокова частоти та затримка черги оцінюються як:

$$f \_1 \\approx \\min!\\left(f,\\ \\frac{1}{T\_c + T\_p}\\right), \\qquad f\_2 \\approx \\min!\\left(f,\\ \\frac{1}{\\max(T\_c, T\_p)}\\right), \\qquad L\_q \\approx (n - 1),T\_p$$

Оскільки поточний інференс `yolov8n_int8.onnx` (`~76 мс`) повільніший за інтервал камери (`33,3 мс` при `30 FPS`), прапорець **`--threaded`** обов'язковий: фоновий потік вичитує кадри й зберігає лише останній, не даючи черзі `L_q` розростися до 1–3 секунд.

***

## Чому обрано `YOLOv8n`

* **Баланс швидкості й точності на ARM64 CPU:** \~3.2M параметрів (\~12 МБ у FP32 ONNX і \~3–4 МБ після INT8-квантизації) — комфортно працює без GPU завдяки `NEON SGEMM/SGEMV` та `TBB` у вашому OpenCV 5.1.
* **Точний збіг із камерою `640×480`:** `letterbox` до `640×640` додає лише по `80 px` зверху й знизу без розмиття й інтерполяції.
* **Проста сумісність з OpenCV DNN та INT8:** один чистий вихідний тензор `(1, 84, 8400)` без вбудованого NMS усередині графа; NMS виконується на стороні Python/OpenCV (`cv2.dnn.NMSBoxes`, class-aware).
* За потреби можна експортувати легшу `yolo11n.pt` або точнішу `yolov8s.pt` тим самим скриптом (`--model yolo11n.pt`) — декодер підтримує їх без змін. *(Примітка: моделі Ultralytics поширюються під ліцензією AGPL-3.0.)*
    [models](https://huggingface.co/Ultralytics/YOLOv8)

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

***

## Покроковий запуск (WSL2 `aarch64`)

### 0\. Критичне правило: НЕ перезапишіть свій OpenCV 5\.1\!

Пакет `ultralytics` тягне за собою `opencv-python` із PyPI. Якщо встановити його прямо в `/home/stepandatsko/onnx-env`, він **перезапише вашу кастомну збірку OpenCV 5.1** (із `avdevice: YES` і `ONNX Runtime 1.25.1`).

Тому використовуйте **два роздільні середовища**:

* **`~/export-env`** — для експорту й квантизації (`ultralytics`, `onnx`, `onnxruntime`).
* **`/home/stepandatsko/onnx-env`** — чисте середовище для запуску OpenCV 5.1 (`ENGINE_ORT`).

### 1\. Перевірте вашу збірку OpenCV 5\.1

```bash
/home/stepandatsko/onnx-env/bin/python scripts/inspect_opencv_dnn.py
```

Скрипт покаже константи `ENGINE_ORT`, `ENGINE_OPENCV`, точні сигнатури `readNetFromONNX` / `readNet` та секції `Video I/O` / `ONNX Runtime`.

### 2\. Створіть `export-env` і експортуйте `YOLOv8n` у ONNX

```bash
python3 -m venv ~/export-env
~/export-env/bin/pip install --upgrade pip
~/export-env/bin/pip install -r requirements-export.txt

# Експорт у статичний ONNX (1x3x640x640, opset 17)
~/export-env/bin/python scripts/export_yolo.py --model yolov8n.pt --imgsz 640 --opset 17
```

*(Якщо CPU недостатньо швидкий для `640×640`, можна експортувати швидшу версію `--imgsz 320 --output models/yolov8n_320.onnx` або `--model yolo11n.pt`.)*

### 3\. Зберіть калібрувальні кадри для INT8\-квантизації

Для якісної **статичної INT8-квантизації (PTQ)** потрібно 50–100 різноманітних реальних кадрів саме з вашої камери (різні ракурси, об'єкти, освітлення):

```bash
# Збір 80 кадрів із вебкамери у data/calib/ (MJPG 640x480 через V4L2)
/home/stepandatsko/onnx-env/bin/python scripts/collect_calib.py --source /dev/video0 --engine v4l2 --count 80 --interval 0.5
```

### 4\. Виконайте квантизацію ONNX \(`scripts/quantize_onnx.py`)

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

### 5\. Порівняйте FP32 та INT8 \(`scripts/benchmark.py`)

```bash
/home/stepandatsko/onnx-env/bin/python scripts/benchmark.py \
  --models models/yolov8n.onnx models/yolov8n_int8.onnx \
  --image data/calib/calib_0000.jpg \
  --runtime opencv \
  --dnn-engine ort \
  --runs 30
```

Звертайте увагу на **CosSim** (близько `0.95–0.999` для здорової квантизації; якщо впав нижче `0.85` — спробуйте `--exclude-final-convs`, більше реальних кадрів у `data/calib` або `--calib-method entropy`).

### 6\. Запустіть детекцію в реальному часі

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

### 7\. Запуск юніт\-тестів

```bash
/home/stepandatsko/onnx-env/bin/python -m unittest discover -s tests -v
```

***

## Результати інференсу та характеристики процесора

### Тестовий стенд

* **Процесор / SoC:** Qualcomm **Snapdragon (TM) 8cx Gen 2 @ 3.15 GHz** (`SC8180XP`, `aarch64`)
* **ОС / ядро WSL2:** `Linux NB1042 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC Mon Oct 26 23:55:39 UTC 2026 aarch64 GNU/Linux`
* **Стек інференсу:** OpenCV 5.1 (`readNetFromONNX(path, ENGINE_ORT)`) + вбудований ONNX Runtime (`CPUExecutionProvider`, `NEON`; попередження ORT про відсутній `/sys/class/drm/card0/device/vendor` у WSL2 не впливає на роботу CPU)
* **Параметри прогону:** `data/calib/calib_0000.jpg`, `--runtime opencv --dnn-engine ort --runs 30`, вхід `640×640` (**\~8.7 GFLOPs** / **\~4.35 GMACs** на 1 прямий прохід)
* **Дата заміру:** 17 грудня 2026 *(під час заміру у WSL2 паралельно фіксувалося фонове навантаження від процесів `systemd --user` та `systemd-resolved`, тож після чистого перезапуску `Mean` і особливо `P95` можуть знизитися).*

### Отримані часи інференсу (`YOLOv8n`, `640×640`)

| Метрика (1 прохід) | `yolov8n.onnx` (`FP32`) | `yolov8n_int8.onnx` (`INT8`) | Порівняння |
| :----------------- | :-----------------: | :----------------------: | :--------: |
| **Розмір файлу** | `12.26 МБ` | `3.51 МБ` | **3.49× менше** (`-71.4%`) |
| **Середній час (`Mean`)** | `309.63 мс` | `76.03 мс` | **4.07× швидше** |
| **Медіана (`P50`)** | `296.93 мс` | `71.90 мс` | **4.13× швидше** |
| **95-й перцентиль (`P95`)** | `413.92 мс` | `106.03 мс` | **3.90× швидше** |
| **Швидкість (`FPS`)** | `3.2 FPS` | `13.2 FPS` | **4.12× вище** |
| **Кількість детекцій (`Det`)** | `1` | `1` | збігається |
| **`CosSim` / `MAE`** | `ref` | `0.9997` / `0.16942` | висока схожість |
| **Ефективна пропускна здатність** | `28.1 GFLOPS` | `114.4 GOPS` | — |
| **Частка від піку CPU (8 ядер / 4× A76)** | `10.8%` / `13.9%` | `11.0%` / `14.2%` | — |
| **Теоретичний мінімум (8 ядер / 4× A76)** | `33.6 мс` / `43.2 мс` | `8.4 мс` / `10.8 мс` | ідеальний `100%` пік |

> **Примітка про `MAE = 0.16942` при `CosSim = 0.9997`:** у вихідному тензорі `(1, 84, 8400)` перші `4` канали — це піксельні координати (`cx, cy, w, h` у діапазоні `0..640`), тому навіть зсув бокса на 1–2 пікселі збільшує загальний `MAE`, майже не впливаючи на `CosSim`.

***

### Теоретична пікова продуктивність `Snapdragon 8cx Gen 2` (`SC8180XP`)

Частота **`3.15 GHz`** у назві процесора належить **лише 4 великим ядрам `Kryo 495 Gold`**, а 4 малі ядра `Silver` працюють на частоті до `1.80 GHz`.

| Обчислювальний блок | FP32 | FP16 | INT8 (OPS / TOPS) | FP64 | Доступність |
| :------------------ | :---: | :---: | :---------------: | :---: | :---------- |
| **CPU `Kryo 495 Gold` (4× `Cortex-A76` @ 3.15 GHz)** | `201.6 GFLOPS` | `403.2 GFLOPS` | `806.4 GOPS` | `100.8 GFLOPS` | скрізь (включно з WSL2) |
| **CPU `Kryo 495 Silver` (4× `Cortex-A55` @ 1.80 GHz)** | `57.6 GFLOPS` | `115.2 GFLOPS` | `230.4 GOPS` | `28.8 GFLOPS` | скрізь (включно з WSL2) |
| **Усього CPU (8 ядер разом)** | **`259.2 GFLOPS`** | **`518.4 GFLOPS`** | **`1 036.8 GOPS` (\~1.04 TOPS)** | **`129.6 GFLOPS`** | скрізь (включно з WSL2) |
| **GPU `Adreno 680`**\* | `~1.8–2.1 TFLOPS` | `~3.6–4.2 TFLOPS` | — | — | Windows (DirectML / OpenCL / Vulkan) |
| **DSP `Hexagon 690` (AI Engine)**\* | не цільовий | — | `~7–9 TOPS` | — | Windows (QNN / Hexagon) |

*\*Офіційні точні значення числа виконавчих блоків і частот GPU/DSP Qualcomm не публікує — наведено типові оцінки для платформи `Snapdragon 8cx` / `8cx Gen 2`.*

### Параметри векторних блоків CPU (`Kryo 495`, ARM64 NEON)

| Кластер | Кількість і частота | Векторні конвеєри | FP32 FLOPs/такт на ядро | FP16 FLOPs/такт на ядро | INT8 OPS/такт на ядро (`asimddp`) | Пік FP32 на 1 ядро |
| :------ | :-----------------: | :---------------- | :---------------------: | :---------------------: | :-----------------------------: | :----------------: |
| **`Cortex-A76` (`Gold`)** | 4 × до `3.15 GHz` | 2 × 128-біт ASIMD/FP (`FMA`) | `16` | `32` | `64` (`SDOT`/`UDOT`) | `50.4 GFLOPS` |
| **`Cortex-A55` (`Silver`)** | 4 × до `1.80 GHz` | 1 × 128-біт (2 × 64-біт) | `8` | `16` | `32` | `14.4 GFLOPS` |

*(Інструкцій `i8mm` та `SVE` у `Cortex-A76` немає — вони з'явилися в наступному поколінні `8cx Gen 3`.)*

### Інтерпретація результату (`~11–14%` від піку CPU)

Отримані **`76.03 мс` (`13.2 FPS`)** у INT8 та **`309.63 мс` (`3.2 FPS`)** у FP32 відповідають очікуваній ефективності компактної CNN на ARM64 CPU у WSL2:

* граф `YOLOv8n` містить вузькі згортки й багато операцій, обмежених пам'яттю (`Concat`, `Upsample`, `SiLU`/`Sigmoid`, QDQ-перетворення `Quantize`/`Dequantize`), а не чистий `GEMM`;
* під тривалим навантаженням 4 великі ядра не тримають постійно пікові `3.15 GHz`;
* гетерогенність **`big.LITTLE`** (повільніші в \~3.5× ядра `A55`) створює затримки на бар'єрах потоків, а вбудовані **`Adreno 680`** та **`Hexagon 690`** у поточному WSL2 CPU-середовищі не задіяні.

**Реалістичні орієнтири подальшого прискорення:**

* **Той самий CPU, `640×640`:** \~**1.3×–2.0×** (`~38–58 мс`, `~17–26 FPS`) — чистий WSL2 без завислих `systemd`, обмеження до **4 потоків** на ядрах `A76`, перевірка `--activation-type qint8` або прямого `onnxruntime`.
* **Менший розмір входу:** `416×416` (`~3.7 GFLOPs`, \~42% навантаження) або `320×320` (`~2.2 GFLOPs`, 25%) — орієнтовно **`~2.0×–3.5×`** швидше (`~22–38 мс`) ціною детекції дрібних об'єктів.
* **Windows GPU/DSP (`640×640`):** потенційно `3×+` через **DirectML (`Adreno 680`)** або **QNN (`Hexagon 690`)**, залежно від графу та накладних витрат диспетчеризації.

***

## Джерела

* OpenCV 5.1 release wiki: https://github.com/opencv/opencv/wiki/OpenCV-5.1
* OpenCV DNN Engine Selection: https://docs.opencv.org/5.0/main\_modules/dnn\_engine\_selection.html
* OpenCV FFmpeg detection (`detect_ffmpeg.cmake`): https://github.com/opencv/opencv/blob/4.x/modules/videoio/cmake/detect\_ffmpeg.cmake
* FFmpeg devices documentation: https://www.ffmpeg.org/ffmpeg-devices
<br>
