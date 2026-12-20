# YOLO + OpenCV 5.1 (ONNX) для WSL2 ARM64: експорт, INT8-квантизація, запуск

Проєкт експортує **YOLOv8n** (або YOLO11n) у ONNX, квантизує в **INT8** і запускає через `cv2.dnn` вашої власної збірки **OpenCV 5.1**. Рушій `ENGINE_ORT` (вбудований ONNX Runtime) вмикається явно прапорцем `--dnn-engine ort`. Захоплення камери: `v4l2`, `ffmpeg`, `gstreamer`.


***

## Збірка OpenCV 5.1 із сирців (WSL2 ARM64, ONNX Runtime)

### Способи встановлення

| Спосіб | Що отримуєте | Обмеження | Коли брати |
| :----- | :----------- | :-------- | :--------- |
| `pip install opencv-python` | готовий модуль Python | без CUDA; GStreamer зазвичай вимкнений; немає C++ заголовків; **без ONNX Runtime** (`ONNX Runtime: NO`) | швидкий прототип |
| `apt install libopencv-dev` | C++ пакети дистрибутива | версія дистрибутива, часто 4.x | не потрібні нові можливості |
| **збірка з сирців** | потрібна версія та набір бекендів |  | **GStreamer, ONNX Runtime, CUDA** |

> Не змішуйте власну збірку з пакетом `opencv-python` в одному середовищі: пакет із PyPI може перекрити вашу кастомну бібліотеку.

### 1. Залежності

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

### 2. Сирці

Версії `opencv` та `opencv_contrib` повинні мати однаковий тег (`5.1.0`):

```bash
cd ~
git clone --depth 1 --branch 5.1.0 https://github.com/opencv/opencv.git opencv-5.1
git clone --depth 1 --branch 5.1.0 https://github.com/opencv/opencv_contrib.git opencv_contrib-5.1
ls opencv_contrib-5.1/modules | head   # список не має бути порожнім
```

### 3. Конфігурація, компіляція та встановлення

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

### 4. Перевірка збірки

```bash
cd /tmp
python3 -c "import cv2; print(cv2.__version__, cv2.__file__)"
python3 -c "import cv2; print(cv2.getBuildInformation())" \
  | grep -A10 -E "Video I/O|GUI|ONNX Runtime"
ls /usr/local/include/opencv5/opencv2/videoio.hpp
```

У виводі шукайте `ONNX Runtime: YES`. Саме цей рядок, а не наявність константи `cv2.dnn.ENGINE_ORT`, показує, що ORT справді вбудовано: константа є навіть у pip-колесах без ORT.

Якщо під час запуску Python з'явиться `libonnxruntime.so: cannot open shared object file`, додайте шлях до `lib` зі збірки ORT (версію ORT, у вас `1.25.1`, перевірте командою `ls ~/build-ort/3rdparty/onnxruntime/`):

```bash
export LD_LIBRARY_PATH=~/build-ort/3rdparty/onnxruntime/onnxruntime-linux-aarch64-1.25.1/lib:$LD_LIBRARY_PATH
```

### 5. Інші пристрої (довідково)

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

    > Ключ `input_format` у `OPENCV_FFMPEG_CAPTURE_OPTIONS` OpenCV трактує як назву демуксера, а не як формат пікселів камери — тому `input_format;mjpeg` для `/dev/video0` не працює. У проєкті для цього є окремий рушій `--engine ffmpeg` (дочірній процес `ffmpeg`).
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
>   -f mpjpeg -listen 1 http://0.0.0.0:8090/video
> ```
>
> У WSL2 такий потік відкривається через `CAP_FFMPEG` за адресою `http://IP_WINDOWS:8090/video` (IP хоста Windows повертає `ip route show default`). Оскільки потік не має пароля, не відкривайте порт у публічних мережах.

***

### Чому режим `MJPEG` (пропускна здатність USB)

Спочатку опишемо кожну величину, що входить у формули (одиниці, форма, діапазон):

| Символ | Зміст | Тип / форма | Типовий діапазон |
| :----- | :---- | :---------- | :--------------- |
| $W$ | ширина кадру, пікселі | скаляр, ціле | 320…1920 |
| $H$ | висота кадру, пікселі | скаляр, ціле | 240…1080 |
| $b$ | байтів на піксель (`YUYV`: 2, `BGR`: 3) | скаляр, ціле | 1…4 |
| $f$ | частота кадрів камери, кадр/с | скаляр | 1…60 |
| $U$ | максимальна смуга ізохронної кінцевої точки USB 2.0 High Speed, **константа** $24{,}576\times10^6$ байт/с (≈ `196,6 Мбіт/с`) | скаляр | фіксоване |
| $R$ | потрібна швидкість нестисненого потоку, байт/с | скаляр, $R \ge 0$ | 0…$10^8$ |
| $f_{\max}$ | максимальна частота кадрів, яку витримує шина, кадр/с | скаляр, $f_{\max} > 0$ | 1…100 |

Для **нестисненого** відеопотоку:

$$R = W \cdot H \cdot b \cdot f, \qquad f_{\max} = \frac{U}{W \cdot H \cdot b}$$

| Режим `YUYV` ($b = 2$) | $R$ при `30 FPS`, МБ/с | $R$ при `30 FPS`, Мбіт/с | Теоретичне $f_{\max}$ на USB 2.0 |
| :------------------- | :------------------: | :--------------------: | :------------------------------: |
| `640×480` | `18,4` | `147` | `40,0 FPS` |
| `1280×720` | `55,3` | `442` | `13,3 FPS` |
| `1920×1080` | `124,4` | `995` | `5,9 FPS` |

**Чому обрано саме `MJPEG` (`MJPG`), а не `YUYV`:**

1. На роздільностях `1280×720` і `1920×1080` нестиснений `YUYV` при `30 FPS` фізично перевищує межу ізохронної передачі USB 2.0 (`24,6 МБ/с`).
2. У режимі **`640×480`** `YUYV` теоретично вкладається у смугу USB 2.0 (`18,4 МБ/с` проти `24,6 МБ/с`), але у вашому випадку при прокиданні через **`usbipd-win` + `vhci_hcd`** він давав помилки `corrupted data` і видимі лише верхні ~10–60 % кадру. Найімовірніше, причина у віртуалізованому USB-тракті, але точну причину не з'ясовано (її не перевіряли `v4l2-ctl --stream-mmap` для `YUYV`); з `MJPG` проблема зникла.
3. **`MJPEG`** стискає кожен кадр апаратно в самій камері ще до передачі по USB, різко зменшуючи трафік ціною невеликого декодування JPEG на CPU — саме це дозволило стабільно отримати **`[V4L2] /dev/video0: MJPG 640x480 @ 30.0 FPS`**.

**Вплив черги й багатопотоковості (`--threaded`).** Опис величин:

| Символ | Зміст | Тип / форма | Типовий діапазон |
| :----- | :---- | :---------- | :--------------- |
| $T_c$ | час отримання одного кадру з камери, с | скаляр, $T_c > 0$ | 0,001…0,05 |
| $T_p$ | час обробки (препроцесинг + інференс + NMS), с | скаляр, $T_p > 0$ | 0,01…0,5 |
| $f$ | частота кадрів камери, кадр/с | скаляр | 1…60 |
| $n$ | кількість буферів у черзі драйвера | скаляр, ціле, $n \ge 1$ | 1…10 |
| $f_1$, $f_2$ | частота обробки без потоку / з фоновим потоком, кадр/с | скаляр | 0…60 |
| $L_q$ | затримка від черги, с | скаляр, $L_q \ge 0$ | 0…3 |

$$f_1 \approx \min\!\left(f,\ \frac{1}{T_c + T_p}\right), \qquad f_2 \approx \min\!\left(f,\ \frac{1}{\max(T_c, T_p)}\right), \qquad L_q \approx (n - 1)\,T_p$$

Це оцінки першого порядку: вони не враховують джиттер і конкуренцію за ядра CPU. Якщо інференс (`~76 мс` для INT8 на вашому стенді, див. нижче) повільніший за інтервал камери (`33,3 мс` при `30 FPS`), використовуйте **`--threaded`**: фоновий потік вичитує кадри й зберігає лише останній, тож черга $L_q$ не розростається до 1–3 с.

***

## Чому обрано `YOLOv8n`

* **Баланс швидкості й точності на ARM64 CPU:** ~3,2 млн параметрів (~12 МБ у FP32 ONNX і ~3,5 МБ після INT8-квантизації).
* **Точний збіг із камерою `640×480`:** `letterbox` до `640×640` додає лише по `80 px` зверху й знизу без розмиття й інтерполяції.
* **Проста сумісність з OpenCV DNN та INT8:** один вихідний тензор `(1, 84, 8400)` без NMS усередині графа; NMS виконується на стороні Python/OpenCV (`cv2.dnn.NMSBoxes`, class-aware).
* За потреби експортується `yolo11n.pt` або `yolov8s.pt` тим самим скриптом (`--model yolo11n.pt`). **Перевірено:** YOLOv8n і YOLO11n (експорт, квантизація, запуск). Моделі з вбудованим NMS (end-to-end, напр. YOLOv10/YOLO26) цей декодер не підтримує: `export_yolo.py` попередить, якщо форма виходу не `(1, 4+C, N)`.
* **Ліцензія.** Код і ваги Ultralytics поширюються за **AGPL-3.0**. Для комерційного або закритого застосування перегляньте умови. Альтернативи з дозвільною ліцензією (наприклад YOLOX, Apache-2.0) мають інший формат виходу й потребують власного декодера.

## Структура проєкту

```text
yolo_opencv_onnx/
├── main.py                      # Запуск детекції (камера / файл / фото / RTSP)
├── config/coco80.names          # 80 класів COCO
├── docs/REVIEW.md               # Review вихідного прикладу: знахідки, перевірки, що змінено
├── models/                      # *.onnx та *.meta.json (створюються скриптами)
├── data/
│   ├── calib/                   # Кадри для калібрування INT8
│   ├── eval/                    # ОКРЕМІ кадри для перевірки точності (не з calib!)
│   └── samples/                 # Тестові фото/відео
├── src/
│   ├── capture.py               # V4L2 MJPG, FFmpeg subprocess, GStreamer, файли/RTSP, ThreadedCapture
│   ├── preprocess.py            # letterbox + blobFromImage (спільний для калібрування й інференсу)
│   ├── detector.py              # cv2.dnn (auto/opencv/ort) + прямий onnxruntime; декодер YOLOv8/11
│   ├── metrics.py               # recall/precision/IoU між наборами детекцій
│   └── draw.py                  # Малювання боксів, міток і HUD
├── scripts/
│   ├── inspect_opencv_dnn.py    # Що вміє ваша збірка OpenCV і який engine буде обрано
│   ├── export_yolo.py           # .pt -> статичний ONNX (лише export-env)
│   ├── fetch_calib_coco128.py   # COCO128: 96 кадрів у calib + 32 у eval
│   ├── collect_calib.py         # Додаткові кадри з вашої камери
│   ├── quantize_onnx.py         # Static INT8 (QDQ), dynamic INT8, FP16; захист голови
│   └── benchmark.py             # Швидкість + точність (recall/precision/IoU) для моделей і рушіїв
└── tests/test_pipeline.py       # Тести препроцесингу, декодера, NMS, вибору engine, захисту голови
```

***

## Покроковий запуск (WSL2 `aarch64`)

### Крок 0. Два середовища Python (розгортання)

Потрібні **два окремі** віртуальні середовища. Причина: пакет `ultralytics` тягне `torch` і `opencv-python` з PyPI. Якщо поставити його туди, де працює ваш `cv2`, pip-колесо **перекриє вашу власну збірку OpenCV 5.1**.

| Середовище | Для чого | Як бачить OpenCV | Що в ньому |
| :--------- | :------- | :--------------- | :--------- |
| `~/onnx-env` | запуск `main.py`, квантизація, benchmark, тести | **ваш** `cv2` із системи (`--system-site-packages`) | `onnx`, `onnxruntime` |
| `~/export-env` | лише `scripts/export_yolo.py` | свій `opencv-python` з PyPI (він тут не заважає) | `ultralytics`, `torch`, `onnx`, `onnxslim` |

**0.1. `onnx-env` з доступом до вашого `cv2`:**

```bash
sudo apt install -y python3-venv python3-numpy
python3 -m venv --system-site-packages ~/onnx-env   # прапорець потрібен, щоб бачити ваш cv2
source ~/onnx-env/bin/activate
pip install -r requirements-runtime.txt             # це onnx + onnxruntime
```

**0.2. Обов'язкова перевірка** (виконайте після встановлення):

```bash
python -c "import cv2, numpy; print(cv2.__version__, cv2.__file__); print(numpy.__version__, numpy.__file__)"
python scripts/inspect_opencv_dnn.py | sed -n '/Що реально/,/readNetFromONNX/p'
```

Очікуваний результат:

* `cv2` версії `5.1.0` і шлях у системному каталозі (`/usr/local/lib/python3.X/dist-packages/cv2/...`), а не всередині `~/onnx-env`;
* `numpy` теж із системного каталогу (`/usr/lib/python3/dist-packages`), а не з `~/onnx-env`;
* `OpenCV зібрано з ONNX Runtime: True` і для `--dnn-engine ort` немає рядка «ПОМИЛКА».

Що робити, якщо перевірка не пройшла:

| Симптом | Причина | Рішення |
| :------ | :------ | :------ |
| `ModuleNotFoundError: cv2` | середовище створено іншим `python3`, ніж той, для якого `cmake --install` поставив `cv2` | `python3 -c "import cv2"` поза venv; пересоздайте venv тим самим `python3`; тимчасово `export PYTHONPATH=/usr/local/lib/python3.X/dist-packages` |
| `numpy` лежить у `~/onnx-env/lib/...` і `cv2` падає з `numpy.core.multiarray failed to import` | pip підтягнув інший `numpy`, ніж той, з яким зібрано `cv2` | `pip uninstall numpy` (у venv), далі `pip install -r requirements-runtime.txt` повторно; `numpy` лишається системним |
| `OpenCV зібрано з ONNX Runtime: False` | `-DWITH_ONNXRUNTIME=ON` не було або `cv2` береться не ваш (pip-колесо) | розділ «Перевірка збірки» вище; `cv2.__file__` має вказувати на вашу збірку |
| `libonnxruntime.so: cannot open shared object file` | не знайдено бібліотеку ORT, яку вбудовано в OpenCV | `LD_LIBRARY_PATH`, див. розділ «Перевірка збірки»; щоб не вводити щоразу, додайте `export` у кінець `~/onnx-env/bin/activate` |
| краш при `--runtimes opencv onnxruntime` разом із `--dnn-engine ort` | у процесі завантажено дві різні копії ONNX Runtime (вбудована в OpenCV і з pip) | запускайте `benchmark.py` двічі: окремо для `opencv` і окремо для `onnxruntime` |

> **Що перевірено.** У тестовому середовищі (Linux x86_64, Python 3.13) `python3 -m venv --system-site-packages` + `pip install onnx onnxruntime` залишив системні `cv2` і `numpy` на місці. Колеса `onnxruntime` та `onnx` для `aarch64` + `cp314` існують на PyPI. Розкладку Debian/Ubuntu `/usr/local/lib/python3.X/dist-packages` і ваш ARM-ноутбук я безпосередньо не перевіряв: тому потрібна перевірка 0.2.

**0.3. `export-env` (потрібен лише для кроку 2):**

```bash
python3 -m venv ~/export-env                        # БЕЗ --system-site-packages
~/export-env/bin/pip install --upgrade pip
~/export-env/bin/pip install -r requirements-export.txt
```

PyPI має колесо `torch` для `aarch64` + `cp314`. Якщо ваша комбінація виявиться непідтримуваною, експортуйте модель на будь-якій іншій машині: до решти кроків потрібен лише файл `models/yolov8n.onnx`.

### Крок 1. Перевірте вашу збірку OpenCV 5.1

```bash
python scripts/inspect_opencv_dnn.py          # з активованим onnx-env
```

Скрипт показує константи `ENGINE_*`, секції `Video I/O` та `ONNX Runtime` зі збірки і те, який рушій буде обрано для `auto`, `opencv` та `ort`.

Як працюють `--dnn-engine` у цьому проєкті:

| Значення | Що відбувається |
| :------- | :-------------- |
| `auto` (за замовчуванням) | `ENGINE_AUTO`: у OpenCV 5.1 це `ENGINE_OPENCV` (власний рушій OpenCV), безпечно скрізь |
| `opencv` | `ENGINE_OPENCV` (у 5.0 — `ENGINE_NEW`) |
| `ort` | `ENGINE_ORT`; **помилка**, якщо OpenCV зібрано без ONNX Runtime. Інакше OpenCV мовчки перейшов би на `ENGINE_OPENCV` з одним WARN у stderr |

### Крок 2. Експорт YOLOv8n у ONNX

```bash
~/export-env/bin/python scripts/export_yolo.py --model yolov8n.pt --imgsz 640 --opset 17
```

Результат: `models/yolov8n.onnx` і `models/yolov8n.meta.json` (форма входу, число класів, версія Ultralytics). Нічого зайвого в корені проєкту не лишається: ваги качаються у тимчасову папку. `--keep-weights` зберігає `.pt` у `models/weights/`.

Менша модель швидше: `--imgsz 320 --output models/yolov8n_320.onnx` або `--model yolo11n.pt`. Розмір входу зафіксовано в моделі; `main.py` бере його з моделі, а `--imgsz`, що суперечить моделі, дає зрозумілу помилку.

### Крок 3. Калібрувальні та перевірні кадри

Кадри з однієї кімнати дають вузьке уявлення про діапазони активацій: камера бачить 2–5 класів із 80. Тому базовий набір беремо з COCO128:

```bash
python scripts/fetch_calib_coco128.py          # 96 кадрів -> data/calib, 32 -> data/eval
```

Додайте кадри з вашої камери (вікно: `SPACE` — зберегти; `--auto` — зберігати кожні `--interval` с; `--headless` — без вікна):

```bash
python scripts/collect_calib.py --source /dev/video0 --engine v4l2 --count 40 --interval 1.0 --headless
```

`data/eval` потрібен лише для перевірки точності: калібруватись і перевірятись на одних і тих самих кадрах не можна, інакше точність виглядатиме кращою за реальну.

### Крок 4. Квантизація

Що таке квантизація. Опишемо величини формул:

| Символ | Зміст | Форма | Діапазон |
| :----- | :---- | :---- | :------- |
| $x$ | значення FP32 (вага або активація) | тензор довільної форми | активації YOLO: приблизно $-10 \ldots 10^2$ |
| $s$ | масштаб (scale) | скаляр на тензор (активації) або вектор довжини $C_{out}$ (ваги, per-channel) | $s > 0$ |
| $z$ | нуль (zero point) | ціле, скаляр | `0…255` для `uint8`; `0` для симетричних ваг `int8` |
| $q$ | квантизоване ціле | та сама форма, що й $x$ | `0…255` (`uint8`) або `−128…127` (`int8`) |
| $q_{\min}, q_{\max}$ | межі типу | цілі скаляри | `0, 255` або `−128, 127` |
| $\hat{x}$ | відновлене значення FP32 | та сама форма | поблизу $x$ |

$$q = \mathrm{clip}\!\bigl(\mathrm{round}(x / s) + z,\ q_{\min},\ q_{\max}\bigr), \qquad \hat{x} = s\,(q - z)$$

Для `minmax`-калібрування масштаб $s = (x_{\max} - x_{\min}) / (q_{\max} - q_{\min})$, де $x_{\min}, x_{\max}$ — найменше й найбільше значення тензора на калібрувальних кадрах. Один викид розтягує діапазон і збільшує похибку округлення для решти значень, тому для чутливих моделей пробують `percentile` або `entropy`.

**Рекомендований варіант: static INT8 (QDQ) із захистом голови.** З активованим `onnx-env`:

```bash
~/onnx-env/bin/python scripts/quantize_onnx.py \
  --input models/yolov8n.onnx \
  --output models/yolov8n_int8.onnx \
  --mode static \
  --format qdq \
  --weight-type qint8 \
  --activation-type quint8 \
  --calib-dir data/calib

python scripts/quantize_onnx.py --input models/yolov8n.onnx --list-nodes     # які вузли лишаться у FP32
```

Чотири прапорці `--mode static --format qdq --weight-type qint8 --activation-type quint8` збігаються зі значеннями за замовчуванням; їх залишено явними для наочності. Невказані параметри теж мають значення за замовчуванням: `--calib-method minmax`, `--protect tail`, `--max-calib 64`. `--weight-type qint8` дає симетричні ваги; `--activation-type quint8` — активації `uint8`. Чи швидший `qint8` для активацій на вашому CPU, покаже лише `benchmark.py`.

Захист голови (`--protect`):

| Значення | FP32 лишається | Коли |
| :------- | :------------- | :--- |
| `tail` (за замовчуванням) | усе між фінальними Conv і виходом: DFL (`Reshape → Transpose → Softmax → Conv`), декодування боксів, `Sigmoid` класів (24 вузли у YOLOv8n) | базовий вибір |
| `tail+final` | те саме + фінальні Conv cls/box | якщо точність надто просіла |
| `none` | нічого | лише для експерименту |

Перевірено на реальній YOLOv8n: **без захисту `Sigmoid` класів квантизувався й усі оцінки класів ставали `0.0`** (нуль детекцій), тому захист обов'язковий. Правило пошуку хвоста: йдемо назад від виходів графа й зупиняємось на Conv/MatMul/Gemm із більш ніж одним вихідним каналом. DFL-Conv має один вихідний канал (ваги `1×16×1×1`), тому лишається у хвості. Для архітектур, відмінних від YOLOv8/11, перегляньте `--list-nodes`.

Корисні параметри: `--calib-method minmax|entropy|percentile` (`percentile`/`entropy` потребують багато RAM, беріть `--max-calib 16`), `--activation-type quint8|qint8` (що швидше на A76 з `SDOT`, показує тільки `benchmark.py`), `--format qdq|qoperator`.

Інші режими, з чесними застереженнями:

```bash
python scripts/quantize_onnx.py --input models/yolov8n.onnx --mode dynamic   # без калібрування; для YOLO зазвичай повільніше/гірше за static
pip install onnxconverter-common && python scripts/quantize_onnx.py --input models/yolov8n.onnx --mode fp16   # зменшує файл; на більшості CPU швидкості не додає
```

Режими `dynamic` і `fp16` у цьому проєкті **не перевірялись** на швидкість і точність; рекомендований шлях — `static`.

### Крок 5. Порівняння FP32 та INT8 (швидкість і точність)

Опис метрик (їх виводить `benchmark.py`):

| Символ | Зміст | Форма | Діапазон |
| :----- | :---- | :---- | :------- |
| $A, B$ | два прямокутники: бокс еталона та бокс досліджуваної моделі | $[x_1, y_1, x_2, y_2]$, пікселі | $x_1 < x_2$, $y_1 < y_2$ |
| $\mathrm{IoU}$ | перетин поділити на об'єднання | скаляр | $[0, 1]$ |
| $TP$ | пари детекцій: той самий клас і $\mathrm{IoU} \ge 0{,}5$ | ціле | $\ge 0$ |
| $N_{ref}$, $N_{cur}$ | кількість детекцій еталона / досліджуваної моделі | цілі | $\ge 0$ |

$$\mathrm{IoU}(A,B) = \frac{|A \cap B|}{|A \cup B|}, \qquad \text{recall} = \frac{TP}{N_{ref}}, \qquad \text{precision} = \frac{TP}{N_{cur}}$$

```bash
# опція A: рушій cv2.dnn (на вашій збірці — ENGINE_ORT)
python scripts/benchmark.py --models models/yolov8n.onnx models/yolov8n_int8.onnx \
  --images data/eval --runtimes opencv --dnn-engine ort --runs 30
# опція B: той самий тест на прямому onnxruntime (окремим запуском, див. таблицю несправностей)
python scripts/benchmark.py --models models/yolov8n.onnx models/yolov8n_int8.onnx \
  --images data/eval --runtimes onnxruntime --runs 30
```

Перша модель — еталон. Колонки: `mean/p50/p95 мс` (лише `forward`), `recall`, `prec`, `mIoU`, `|Δs|` (середня різниця оцінок), `box px` (середня похибка координат у впевнених кандидатів), `cls Δ` (максимальна різниця оцінок класів). Раніше використовувалась косинусна схожість усього тензора, але вона майже не реагує на оцінки класів (0…1) на тлі координат (0…640 px), тому її замінено.

### Крок 6. Запуск у реальному часі

```bash
# Основний режим: V4L2 MJPG + ENGINE_ORT + фоновий читач кадрів
python main.py --model models/yolov8n_int8.onnx --source /dev/video0 --engine v4l2 --dnn-engine ort --threaded

# Резервні рушії захоплення
python main.py --model models/yolov8n.onnx --engine ffmpeg --dnn-engine ort --threaded
python main.py --model models/yolov8n.onnx --engine gstreamer --dnn-engine ort

# Одне фото без камери (headless) + підсумок часу інференсу
python main.py --model models/yolov8n.onnx --source data/samples/bus.jpg --headless --save output_test.jpg

# Відеофайл, запис результату (FPS запису береться з реальної швидкості), RTSP
python main.py --model models/yolov8n_int8.onnx --source video.mp4 --headless --record output_test.mp4
python main.py --model models/yolov8n.onnx --source rtsp://USER:PASS@IP:554/stream
```

Корисні прапорці: `--threads N` (CPU-потоки), `--pixel-format mjpg|yuyv|none`, `--conf`, `--iou`, `--max-frames`, `--warmup`. Тестове фото: `curl -L -o data/samples/bus.jpg https://github.com/ultralytics/assets/releases/download/v0.0.0/bus.jpg`.

### Крок 7. Юніт-тести

```bash
python -m unittest discover -s tests -v
```

Без пакета `onnx` тести голови пропускаються (`skipped`), решта проходить.

***

## Результати

### Ваші вимірювання (WSL2 ARM64, збірка з `ENGINE_ORT`)

Виміряно вами **до цих змін**: старий `quantize_onnx.py` (DFL-Conv був INT8) і старий `benchmark.py` (CosSim/MAE). Числа лишено без змін як довідкові. Повторіть крок 4–5 новими скриптами: швидкість може злегка змінитись, а точність тепер оцінюється детекціями, і в ньому немає одного кадру з однією детекцією.

* **Процесор / SoC:** Qualcomm **Snapdragon (TM) 8cx Gen 2 @ 3.15 GHz** (`SC8180XP`, `aarch64`)
* **ОС / ядро WSL2:** `Linux NB1042 6.18.58.1-microsoft-standard-WSL2 ... aarch64 GNU/Linux`
* **Стек інференсу:** OpenCV 5.1 (`readNetFromONNX(path, ENGINE_ORT)`) + вбудований ONNX Runtime (`CPUExecutionProvider`, `NEON`; попередження ORT про відсутній `/sys/class/drm/card0/device/vendor` у WSL2 не впливає на роботу CPU)
* **Параметри прогону:** `data/calib/calib_0000.jpg`, `--runtime opencv --dnn-engine ort --runs 30`, вхід `640×640` (**~8,7 GFLOPs** / **~4,35 GMACs** на 1 прямий прохід)
* **Дата заміру:** 17 грудня 2026 (під час заміру у WSL2 паралельно працювали фонові процеси `systemd --user` та `systemd-resolved`).

| Метрика (1 прохід) | `yolov8n.onnx` (`FP32`) | `yolov8n_int8.onnx` (`INT8`) | Порівняння |
| :----------------- | :-----------------: | :----------------------: | :--------: |
| **Розмір файлу** | `12.26 МБ` | `3.51 МБ` | **3.49× менше** (`-71.4%`) |
| **Середній час (`Mean`)** | `309.63 мс` | `76.03 мс` | **4.07× швидше** |
| **Медіана (`P50`)** | `296.93 мс` | `71.90 мс` | **4.13× швидше** |
| **95-й перцентиль (`P95`)** | `413.92 мс` | `106.03 мс` | **3.90× швидше** |
| **Швидкість (`FPS`)** | `3.2 FPS` | `13.2 FPS` | **4.12× вище** |
| **Кількість детекцій (`Det`)** | `1` | `1` | збігається |
| **`CosSim` / `MAE`** | `ref` | `0.9997` / `0.16942` | див. примітку |
| **Ефективна пропускна здатність** | `28.1 GFLOPS` | `114.4 GOPS` | — |
| **Частка від піку CPU (8 ядер / 4× A76)** | `10.8%` / `13.9%` | `11.0%` / `14.2%` | — |
| **Теоретичний мінімум (8 ядер / 4× A76)** | `33.6 мс` / `43.2 мс` | `8.4 мс` / `10.8 мс` | ідеальний `100%` пік |

> **Примітка про `CosSim = 0.9997`.** У тензорі `(1, 84, 8400)` перші 4 канали — координати в пікселях (`0..640`), решта 80 — оцінки класів (`0..1`). Норма вектора визначається координатами, тому косинус майже не бачить помилок в оцінках класів. Висока `CosSim` не доводить, що детекції збереглись; `Det = 1` на одному кадрі теж. Саме тому в новому `benchmark.py` порівнюються детекції.

### Мої вимірювання в тестовому середовищі (для довідки, не для вашого ARM)

Умови: Linux x86_64, 2 ядра, pip-колесо `opencv-python-headless 5.1.0` (**без** ONNX Runtime), `onnxruntime` з pip, YOLOv8n `640×640`, калібрування на 64 кадрах COCO128, перевірка на 32 **інших** кадрах COCO128, `minmax`, `--protect tail`.

| Рушій | FP32, мс | INT8, мс | Прискорення | recall / precision (INT8 проти FP32) |
| :---- | :------: | :------: | :---------: | :----------------------------------: |
| `cv2.dnn` (`ENGINE_OPENCV`) | 68,1 | 69,7 | ≈ 1× | 0,917 / 0,923 |
| `onnxruntime` напряму | 89,0 | 48,7 | 1,8× | 0,910 / 0,903 |

Для YOLO11n на `onnxruntime`: 81,4 → 49,1 мс, recall / precision 0,951 / 0,925. Середній IoU збіглих детекцій ≈ 0,96, середня похибка координат ≈ 1,5 px.

Висновки (в межах цих вимірювань):

* INT8 втрачає приблизно 5–9 % детекцій FP32 на цій вибірці з 32 кадрів: це **не «безкоштовне» стиснення**. Вибірка мала, довірчі інтервали широкі.
* Прискорення INT8 дає рушій ORT, а не сама квантизація: на `ENGINE_OPENCV` у цьому тесті швидкість не змінилась. Це збігається з вашою збіркою з `ENGINE_ORT` (4×). Чи дасть `ENGINE_OPENCV` на вашому ARM таке саме, **не перевірено**: порівняйте `--dnn-engine opencv` і `--dnn-engine ort`.
* `cv2.dnn` на FP32 дає точно такий самий вихід, як `onnxruntime` (різниця `0.00`).
* `ENGINE_ORT` у цьому середовищі перевірити неможливо (колесо без ORT): поведінку на вашій збірці підтверджують лише ваші заміри.

***

### Теоретична пікова продуктивність `Snapdragon 8cx Gen 2` (`SC8180XP`)

Опис величин:

| Символ | Зміст | Форма | Діапазон |
| :----- | :---- | :---- | :------- |
| $N$ | кількість ядер кластера | ціле | 4 (Gold), 4 (Silver) |
| $\nu$ | частота, ГГц | скаляр | до 3,15 (Gold), до 1,80 (Silver) |
| $F$ | FLOPs (або OPS) за такт на ядро | ціле | див. таблицю векторних блоків |
| $P$ | пікова продуктивність, GFLOPS (або GOPS) | скаляр, $P > 0$ | залежить від типу даних |
| $C$ | обчислення на один прямий прохід моделі, GFLOPs | скаляр | `8,7` для YOLOv8n 640 |
| $t$ | виміряний час, с | скаляр | `0,076…0,31` у ваших замірах |
| $t_{\min}$ | теоретичний мінімум часу, с | скаляр | $t_{\min} = C / P$ |
| $\eta$ | частка від піку | скаляр | $\eta = (C / t) / P \in (0, 1]$ |

$$P = N \cdot \nu \cdot F, \qquad t_{\min} = \frac{C}{P}, \qquad \eta = \frac{C / t}{P}$$

Частота **`3.15 GHz`** у назві процесора належить **лише 4 великим ядрам `Kryo 495 Gold`**, а 4 малі ядра `Silver` працюють на частоті до `1.80 GHz`.

| Обчислювальний блок | FP32 | FP16 | INT8 (OPS / TOPS) | FP64 | Доступність |
| :------------------ | :---: | :---: | :---------------: | :---: | :---------- |
| **CPU `Kryo 495 Gold` (4× `Cortex-A76` @ 3.15 GHz)** | `201.6 GFLOPS` | `403.2 GFLOPS` | `806.4 GOPS` | `100.8 GFLOPS` | скрізь (включно з WSL2) |
| **CPU `Kryo 495 Silver` (4× `Cortex-A55` @ 1.80 GHz)** | `57.6 GFLOPS` | `115.2 GFLOPS` | `230.4 GOPS` | `28.8 GFLOPS` | скрізь (включно з WSL2) |
| **Усього CPU (8 ядер разом)** | **`259.2 GFLOPS`** | **`518.4 GFLOPS`** | **`1 036.8 GOPS` (~1.04 TOPS)** | **`129.6 GFLOPS`** | скрізь (включно з WSL2) |
| **GPU `Adreno 680`**\* | `~1.8–2.1 TFLOPS` | `~3.6–4.2 TFLOPS` | — | — | Windows (DirectML / OpenCL / Vulkan) |
| **DSP `Hexagon 690` (AI Engine)**\* | не цільовий | — | `~7–9 TOPS` | — | Windows (QNN / Hexagon) |

*\*Офіційні точні значення числа виконавчих блоків і частот GPU/DSP Qualcomm не публікує: наведено типові оцінки для платформи `Snapdragon 8cx` / `8cx Gen 2`.*

### Параметри векторних блоків CPU (`Kryo 495`, ARM64 NEON)

| Кластер | Кількість і частота | Векторні конвеєри | FP32 FLOPs/такт на ядро | FP16 FLOPs/такт на ядро | INT8 OPS/такт на ядро (`asimddp`) | Пік FP32 на 1 ядро |
| :------ | :-----------------: | :---------------- | :---------------------: | :---------------------: | :-----------------------------: | :----------------: |
| **`Cortex-A76` (`Gold`)** | 4 × до `3.15 GHz` | 2 × 128-біт ASIMD/FP (`FMA`) | `16` | `32` | `64` (`SDOT`/`UDOT`) | `50.4 GFLOPS` |
| **`Cortex-A55` (`Silver`)** | 4 × до `1.80 GHz` | 1 × 128-біт (2 × 64-біт) | `8` | `16` | `32` | `14.4 GFLOPS` |

*(Інструкцій `i8mm` та `SVE` у `Cortex-A76` немає — вони з'явилися в наступному поколінні `8cx Gen 3`.)* Числа таблиць узгоджуються з формулою $P = N \cdot \nu \cdot F$, наприклад $4 \cdot 3{,}15 \cdot 16 = 201{,}6$ GFLOPS.

### Інтерпретація результату (~11–14 % від піку CPU)

`76,03 мс` (`13,2 FPS`) у INT8 та `309,63 мс` (`3,2 FPS`) у FP32 відповідають очікуваній ефективності компактної CNN на ARM64 CPU у WSL2:

* граф `YOLOv8n` містить вузькі згортки й багато операцій, обмежених пам'яттю (`Concat`, `Upsample`, `SiLU`/`Sigmoid`, QDQ-перетворення), а не чистий `GEMM`;
* під тривалим навантаженням 4 великі ядра не тримають постійно пікові `3.15 GHz`;
* гетерогенність **`big.LITTLE`** (повільніші в ~3,5× ядра `A55`) створює затримки на бар'єрах потоків; **`Adreno 680`** і **`Hexagon 690`** у поточному WSL2 CPU-середовищі не задіяні.

**Орієнтири подальшого прискорення (оцінки, не вимірювання):**

* **Той самий CPU, `640×640`:** потенційно ~1,3–2,0× (чистий WSL2, обмеження до **4 потоків** на ядрах `A76`, `--threads 4`, перевірка `--activation-type qint8`, прямий `onnxruntime`). Спробуйте й виміряйте `benchmark.py --threads 4`.
* **Менший вхід:** `416×416` (~3,7 GFLOPs) або `320×320` (~2,2 GFLOPs) — менше обчислень ціною дрібних об'єктів.
* **Windows GPU/DSP:** DirectML (`Adreno 680`) або QNN (`Hexagon 690`) — окремі рушії поза цим проєктом.

***

## Джерела

* OpenCV 5.1 release wiki: https://github.com/opencv/opencv/wiki/OpenCV-5.1
* OpenCV DNN Engine Selection: https://docs.opencv.org/5.0/main_modules/dnn_engine_selection.html
* OpenCV FFmpeg detection (`detect_ffmpeg.cmake`): https://github.com/opencv/opencv/blob/4.x/modules/videoio/cmake/detect_ffmpeg.cmake
* FFmpeg devices documentation: https://www.ffmpeg.org/ffmpeg-devices
* Ultralytics (YOLOv8/YOLO11, AGPL-3.0): https://github.com/ultralytics/ultralytics
* ONNX Runtime quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

***

## Профайлінг ONNX Runtime, аналіз шарів та оновлений бенчмарк

### 1. Скрипти профайлінгу ONNX Runtime (`enable_profiling`)

**1.1. Базовий розклад за типами операторів** (без `warm-up`, швидкий зріз для однієї моделі):

```bash
~/onnx-env/bin/python -c "
import json, collections, numpy as np, onnxruntime as ort
runs = 5
so = ort.SessionOptions()
so.enable_profiling = True
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession('models/yolov8x_int8.onnx', so, providers=['CPUExecutionProvider'])
inp = sess.get_inputs()[0]
shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
x = np.zeros(shape, dtype=np.float32)
for _ in range(runs):
    sess.run(None, {inp.name: x})
prof = sess.end_profiling()
t = collections.defaultdict(float); cnt = collections.Counter()
for e in json.load(open(prof)):
    if e.get('cat') == 'Node' and 'op_name' in e.get('args', {}):
        op = e['args']['op_name']
        t[op] += e['dur'] / 1000.0 / runs
        cnt[op] += 1
tot = sum(t.values())
for op, ms in sorted(t.items(), key=lambda kv: -kv[1])[:12]:
    print(f'{op:18s} {cnt[op]//runs:4d}x  {ms:7.2f} ms  ({ms/tot*100:4.1f}%)')
print(f'Total node time/run: {tot:.2f} ms')
"
```

**1.2. Порівняльний профайлінг `FP32` vs `INT8` (із `warm-up` і топ-5 найповільніших вузлів):**

```bash
~/onnx-env/bin/python -c "
import json, collections, numpy as np, onnxruntime as ort

def profile(path, warmup=2, runs=5):
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
    x = np.zeros(shape, dtype=np.float32)
    for _ in range(warmup + runs):
        sess.run(None, {inp.name: x})
    events = json.load(open(sess.end_profiling()))
    mruns = sorted((e['ts'], e['ts'] + e['dur']) for e in events if e.get('cat') == 'Session' and e.get('name') == 'model_run')
    win = mruns[warmup:]
    t_op, cnt_op, t_node = collections.defaultdict(float), collections.Counter(), collections.defaultdict(float)
    for e in events:
        if e.get('cat') == 'Node' and 'op_name' in e.get('args', {}):
            ts = e['ts']
            if any(a <= ts <= b for a, b in win):
                op = e['args']['op_name']
                ms = e['dur'] / 1000.0 / len(win)
                t_op[op] += ms; cnt_op[op] += 1
                t_node[(op, e['name'])] += ms
    tot = sum(t_op.values())
    print(f'=== {path} (avg over {len(win)} warm runs, total={tot:.2f} ms) ===')
    for op, ms in sorted(t_op.items(), key=lambda kv: -kv[1])[:8]:
        print(f'  {op:18s} {cnt_op[op]//len(win):4d}x  {ms:7.2f} ms  ({ms/tot*100:4.1f}%)')
    print('  Top-5 nodes:')
    for (op, name), ms in sorted(t_node.items(), key=lambda kv: -kv[1])[:5]:
        print(f'    {ms:6.2f} ms  {op:15s} {name}')

profile('models/yolov8x.onnx')
profile('models/yolov8x_int8.onnx')
"
```

*(Порада: `enable_profiling=True` додає накладні витрати на логування подій, тому абсолютний час у профайлері вищий за `benchmark.py`/`main.py`, а порівнювати коректно частки операторів і пари `FP32` vs `INT8` у тому самому режимі.)*

### 2. Висновки по шарах і пояснення результатів (`yolov8x`, `Ryzen 7 3800X` vs `Snapdragon 8cx Gen 2`)

**Фузія QDQ у графі `yolov8x_int8.onnx`:**
* Вхідний `.onnx` — чистий **`U8S8` per-channel `QDQ`** (`350 Q + 350 DQ` `UINT8` для активацій і `206` per-channel `DQ` для `103` ваг `INT8` та `103` `bias` `INT32`).
* Після `ORT_ENABLE_ALL` граф стиснувся з **`1 271` до `396` вузлів**: злито **`98.3%`** QDQ-обгорток (`906 → 15`: залишилося лише `14 DequantizeLinear` і `1 QuantizeLinear` на межах із `FP32`), а основні обчислення перетворилися на **`328` цілочисельних операторів** (`103 QLinearConv`, `97 QLinearSigmoid`, `97 QLinearMul`, `18 QLinearAdd`, `13 QLinearConcat`) і `3 NhwcMaxPool`.
* **Реального «розпакування у float перед кожним шаром» у `ENGINE_ORT` немає:** формат QDQ є декларативним записом у файлі, а перетворення `Q/DQ` на швах графа займають лише **`~0.9%` часу** (`3.04 + 0.39 = 3.43 мс` у першому профілі). Натомість `ENGINE_OPENCV` (`cv2.dnn/auto`) не виконує подібної наскрізної QDQ-фузії, через що `INT8` на ньому сповільнюється у `2.07×–3.29×`.

**Розподіл часу за операторами (`yolov8x`, `Ryzen 7 3800X`, `5` warm runs):**

| Група операторів | `FP32` (`yolov8x.onnx`) | `INT8` (`yolov8x_int8.onnx`) | Різниця (`INT8 − FP32`) |
| :--------------- | :---------------------: | :--------------------------: | :---------------------: |
| **Згортки (`Conv` / `QLinearConv`)** | `104×` · **`355.75 мс`** (`80.2%`) | `103×` · **`301.02 мс`** (`82.1%`) | **`−54.73 мс`** (`1.18×`) |
| **Активації `SiLU`** (`QuickGelu` / `QLinearSigmoid+Mul`) | `97×` · `28.89 мс` (`6.5%`) | `97+97×` · `21.68 мс` (`5.9%`) | `−7.21 мс` (`1.33×`) |
| **Перестановка формату** (`ReorderIn+Out` / `DQ+Transpose`) | `27+33×` · `20.50 мс` (`4.6%`) | `14+16×` · `5.33 мс` (`1.5%`) | **`−15.17 мс`** |
| **Склеювання (`Concat` / `QLinearConcat`)** | `17×` · `19.39 мс` (`4.4%`, `1.14 мс/шт`) | `13×` · `20.87 мс` (`5.7%`, `1.61 мс/шт`) | **`+1.48 мс`** (повільніше) |
| **`Resize` (2×)** | у межах решти `≤ 2.43 мс` | **`6.95 мс`** (`1.9%`) | щонайменше **`+4.5 мс`** |
| **`Softmax` (1×)** | `6.73 мс` (`1.5%`) | `6.23 мс` (`1.7%`) | `−0.50 мс` |
| **Разом (профайлер, `5` warm runs)** | **`443.81 мс`** | **`366.51 мс`** | **`−77.30 мс`** (`1.21×`) |

*(У `main.py` без профайлера на `3800X`: `ORT` `377.8 → 330.5 мс` (`1.14×`), `OpenCV auto` `422.6 → 1390.5 мс` (`3.29×` повільніше). У першому профілі `INT8` без `warm-up` сума вузлів становила `375.71 мс`: `QLinearConv` `306.45 мс`, `QLinearConcat` `22.92 мс`, `QLinearSigmoid+Mul` `21.88 мс`, `DQ+Q` `3.43 мс`, `Transpose` `2.58 мс`.)*

**Як пояснюються результати на рівні шарів та архітектур CPU:**

* **Вузьке місце — сама `QLinearConv` (`81.6–82.1%` часу), а не `Transpose` чи `Q/DQ`:** `15` нових `NHWC`-транспозицій виявилися майже безкоштовними (`1.97–2.58 мс`, `0.5–0.7%`), а разом із `DQ` (`5.33 мс`) навіть дешевшими за `FP32` `ReorderInput/ReorderOutput` (`20.50 мс`). Так само роздільні `QLinearSigmoid + QLinearMul` (`21.68 мс`) швидші за злитий `FP32` `QuickGelu` (`28.89 мс`). Реальні приховані втрати `INT8` — лише у `QLinearConcat` (`20.87` vs `19.39 мс` через переквантування різних `scale`/`zero_point`) і `Resize` (`6.95` vs `≤ 2.43 мс`).
* **Контраст `memory-bound` vs `compute-bound` відносно `32 МБ` L3-кешу `Ryzen 7 3800X`:**
  * `/model.1/conv` (`80→160`, `3×3`, `s=2`, `5.90 GFLOPs`) — **`1.44×` швидше** в `INT8` (`9.73 → 6.76 мс`): у `FP32` тензори входу й виходу (`32.77 + 16.38 = 49.15 МБ`) перевищують L3 (`606.2 GFLOPS`), а в `INT8` стискаються до `8.19 + 4.10 = 12.29 МБ` і вміщуються в L3 (`872.5 GOPS`).
  * `/model.22/cv3.0/cv3.0.{0,1}/conv` (`320→320`, `3×3`, `80×80`, по `11.80 GFLOPs`, разом **`9.2%`** усієї мережі) — **`1.05×` і `0.94×`** (`13.64 → 13.05 мс` та `14.30 → 15.24 мс`): активація (`8.19 МБ`) і ваги (`3.69 МБ`) поміщаються в L3 навіть у `FP32`, де `AVX2/FMA` вже дає `824.9–864.8 GFLOPS` (`~77–80%` піку на `~4.2 ГГц`).
* **Чому `INT8` дає `4.0–5.4×` на `Snapdragon 8cx Gen 2`, але лише `1.14–1.21×` на `Ryzen 7 3800X`:** `Zen 2` (`AVX2` без `VNNI`) у `U8S8` спирається на `VPMADDUBSW`, тому його фактична стеля **`~774–904 GOPS`** майже збігається з уже насиченим `FP32 FMA` (`~998–1 152 GFLOPS` піку; `~1 075 GFLOPS` при `4.2 ГГц`). Натомість `Cortex-A76` у `Snapdragon` має нативні інструкції `asimddp` (`SDOT`/`UDOT`), що підвищують пік у `4×` (`259.2 GFLOPS` → `1 036.8 GOPS` на `8` ядрах; `201.6` → `806.4` на `4× A76`). Через це на `yolov8x` + `ORT` десктопний `Ryzen` швидший у `FP32` у **`7.32×`** (`377.8` vs `2764.6 мс`), а в **`INT8` — лише у `2.09×`** (`330.5` vs `690.1 мс`, `780.0` vs `373.6 GOPS`).

### 3. Поточний бенчмарк (`Snapdragon 8cx Gen 2`, `data/eval` — 32 кадри)

Стенд: `NB1042`, WSL2 `aarch64`, `scripts/benchmark.py`, `19 грудня 2026`. Порівнюються `cv2.dnn/auto` (`ENGINE_OPENCV`) та `cv2.dnn/ort` (`ENGINE_ORT`). Попередження `Failed to detect devices under "/sys/class/drm/card0"` в `OpenCV_DNN_ORT` — очікуване для WSL2 CPU.

**Швидкодія та масштабування:**

| Модель (розмір `FP32 → INT8`) | `auto` `FP32`, мс (`FPS`) | `auto` `INT8`, мс (`FPS`) | `ort` `FP32`, мс (`FPS`) | `ort` `INT8`, мс `mean` (`p50` / `p95`, `FPS`) | `ort INT8` vs `ort FP32` | `ort INT8` vs `auto INT8` | `ort` темп (`FP32` → `INT8`) |
| :---------------------------- | :-----------------------: | :-----------------------: | :----------------------: | :--------------------------------------------: | :----------------------: | :-----------------------: | :--------------------------: |
| **`yolov8n`** (`12.3 → 3.5 МБ`, `3.51×`) | **`163.6`** (`6.11`) | `437.4` (`2.29`) | `289.1` (`3.46`) | **`57.4`** (`53.3` / `80.0`, **`17.4 FPS`**) | **`5.04×`** | **`7.62×`** | `30.1 GFLOPS` → `151.6 GOPS` |
| **`yolov8s`** (`42.8 → 11.2 МБ`, `3.82×`) | **`495.8`** (`2.02`) | `1120.0` (`0.89`) | `580.5` (`1.72`) | **`107.3`** (`106.3` / `117.8`, **`9.3 FPS`**) | **`5.41×`** | **`10.44×`** | `49.3 GFLOPS` → `266.5 GOPS` |
| **`yolov8s-oiv7`** (`43.6 → 11.4 МБ`, `3.82×`) | **`431.2`** (`2.32`) | `1073.5` (`0.93`) | `615.6` (`1.62`) | **`131.1`** (`127.1` / `162.3`, **`7.6 FPS`**) | **`4.70×`** | **`8.19×`** | `48.2 GFLOPS` → `226.5 GOPS` |
| **`yolov8x`** (`260.4 → 66.1 МБ`, `3.94×`) | `3428.8` (`0.29`) | `7090.2` (`0.14`) | **`2764.6`** (`0.36`) | **`690.1`** (`684.0` / `759.6`, **`1.45 FPS`**) | **`4.01×`** | **`10.27×`** | `93.3 GFLOPS` → **`373.6 GOPS`** |

**Якість квантизації `INT8` відносно `FP32` (`32` зображення `data/eval`, `ort` / `auto`):**

| Модель | `recall` (`ort` / `auto`) | `prec` (`ort` / `auto`) | `F1` (`ort` / `auto`) | `mIoU` | \|Δs\| | `box px` | `cls Δ` (макс.) |
| :----- | :-----------------------: | :---------------------: | :-------------------: | :----: | :----: | :------: | :-------------: |
| **`yolov8n`** | **`0.944`** / `0.924` | `0.944` / `0.950` | `0.944` / `0.937` | `0.956` / `0.950` | `0.042` / `0.044` | `1.49` / `1.52` | `0.81` |
| **`yolov8s`** | `0.894` / `0.918` | `0.933` / `0.951` | `0.913` / `0.934` | `0.962` / `0.965` | `0.048` / `0.051` | `1.45` / `1.36` | `0.87` |
| **`yolov8s-oiv7`** | **`0.823`** / **`0.823`** | **`0.981`** / **`0.990`** | `0.895` / `0.899` | `0.966` / `0.972` | **`0.035`** / `0.035` | `0.78` / `0.79` | **`0.76`** |
| **`yolov8x`** | `0.926` / `0.931` | `0.970` / `0.976` | **`0.947`** / **`0.953`** | **`0.975`** / `0.975` | **`0.034`** / `0.033` | **`0.57`** / `0.58` | `0.86` |

**Висновки з бенчмарку:**

* **`cv2.dnn/ort` + `INT8` — єдиний швидкий режим на ARM64:** він прискорює інференс у **`4.01×–5.41×`** відносно `ort FP32` (`2.85×–4.62×` відносно найшвидшого `FP32`-рушія) та обганяє `auto INT8` у **`7.62×–10.44×`**. Дефолтний `auto` на `INT8` завжди деградує (`2.07×–2.67×` повільніше за свій `FP32`).
* **Інверсія `FP32` між рушіями:** на легких моделях (`yolov8n`, `yolov8s`, `yolov8s-oiv7`) у `FP32` швидший `cv2.dnn/auto` (`1.17×–1.77×`), але на великій `yolov8x` уперед виходить `cv2.dnn/ort` (`1.24×`: `2764.6` vs `3428.8 мс`) і виходить на рівні **`36.0%`** 8-ядерного піку (**`46.3%`** від `4× A76`) як у `FP32`, так і в `INT8` (`373.6 GOPS`).
* **Практичний вибір моделей для `NB1042`:** `yolov8n_int8` + `ort` (`57.4 мс`, `17.4 FPS`, `F1 = 0.944`) — оптимальний варіант для реального часу; `yolov8s_int8` + `ort` (`107.3 мс`, `9.3 FPS`) — компроміс точності й швидкості; `yolov8x_int8` (`690.1 мс`, `1.45 FPS`) — для офлайн-перевірок. Проти старого заміру `yolov8n` (`309.63 → 76.03 мс`) швидкість зросла до `289.1 → 57.4 мс`.
* **Аномалія `yolov8s` vs `yolov8s-oiv7` на `auto`:** `oiv7` має `+201 627` параметрів у голові (`80 → 601` клас, `+1.12 GFLOPs`, вихідний тензор росте з `2.82` до `20.33 МБ`), тому на `ort` вона закономірно повільніша (`+35.1 мс` у `FP32`, `+23.8 мс` у `INT8`). Зворотна картина на `auto` (`oiv7` швидша на `46.5–64.6 мс`), імовірно, пов'язана з тротлінгом після тривалого прогону `yolov8x` (аналогічний джиттер `p95/p50 = 1.50×` на `yolov8n_int8`).
* **Якість локалізації та просідання `recall` у `yolov8s-oiv7`:** похибка координат стабільно зменшується з розміром моделі (`1.49 px` → `0.57 px`, `mIoU = 0.956 → 0.975`). Високий `cls Δ` (`0.76–0.87`) при малому середньому `|Δs|` (`0.033–0.051`) спричинений поодиноким зміщенням піку між клітинками або класами. У `yolov8s-oiv7` висока `precision` (`0.981–0.990`) при низькому `recall` (`0.823`) вказує на невелике систематичне заниження впевненості на рідкісних із `601` класу, яких бракувало у калібруванні; виправити це можна тестом `--calib-method entropy`/`percentile` або виключенням фінальних `1×1` згорток `/model.22/cv3.*/cv3.*.2/Conv` із квантизації.
