# YOLO + OpenCV 5.1 (ONNX) для WSL2: експорт, INT8-квантизація, запуск

Проєкт запускає детектори сімейства **YOLO** (основний вибір — **YOLO26**, також YOLOv8 і YOLO11) та **DETR** (RF-DETR, D-FINE) у форматі ONNX: через `cv2.dnn` власної збірки **OpenCV 5.1** або напряму через `onnxruntime` (CPU чи GPU NVIDIA). Моделі YOLO експортуються й квантизуються в **INT8** скриптами проєкту. Рушій `ENGINE_ORT` (вбудований ONNX Runtime) вмикається явно прапорцем `--dnn-engine ort`. Захоплення камери: `v4l2`, `ffmpeg`, `gstreamer`.

## Приклад: три моделі на складній сцені

Темна кімната, багато дрібних предметів, які перекривають один одного. Поріг `--conf 0.4`, `RTX 3060`, FP32.

**Час на один кадр**, мс, середнє (у дужках — 95-й перцентиль):

| Модель | RTX 3060, інференс | RTX 3060, повний цикл | CPU, `onnxruntime`, повний цикл | CPU, `cv2.dnn`, повний цикл | RTX швидша за CPU (`onnxruntime`) |
| :----- | :----------------: | :-------------------: | :-----------------------------: | :-------------------------: | :-------------------------------: |
| `dfine_m_obj365` | `28,8` (`33,8`) | `30,7` (`35,7`) | `202,1` (`257,2`) | `191,9` (`239,7`) | `6,6×` |
| `yolo26m-objv1-150` | `20,2` (`21,9`) | `26,2` (`28,3`) | `167,9` (`223,3`) | `168,9` (`214,6`) | `6,4×` |
| `rfdetr_medium` | `21,6` (`22,4`) | `23,6` (`24,5`) | `196,2` (`234,9`) | `190,8` (`223,6`) | `8,3×` |

Повний цикл — підготовка кадру, інференс і декодування (у YOLO ще й NMS), без малювання та показу. CPU — `Ryzen 7 3800X`, потоки за замовчуванням. 5 прогрівальних запусків, далі 100 вимірювань на RTX і 25 на CPU.

**Статистика детекцій:**

| Модель | Класів у моделі | Детекцій | Різних класів | Середня оцінка | Оцінка ≥ 0,7 | 0,5–0,7 | 0,4–0,5 |
| :----- | :-------------: | :------: | :-----------: | :------------: | :----------: | :-----: | :-----: |
| `dfine_m_obj365` | 365 | `34` | `13` | `0,65` | `13` | `13` | `8` |
| `yolo26m-objv1-150` | 365 | `21` | `13` | `0,74` | `15` | `6` | `0` |
| `rfdetr_medium` | 80 | `14` | `7` | `0,70` | `9` | `1` | `4` |

| Модель | Що знайдено (кількість) |
| :----- | :---------------------- |
| `dfine_m_obj365` | шафа/полиця 6, лампа 4, письмовий стіл 4, стілець 4, табурет 3, пляшка 3, сумочка/портфель 3, картина/рамка 2, холодильник, смітник, диван, миска/таз, чашка |
| `yolo26m-objv1-150` | шафа/полиця 4, стілець 3, диван 3, табурет 2, лампа, холодильник, смітник, журнальний столик, картина/рамка, телевізор, письмовий стіл, сумочка, обідній стіл |
| `rfdetr_medium` | стілець 6, диван 2, обідній стіл 2, холодильник, телевізор, мікрохвильовка, ваза |

Більше детекцій не означає вищу точність: це одне фото без розмітки, серед рамок є хибні. Оцінки різних моделей напряму не порівнюються.

**D-FINE Medium** (`dfine_m_obj365`): знаходить найбільше дрібних речей (пляшки, чашка, миска, лампа на вікні). Помилки: килим названо табуретом, телевізор — картиною, кухонну стійку — письмовим столом.

![D-FINE Medium, 365 класів](docs/images/cabin_dfine_m_obj365.jpg)

**YOLO26m Objects365** (`yolo26m-objv1-150`): рамок менше, зате телевізор, обідній і журнальний столики названо правильно. Пропущено пляшки та дві лампи; крісло названо диваном.

![YOLO26m, 365 класів](docs/images/cabin_yolo26m-objv1-150.jpg)

**RF-DETR Medium** (`rfdetr_medium`): лише 80 класів COCO, тому ламп, шаф і смітника немає, а табурети названо стільцями.

![RF-DETR Medium, 80 класів](docs/images/cabin_rfdetr_medium.jpg)

Час на панелі зображень — це один окремий запуск; для порівняння використовуйте таблицю вище.

Повторити (для інших моделей замініть `--model`, `--classes` і `--save`; моделі отримують у кроках 2 і 6):

```bash
~/onnx-env/bin/python main.py --model models/dfine_m_obj365.onnx --classes config/objects365_dfine_uk.names --runtime onnxruntime --device cuda --conf 0.4 --source docs/images/cabin.jpg --headless --save output_cabin.jpg
```

Фото: [«lockwood cabin interior»](https://www.flickr.com/photos/wwworks/9536149248), автор [woodleywonderworks](https://www.flickr.com/people/wwworks/), ліцензія [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), з набору Open Images V7. Зміни: додано рамки, підписи й панель.

***

## Збірка OpenCV 5.1 із сирців (WSL2 ARM64, ONNX Runtime)

### Способи встановлення

| Спосіб | Що дає | Обмеження | Коли брати |
| :----- | :----------- | :-------- | :--------- |
| `pip install opencv-python` | готовий модуль Python | без CUDA; GStreamer зазвичай вимкнений; немає C++ заголовків; **без ONNX Runtime** (`ONNX Runtime: NO`) | швидкий прототип |
| `apt install libopencv-dev` | C++ пакети дистрибутива | версія дистрибутива, часто 4.x | не потрібні нові можливості |
| **збірка з сирців** | потрібна версія та набір бекендів | тривала збірка; залежності ставляться вручну | **GStreamer, ONNX Runtime, CUDA** |

> Власну збірку не змішую з пакетом `opencv-python` в одному середовищі: пакет із PyPI може перекрити кастомну бібліотеку.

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

У кінці `cmake.log` має бути рядок `Generating done`. Лише після цього запускаю збірку та встановлення:

```bash
cmake --build build-ort            # якщо бракує пам'яті або процес отримує Killed: додаю -j4 або -j2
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

`BUILD_LIST` не задаю — він обмежує набір модулів. Після видалення каталогу `build-ort` передаю всі прапорці повторно.

### 4. Перевірка збірки

```bash
cd /tmp
python3 -c "import cv2; print(cv2.__version__, cv2.__file__)"
python3 -c "import cv2; print(cv2.getBuildInformation())" \
  | grep -A10 -E "Video I/O|GUI|ONNX Runtime"
ls /usr/local/include/opencv5/opencv2/videoio.hpp
```

У виводі шукаю `ONNX Runtime: YES`. Саме цей рядок, а не наявність константи `cv2.dnn.ENGINE_ORT`, показує, що ORT справді вбудовано: константа є навіть у pip wheels без ORT.

Якщо під час запуску Python з'явиться `libonnxruntime.so: cannot open shared object file`, додаю шлях до `lib` зі збірки ORT (версія ORT у нашій збірці `1.25.1`, перевіряю командою `ls ~/build-ort/3rdparty/onnxruntime/`):

```bash
export LD_LIBRARY_PATH=~/build-ort/3rdparty/onnxruntime/onnxruntime-linux-aarch64-1.25.1/lib:$LD_LIBRARY_PATH
```

### 5. Інші пристрої (довідково)

* **Raspberry Pi (64 біт):** ті самі кроки, компіляція з `-j2`. Для CSI-камери додаю пакет `gstreamer1.0-libcamera`.
* **Jetson:** для CUDA-рушія OpenCV додаю `-DWITH_CUDA=ON -DWITH_CUDNN=ON -DOPENCV_DNN_CUDA=ON` (потрібні CUDA, cuDNN і `opencv_contrib`; конфігурація для OpenCV 5.1 на Jetson тут окремо не перевірялася). Рушій `ENGINE_OPENCV` у 5.1 цілі обчислень не підтримує (див. «Чому GPU та NPU не задіяні у WSL2»), тож чи працюватиме CUDA-бекенд DNN у цій версії, треба перевірити.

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
> У WSL2 такий потік відкривається через `CAP_FFMPEG` за адресою `http://IP_WINDOWS:8090/video` (IP хоста Windows повертає `ip route show default`). Оскільки потік не має пароля, порт у публічних мережах не відкриваю.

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
2. У режимі **`640×480`** `YUYV` теоретично вкладається у смугу USB 2.0 (`18,4 МБ/с` проти `24,6 МБ/с`), але в нашому випадку при прокиданні через **`usbipd-win` + `vhci_hcd`** він давав помилки `corrupted data` і видимі лише верхні ~10–60 % кадру. Найімовірніше, причина у віртуалізованому USB-тракті, але точну причину не з'ясовано (перевірку через `v4l2-ctl --stream-mmap` для `YUYV` не проводили); з `MJPG` проблема зникла.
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

Це оцінки першого порядку: вони не враховують джиттер і конкуренцію за ядра CPU. Якщо інференс (`~57 мс` лише `forward` для `yolov8n` INT8 + `ort` на `NB1042`, див. нижче) повільніший за інтервал камери (`33,3 мс` при `30 FPS`), використовую **`--threaded`**: фоновий потік вичитує кадри й зберігає лише останній, тож черга $L_q$ не розростається до 1–3 с.

***

## Чому сімейство YOLO і чому `YOLO26`

**Чому YOLO:**

* **Простий вихід:** один тензор `(1, 4+C, N)`, тож один декодер працює для YOLOv8, YOLO11 і YOLO26. NMS виконується поза графом (`cv2.dnn.NMSBoxes`, class-aware).
* **Сумісність:** той самий ONNX працює в `cv2.dnn` і `onnxruntime`, на CPU і GPU, у FP32 та INT8.
* **Зручний вхід для камери `640×480`:** `letterbox` до `640×640` додає лише по `80 px` зверху й знизу, без масштабування кадру.
* **Різні розміри й набори класів:** від `n` до `x`; 80 класів COCO, 365 Objects365 (YOLO26) або 601 Open Images (YOLOv8).

**Чому YOLO26:** за даними Ultralytics вона точніша за YOLOv8 того самого розміру і водночас легша:

| Розмір | mAP 50–95: YOLOv8 → YOLO26 | Параметри, млн | GFLOPs |
| :----: | :------------------------: | :------------: | :----: |
| `n` | `37,3 → 40,9` | `3,2 → 2,4` | `8,7 → 5,5` |
| `s` | `44,9 → 48,6` | `11,2 → 9,5` | `28,6 → 20,9` |
| `m` | `50,2 → 53,1` | `25,9 → 20,4` | `78,9 → 68,4` |

Джерело: таблиці COCO val, вхід `640×640`, у документації [YOLO26](https://docs.ultralytics.com/models/yolo26/) і [YOLOv8](https://docs.ultralytics.com/models/yolov8/); у цьому проєкті mAP не вимірювався. Менше GFLOPs не означає пропорційно швидше: на `Ryzen 7 3800X` `yolo26n` і `yolov8n` у FP32 майже рівні (`cv2.dnn`: `23,3` і `24,5 мс`).

**Яку модель брати:**

| Задача | Модель |
| :----- | :----- |
| GPU, 80 класів COCO | `yolo26m` |
| GPU, побутові предмети (365 класів) | `yolo26m-objv1-150` або `dfine_m_obj365` |
| Лише CPU | `yolo26n` (на ARM не вимірювалася) |
| Потрібна ліцензія Apache-2.0 | `rfdetr_medium` або `dfine_m_obj365` |

Без `--model` програма `main.py` запускає `yolo26m`. Команди запуску — у кроці 6.

* **Формат виходу YOLO26.** Модель має дві голови. `export_yolo.py` бере стандартну, `(1, 84, 8400)` із зовнішнім NMS; потрібен `ultralytics>=8.4.248`. Вихід без NMS `(1, N, 6)` (`nms=False`, а також YOLOv10) не підтримується: декодер зупиниться з помилкою.
* **Перевірено** експорт, INT8 і запуск: YOLOv8n, YOLO11n, YOLO26n, YOLO26m. `yolo26m-objv1-150` перевірено лише у FP32.
* **Чому далі багато `YOLOv8`.** Розділ «Результати» виміряно на моделях YOLOv8 до появи YOLO26 у проєкті; ці числа не можна переносити на YOLO26.
* **Ліцензія.** Код і ваги Ultralytics поширюються за **AGPL-3.0**; для комерційного або закритого застосування умови треба переглянути. Альтернатива в цьому проєкті — RF-DETR і D-FINE (Apache-2.0).

## Структура проєкту

```text
yolo_opencv_onnx/
├── main.py                      # Запуск детекції (камера / файл / фото / RTSP)
├── run.txt                      # Готові команди запуску
├── config/
│   ├── coco80.names             # 80 класів COCO
│   ├── coco80_uk.names          # Ті самі 80 класів українською
│   ├── objects365.names         # 365 класів Objects365 (англійською)
│   ├── objects365_uk.names      # Ті самі 365 класів українською
│   ├── objects365_dfine.names   # 365 класів у порядку D-FINE (і objects365_dfine_uk.names)
│   └── open-images.names        # 601 клас Google Open Images V7
├── docs/images/                 # Фото й результати для розділу «Приклад»
├── models/                      # *.onnx та *.meta.json (створюються скриптами)
├── data/
│   ├── calib/                   # Кадри для калібрування INT8
│   ├── eval/                    # ОКРЕМІ кадри для перевірки точності (не з calib!)
│   └── samples/                 # Тестові фото/відео
├── src/
│   ├── capture.py               # V4L2 MJPG, FFmpeg subprocess, GStreamer, файли/RTSP, ThreadedCapture
│   ├── preprocess.py            # letterbox + blobFromImage (спільний для калібрування й інференсу)
│   ├── detectors/
│   │   ├── __init__.py          # create_detector(): поєднує сімейство моделі з рушієм
│   │   ├── base.py              # Спільне: Detection, BaseDetector, назви класів, .meta.json
│   │   ├── yolo.py              # Сімейство YOLO: YOLOv8, YOLO11, YOLO26 (з NMS)
│   │   ├── detr.py              # Сімейство DETR: RF-DETR, D-FINE (без NMS)
│   │   └── runtime.py           # Рушії: cv2.dnn (auto/opencv/ort) і onnxruntime (cpu/cuda)
│   ├── metrics.py               # recall/precision/IoU між наборами детекцій
│   └── draw.py                  # Малювання боксів, міток і HUD
├── scripts/
│   ├── inspect_opencv_dnn.py    # Що вміє наша збірка OpenCV і який engine буде обрано
│   ├── export_yolo.py           # .pt -> статичний ONNX (лише export-env)
│   ├── fetch_detr.py            # Готові RF-DETR / D-FINE ONNX -> models/
│   ├── fetch_calib_coco128.py   # COCO128: 96 кадрів у calib + 32 у eval
│   ├── collect_calib.py         # Додаткові кадри з нашої камери
│   ├── quantize_onnx.py         # Static INT8 (QDQ), dynamic INT8, FP16; захист голови
│   └── benchmark.py             # Швидкість + точність (recall/precision/IoU) для моделей і рушіїв
└── tests/test_pipeline.py       # Тести препроцесингу, декодера, NMS, вибору engine, захисту голови
```

***

## Покроковий запуск (WSL2 `aarch64`)

### Крок 0. Два середовища Python (розгортання)

Потрібні **два окремі** віртуальні середовища. Причина: пакет `ultralytics` тягне `torch` і `opencv-python` з PyPI. Якщо поставити його туди, де працює наш `cv2`, pip wheel **перекриє власну збірку OpenCV 5.1**.

| Середовище | Для чого | Як бачить OpenCV | Що в ньому |
| :--------- | :------- | :--------------- | :--------- |
| `~/onnx-env` | запуск `main.py`, квантизація, benchmark, тести | **наш** `cv2` із системи (`--system-site-packages`) | `onnx`, `onnxruntime` |
| `~/export-env` | лише `scripts/export_yolo.py` | свій `opencv-python` з PyPI (він тут не заважає) | `ultralytics`, `torch`, `onnx`, `onnxslim` |

**0.1. `onnx-env` з доступом до нашого `cv2`:**

```bash
sudo apt install -y python3-venv python3-numpy
python3 -m venv --system-site-packages ~/onnx-env   # прапорець потрібен, щоб бачити наш cv2
source ~/onnx-env/bin/activate
pip install -r requirements-runtime.txt             # це onnx + onnxruntime + sympy
```

**0.2. Обов'язкова перевірка** (після встановлення):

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
| `ModuleNotFoundError: cv2` | середовище створено іншим `python3`, ніж той, для якого `cmake --install` поставив `cv2` | `python3 -c "import cv2"` поза venv; перестворюю venv тим самим `python3`; тимчасово `export PYTHONPATH=/usr/local/lib/python3.X/dist-packages` |
| `numpy` лежить у `~/onnx-env/lib/...` і `cv2` падає з `numpy.core.multiarray failed to import` | pip підтягнув інший `numpy`, ніж той, з яким зібрано `cv2` | `pip uninstall numpy` (у venv), далі `pip install -r requirements-runtime.txt` повторно; `numpy` лишається системним |
| `OpenCV зібрано з ONNX Runtime: False` | `-DWITH_ONNXRUNTIME=ON` не було або `cv2` береться не наш (pip wheel) | розділ «Перевірка збірки» вище; `cv2.__file__` має вказувати на нашу збірку |
| `libonnxruntime.so: cannot open shared object file` | не знайдено бібліотеку ORT, яку вбудовано в OpenCV | `LD_LIBRARY_PATH`, див. розділ «Перевірка збірки»; щоб не вводити щоразу, додаю `export` у кінець `~/onnx-env/bin/activate` |
| краш при `--runtimes opencv onnxruntime` разом із `--dnn-engine ort` | у процесі завантажено дві різні копії ONNX Runtime (вбудована в OpenCV і з pip) | запускаю `benchmark.py` двічі: окремо для `opencv` і окремо для `onnxruntime` |

> **Що перевірено.** У тестовому середовищі (Linux x86_64, Python 3.13) `python3 -m venv --system-site-packages` + `pip install onnx onnxruntime` залишив системні `cv2` і `numpy` на місці. Wheels `onnxruntime` та `onnx` для `aarch64` + `cp314` існують на PyPI. Розкладка Debian/Ubuntu `/usr/local/lib/python3.X/dist-packages` і сам ARM-ноутбук напряму не перевірялися: тому потрібна перевірка 0.2.

**0.3. `export-env` (потрібен лише для кроку 2):**

```bash
python3 -m venv ~/export-env                        # БЕЗ --system-site-packages
~/export-env/bin/pip install --upgrade pip
~/export-env/bin/pip install -r requirements-export.txt
```

PyPI має wheel `torch` для `aarch64` + `cp314`. Якщо ця комбінація виявиться непідтримуваною, модель можна експортувати на будь-якій іншій машині: до решти кроків потрібен лише файл `models/yolov8n.onnx`.

### Крок 1. Перевірка збірки OpenCV 5.1

```bash
python scripts/inspect_opencv_dnn.py          # з активованим onnx-env
```

Скрипт показує константи `ENGINE_*`, секції `Video I/O` та `ONNX Runtime` зі збірки і те, який рушій буде обрано для `auto`, `opencv` та `ort`.

Як працюють `--dnn-engine` у цьому проєкті:

| Значення | Що відбувається |
| :------- | :-------------- |
| `auto` (за замовчуванням) | `ENGINE_AUTO`: у OpenCV 5.1 це `ENGINE_OPENCV` (власний рушій OpenCV). Для FP32 швидкий, але **INT8 на ARM на ньому у 2–3× повільніший за FP32** (розділ «Результати», п. 3.4): для INT8 потрібен `--dnn-engine ort` |
| `opencv` | `ENGINE_OPENCV` (у 5.0 — `ENGINE_NEW`) |
| `ort` | `ENGINE_ORT`; **помилка**, якщо OpenCV зібрано без ONNX Runtime. Інакше OpenCV мовчки перейшов би на `ENGINE_OPENCV` з одним WARN у stderr |

### Крок 2. Експорт YOLO у ONNX

```bash
~/export-env/bin/python scripts/export_yolo.py --model yolo26m.pt     # основна модель
~/export-env/bin/python scripts/export_yolo.py --model yolov8n.pt     # потрібна для прикладів кроків 4–6
```

Типові параметри: `--imgsz 640 --opset 17`. Результат: `models/<назва>.onnx` і `models/<назва>.meta.json` (форма входу, число класів, версія Ultralytics). Нічого зайвого в корені проєкту не лишається: ваги завантажуються в тимчасову папку. `--keep-weights` зберігає `.pt` у `models/weights/`.

Швидший варіант: менша модель (`--model yolo26n.pt`) або менший вхід (`--model yolo26n.pt --imgsz 320 --output models/yolo26n_320.onnx`). Розмір входу зафіксовано в моделі; `main.py` бере його з моделі, а `--imgsz`, що суперечить моделі, дає зрозумілу помилку.

### Крок 3. Калібрувальні та перевірні кадри

Кадри з однієї кімнати дають вузьке уявлення про діапазони активацій: камера бачить 2–5 класів із 80. Тому базовий набір беремо з COCO128:

```bash
python scripts/fetch_calib_coco128.py          # 96 кадрів -> data/calib, 32 -> data/eval
```

Додаємо кадри з камери або зображення, близькі до нашої цільової сцени: кадри з камери збирає скрипт нижче (вікно: `SPACE` — зберегти; `--auto` — зберігати кожні `--interval` с; `--headless` — без вікна), а готові зображення достатньо скопіювати в `data/calib/`:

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

Для `minmax`-калібрування беруться $x_{\min}, x_{\max}$ — найменше й найбільше значення тензора на калібрувальних кадрах (скаляри на тензор, $x_{\min} \le 0 \le x_{\max}$: ONNX Runtime розширює діапазон до нуля, щоб нуль представлявся точно). Тоді масштаб $s = (x_{\max} - x_{\min}) / (q_{\max} - q_{\min})$. Один викид розтягує діапазон і збільшує похибку округлення для решти значень, тому для чутливих моделей пробуємо `percentile` або `entropy`.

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

Чотири прапорці `--mode static --format qdq --weight-type qint8 --activation-type quint8` збігаються зі значеннями за замовчуванням; їх залишено явними для наочності. Невказані параметри теж мають значення за замовчуванням: `--calib-method minmax`, `--protect tail`, `--max-calib 64`. `--weight-type qint8` дає симетричні ваги; `--activation-type quint8` — активації `uint8`. Чи швидший `qint8` для активацій на нашому CPU, покаже лише `benchmark.py`.

Захист голови (`--protect`):

| Значення | FP32 лишається | Коли |
| :------- | :------------- | :--- |
| `tail` (за замовчуванням) | усе між фінальними Conv і виходом: DFL (`Reshape → Transpose → Softmax → Conv`), декодування боксів, `Sigmoid` класів (24 вузли у YOLOv8n) | базовий вибір |
| `tail+final` | те саме + фінальні Conv cls/box | якщо точність надто просіла |
| `none` | нічого | лише для експерименту |

Перевірено на реальній YOLOv8n: **без захисту `Sigmoid` класів квантизувався й усі оцінки класів ставали `0.0`** (нуль детекцій), тому захист обов'язковий. Правило пошуку хвоста: йдемо назад від виходів графа й зупиняємось на Conv/MatMul/Gemm із більш ніж одним вихідним каналом. DFL-Conv має один вихідний канал (ваги `1×16×1×1`), тому лишається у хвості. Для архітектур, відмінних від YOLOv8/11, дивлюсь `--list-nodes`.

Корисні параметри: `--calib-method minmax|entropy|percentile` (`percentile`/`entropy` потребують багато RAM, тому `--max-calib 16`), `--activation-type quint8|qint8` (що швидше на A76 з `SDOT`, показує тільки `benchmark.py`), `--format qdq|qoperator`.

Інші режими, з чесними застереженнями:

```bash
python scripts/quantize_onnx.py --input models/yolov8n.onnx --mode dynamic   # без калібрування; для YOLO зазвичай повільніше/гірше за static
pip install onnxconverter-common && python scripts/quantize_onnx.py --input models/yolov8n.onnx --mode fp16   # зменшує файл; на більшості CPU швидкості не додає
```

**Додатковий приклад: `yolo26m`.** Команда така сама; скрипту потрібен пакет `sympy` (є в `requirements-runtime.txt`):

```bash
~/onnx-env/bin/python scripts/quantize_onnx.py --input models/yolo26m.onnx --output models/yolo26m_int8.onnx --calib-dir data/calib
```

Результат: `78,2 → 20,5 МБ`, у FP32 лишилося 19 вузлів голови. Швидкість і точність — у кроці 5.

Режими `dynamic` і `fp16` у цьому проєкті **не перевірялись** на швидкість і точність; рекомендований шлях — `static`.

### Крок 5. Порівняння FP32 та INT8 (швидкість і точність)

Опис метрик (їх виводить `benchmark.py`):

| Символ | Зміст | Форма | Діапазон |
| :----- | :---- | :---- | :------- |
| $A, B$ | два прямокутники: рамка з еталона та рамка, яку знайшла модель | $[x_1, y_1, x_2, y_2]$, пікселі | $x_1 < x_2$, $y_1 < y_2$ |
| $\mathrm{IoU}$ | перетин поділити на об'єднання | скаляр | $[0, 1]$ |
| $TP$ | правильно знайдені об'єкти: клас збігся і $\mathrm{IoU} \ge 0{,}5$ | ціле | $0 \ldots \min(N_{ref}, N_{cur})$ |
| $N_{ref}$ | скільки об'єктів є насправді (кількість об'єктів в еталоні) | ціле | $\ge 0$ |
| $N_{cur}$ | скільки об'єктів знайшла модель | ціле | $\ge 0$ |
| $FP$ | **false positive**, хибне спрацювання: модель показала рамку, а такого об'єкта там немає (або клас хибний) | ціле | $0 \ldots N_{cur}$ |
| $FN$ | **false negative**, пропуск: об'єкт є, а модель його не знайшла | ціле | $0 \ldots N_{ref}$ |

$$\mathrm{IoU}(A,B) = \frac{|A \cap B|}{|A \cup B|}, \qquad \text{recall} = \frac{TP}{N_{ref}} = \frac{TP}{TP + FN}, \qquad \text{precision} = \frac{TP}{N_{cur}} = \frac{TP}{TP + FP}$$

* **Recall (повнота)** — яку частку наявних об'єктів модель знайшла. Його знижують пропуски ($FN$).
* **Precision (точність)** — яка частка знайденого правильна. Її знижують хибні спрацювання ($FP$).

**Recall і precision конкурують.** Їх обидва змінює поріг впевненості `--conf`, але зазвичай у різні боки:

* **нижчий поріг** — модель показує й сумнівні рамки: менше пропусків, але більше хибних спрацювань;
* **вищий поріг** — лишаються тільки впевнені рамки: менше хибних спрацювань, але більше пропусків.

Тому поріг обирають за ціною помилки: якщо небезпечніше пропустити об'єкт (охорона, безпека), його знижують; якщо дорожча хибна тривога, підвищують. Зміна порога лише пересуває баланс; покращити обидві метрики разом може краща модель або якісніше зображення.

> **Що є еталоном у `benchmark.py`.** Розмічених людиною фото скрипт не використовує: замість справжньої кількості об'єктів він бере детекції першої моделі зі списку `--models`. Тому його recall і precision показують, наскільки моделі збігаються між собою, а не справжню точність.

```bash
# опція A: рушій cv2.dnn (на нашій збірці — ENGINE_ORT)
python scripts/benchmark.py --models models/yolov8n.onnx models/yolov8n_int8.onnx \
  --images data/eval --runtimes opencv --dnn-engine ort --runs 30
# опція B: той самий тест на прямому onnxruntime (окремим запуском, див. таблицю несправностей)
python scripts/benchmark.py --models models/yolov8n.onnx models/yolov8n_int8.onnx \
  --images data/eval --runtimes onnxruntime --runs 30
```

Перша модель — еталон. Колонки: `mean/p50/p95 мс` (лише `forward`), `recall`, `prec`, `mIoU`, `|Δs|` (середня різниця оцінок), `box px` (середня похибка координат у впевнених кандидатів), `cls Δ` (максимальна різниця оцінок класів). Раніше використовувалась косинусна схожість усього тензора, але вона майже не реагує на оцінки класів (0…1) на тлі координат (0…640 px), тому її замінено.

**Додатковий приклад: `yolo26m`** (`Ryzen 7 3800X`, 32 кадри `data/eval`, 10 прогонів на варіант; recall і precision — відносно FP32, а не розмітки):

```bash
~/onnx-env/bin/python scripts/benchmark.py --models models/yolo26m.onnx models/yolo26m_int8.onnx \
  --images data/eval --runtimes opencv onnxruntime --runs 10 --warmup 2
```

| Рушій | FP32, мс | INT8, мс | INT8: recall / precision |
| :---- | :------: | :------: | :----------------------: |
| `cv2.dnn/auto` | `168,0` | `668,4` | `0,903` / `0,960` |
| `onnxruntime` (CPU) | `129,8` | `121,3` | `0,769` / `0,929` |

На цьому CPU INT8 для `yolo26m` не вартий втрати точності: виграш лише в `onnxruntime` і лише близько `7 %`. На ARM `yolo26m` не вимірювалася.

> **Який рушій обирати.** На `Snapdragon 8cx Gen 2` виміряно: INT8 на `--dnn-engine ort` швидший за INT8 на `auto` у 7,6–10,4×, а `auto` на INT8 повільніший за власний FP32 у 2,07–2,67× (розділ «Результати», п. 3.1 і 3.5). Для FP32 найкращий рушій залежить від моделі й машини (там само, п. 3.1 і 4.1). Обидва рушії порівнюю на кожному новому пристрої.

### GPU NVIDIA (x86_64 WSL2, `--device cuda`)

Працює лише з `--runtime onnxruntime`: OpenCV зібрано без CUDA. Пакет `onnxruntime-gpu` замінює CPU-пакет `onnxruntime` (обидва дають модуль `onnxruntime`), бібліотеки CUDA/cuDNN ставляться з pip, CUDA Toolkit не потрібен:

```bash
~/onnx-env/bin/pip uninstall -y onnxruntime
~/onnx-env/bin/pip install "onnxruntime-gpu[cuda,cudnn]==1.26.0"   # остання версія під CUDA 12
```

`onnxruntime-gpu` 1.27+ зібрані під CUDA 13 і потребують драйвера NVIDIA ≥ 580 (у Windows); з драйвером 560 (CUDA 12.6) працює 1.26.0. Для GPU модель конвертую у **FP16**, а не INT8: QDQ INT8 на CUDA EP повільніший за FP32.

```bash
python scripts/quantize_onnx.py --input models/yolov8s.onnx --output models/yolov8s_fp16.onnx --mode fp16
python main.py --model models/yolov8s_fp16.onnx --source /dev/video0 --runtime onnxruntime --device cuda --threaded
```

#### CPU vs GPU, FP32, усі моделі

Стенд: AMD Ryzen 7 3800X (8 ядер / 16 потоків), NVIDIA RTX 3060 12 ГБ (драйвер 560.94), WSL2, `onnxruntime-gpu` 1.26.0, вхід 640×640, batch 1. CPU: ORT, усі потоки (`--threads 0`). CUDA EP за замовчуванням: `use_tf32=1`, `cudnn_conv_algo_search=EXHAUSTIVE`.

Три способи виміру GPU:

* **E2E** — `benchmark.py --device cuda --runs 200` (як у `main.py`): вхід і вихід копіюються між CPU та GPU при кожному виклику `session.run`.
* **GPU** — IOBinding: вхід і вихід лишаються у відеопам'яті, час від запуску до `synchronize_outputs()`.
* **GPU + граф** — те саме з `enable_cuda_graph=1`: весь граф запускається одним викликом CUDA Graph.

Пік FP32 RTX 3060 — **12,74 TFLOPS** (3584 ядра × 2 FLOP за FMA × 1,777 ГГц boost за специфікацією). Для GeForce Ampere щільний TF32 на тензорних ядрах має той самий пік, тому TF32 його не підвищує. FLOPs порахував за Conv-шарами ONNX-графа; вони збігаються з цифрами Ultralytics. «% піку» = FLOPs / час / 12,74 TFLOPS.

| Модель | GFLOPs | CPU, мс | GPU E2E, мс | Прискорення E2E | % піку (E2E) | GPU, мс | % піку (GPU) | GPU + граф, мс | % піку (граф) |
| :----- | -----: | ------: | ----------: | --------------: | -----------: | ------: | -----------: | -------------: | ------------: |
| `yolov8n` | 8,7 | 31,8 | 9,1 | 3,5× | 7,5 % | 7,1 | 9,6 % | 4,4 | 15,5 % |
| `yolov8s` | 28,6 | 68,5 | 10,1 | 6,8× | 22,2 % | 9,0 | 24,9 % | 7,4 | 30,3 % |
| `yolov8s-oiv7` | 29,7 | 76,8 | 15,3 | 5,0× | 15,3 % | 9,1 | 25,6 % | 8,0 | 29,1 % |
| `yolov8x` | 257,8 | 424,1 | 45,5 | 9,3× | 44,5 % | 44,6 | 45,3 % | 42,6 | 47,5 % |

Висновки:

* **Малі моделі не завантажують GPU.** У `yolov8n` навіть без копіювань ~7 мс — це майже фіксована ціна запуску сотень окремих CUDA-ядер; у WSL2 кожен запуск дорожчий через паравіртуалізацію GPU. CUDA Graph прибирає ці витрати: `yolov8n` прискорюється з 7,1 до 4,4 мс, а `yolov8x` майже не змінюється (42,6 мс), бо там домінують самі обчислення.
* **`yolov8s-oiv7` втрачає час на копіювання виходу**: тензор `1×605×8400` float32 — це 20 МБ на кадр проти 2,8 МБ у COCO-моделей. Тому в E2E вона на 5 мс повільніша за `yolov8s`, хоча на GPU вони рівні.
* **Стеля ~45–48 % піку** для `yolov8x` типова для згорткових мереж із batch 1 у FP32. Решта: обмеження пропускною здатністю пам'яті (360 ГБ/с), неповні хвилі SM на малих картах ознак, неконволюційні шари (SiLU, Concat, Upsample). FP16 (`--mode fp16`) задіює тензорні ядра FP16: з ними `yolov8s` — 8,7 мс E2E за тих самих детекцій.
* **CPU досягає 0,27–0,61 TFLOPS.** Прискорення GPU зростає з розміром моделі: від 3,5× для `yolov8n` до 9,3× для `yolov8x`.

### Крок 6. Запуск у реальному часі

```bash
# Основний режим: V4L2 MJPG + ENGINE_ORT + фоновий читач кадрів
python main.py --model models/yolov8n_int8.onnx --source /dev/video0 --engine v4l2 --dnn-engine ort --threaded

# Найшвидший виміряний режим на NB1042 (розділ «Результати», п. 3.1): onnxruntime напряму, 4 потоки
python main.py --model models/yolov8n_int8.onnx --source /dev/video0 --engine v4l2 --runtime onnxruntime --threads 4 --threaded

# Резервні рушії захоплення
python main.py --model models/yolov8n.onnx --engine ffmpeg --dnn-engine ort --threaded
python main.py --model models/yolov8n.onnx --engine gstreamer --dnn-engine ort

# Одне фото без камери (headless) + підсумок часу інференсу
python main.py --model models/yolov8n.onnx --source data/samples/bus.jpg --headless --save output_test.jpg

# Відеофайл, запис результату (FPS запису береться з реальної швидкості), RTSP
python main.py --model models/yolov8n_int8.onnx --source video.mp4 --headless --record output_test.mp4
python main.py --model models/yolov8n.onnx --source rtsp://USER:PASS@IP:554/stream
```

Тестове фото: `curl -L -o data/samples/bus.jpg https://github.com/ultralytics/assets/releases/download/v0.0.0/bus.jpg`.

#### Аргументи `main.py`

Усі аргументи необов'язкові. Актуальний список: `python main.py --help`.

| Аргумент | За замовчуванням | Значення | Опис |
| :------- | :--------------- | :------- | :--- |
| **Модель і детекція** | | | |
| `--model` | `models/yolo26m.onnx` | шлях | Модель `.onnx` |
| `--classes` | `config/coco80.names` | шлях | Файл назв класів; **має відповідати моделі**, інакше підписи хибні |
| `--conf` | `0.25` | `0…1` | Поріг впевненості: слабші детекції відкидаються |
| `--iou` | `0.45` | `0…1` | Поріг перекриття для NMS; менше значення прибирає більше рамок-дублікатів. DETR його не використовує |
| `--imgsz` | з моделі | ціле | Розмір входу; зазвичай не потрібен, при розбіжності з моделлю — помилка |
| **Джерело кадрів** | | | |
| `--source` | `/dev/video0` | камера, відео, фото, RTSP | Звідки брати кадри |
| `--engine` | `v4l2` | `v4l2`, `ffmpeg`, `gstreamer` | Рушій захоплення для `/dev/video*` |
| `--width`, `--height` | `640`, `480` | пікселі | Розмір кадру камери |
| `--fps` | `30` | ціле | Бажана частота камери |
| `--pixel-format` | `mjpg` | `mjpg`, `yuyv`/`raw`, `none` | Формат камери; у WSL2 + `usbipd` потрібен `mjpg` |
| `--flip` | `none` | `none`, `h`, `v`, `both` | Віддзеркалення до інференсу: `h` — по горизонталі, `v` — по вертикалі, `both` — поворот на 180° |
| `--threaded` | вимкнено | прапорець | Фонове читання останнього кадру, прибирає лаг при повільному інференсі |
| **Обчислення** | | | |
| `--runtime` | `opencv` | `opencv`, `onnxruntime` | `cv2.dnn` або прямий пакет `onnxruntime` |
| `--dnn-engine` | `auto` | `auto`, `opencv`, `ort` | Рушій `cv2.dnn` (крок 1); ігнорується для `--runtime onnxruntime` |
| `--device` | `cpu` | `cpu`, `cuda` | Лише для `--runtime onnxruntime`; `cuda` потребує `onnxruntime-gpu` |
| `--threads` | `0` | ціле | CPU-потоки, `0` — за замовчуванням рушія |
| `--warmup` | `2` | ціле | Прогрівальні інференси, у статистику не входять |
| **Вивід** | | | |
| `--headless` | вимкнено | прапорець | Без вікна, результати друкуються в термінал |
| `--max-frames` | `0` | ціле | Зупинитися після N кадрів, `0` — без ліміту |
| `--save` | — | шлях | Зберегти **останній** оброблений кадр |
| `--record` | — | шлях | Записати відео з рамками |

Вихід: `q` у вікні або `Ctrl+C` у терміналі.

#### Приклади: YOLO26 і GPU

Файли моделей у git не зберігаються, спершу експортуйте їх (крок 2):

```bash
~/export-env/bin/python scripts/export_yolo.py --model yolo26m.pt
~/export-env/bin/python scripts/export_yolo.py --model yolo26m-objv1-150.pt
```

| Модель | Набір даних | Класів | Файл назв |
| :----- | :---------- | :----: | :-------- |
| `yolo26m.onnx` | COCO | 80 | `config/coco80.names` або `config/coco80_uk.names` (українською) |
| `rfdetr_medium.onnx` | COCO | 80 | `config/coco80.names` або `config/coco80_uk.names` |
| `dfine_m_obj365.onnx` | Objects365 | 365 | `config/objects365_dfine.names` або `config/objects365_dfine_uk.names` (**інший порядок**, ніж `objects365.names`) |
| `yolo26m-objv1-150.onnx` | Objects365 | 365 | `config/objects365.names` або `config/objects365_uk.names` (українською) |
| `yolov8s-oiv7.onnx` | Google Open Images V7 | 601 | `config/open-images.names` |

```bash
# YOLO26m, 80 класів COCO, CPU
~/onnx-env/bin/python main.py --model models/yolo26m.onnx --runtime onnxruntime --threaded --flip h --conf 0.15

# YOLO26m, 80 класів COCO, GPU NVIDIA
~/onnx-env/bin/python main.py --model models/yolo26m.onnx --runtime onnxruntime --device cuda --threaded --flip h --conf 0.15

# YOLO26m, 365 класів Objects365, GPU, англійські підписи
~/onnx-env/bin/python main.py --model models/yolo26m-objv1-150.onnx --classes config/objects365.names --runtime onnxruntime --device cuda --threaded --flip h --conf 0.15

# YOLO26m, 365 класів Objects365, GPU, українські підписи
~/onnx-env/bin/python main.py --model models/yolo26m-objv1-150.onnx --classes config/objects365_uk.names --runtime onnxruntime --device cuda --threaded --flip h --conf 0.15

# YOLOv8s, 601 клас Google Open Images, GPU
~/onnx-env/bin/python main.py --model models/yolov8s-oiv7.onnx --classes config/open-images.names --runtime onnxruntime --device cuda --threaded --flip h

# Одне фото з українськими підписами, без вікна
~/onnx-env/bin/python main.py --model models/yolo26m-objv1-150.onnx --classes config/objects365_uk.names --runtime onnxruntime --device cuda --source data/samples/bus.jpg --headless --save output_test.jpg
```

**Камера дає 20 FPS замість 30.** При ввімкненому `exposure_dynamic_framerate` камера може сама знижувати частоту заради довшої витримки. Вимкнення повернуло 30 FPS (виміряно: `20,0 → 30,0 FPS`), але кадр став темнішим. Після перепідключення камери налаштування може скинутися:

```bash
v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0
```

**Наскрізна швидкість** (`Ryzen 7 3800X` + `RTX 3060`, жива камера `640×480`, FP32, `onnxruntime`, по одному запуску):

| Модель | Пристрій | Інференс, мс | FPS |
| :----- | :------- | :----------: | :-: |
| `yolo26m` | CPU | `136,4` | `6,4` |
| `yolo26m` | RTX 3060 | `17,6` | `28,5` |
| `yolo26m-objv1-150` | RTX 3060 | `20,3` | `26,8` |

#### RF-DETR і D-FINE (родина DETR)

Трансформерні детектори без NMS з ліцензією **Apache-2.0**. Готові ONNX-моделі завантажує скрипт (версії зафіксовано, SHA-256 перевіряється); середовище `export-env` не потрібне:

```bash
python scripts/fetch_detr.py --model rfdetr_medium      # 80 класів COCO; є також rfdetr_nano, rfdetr_small
python scripts/fetch_detr.py --model dfine_m_obj365     # 365 класів Objects365

~/onnx-env/bin/python main.py --model models/rfdetr_medium.onnx --classes config/coco80_uk.names --runtime onnxruntime --device cuda --threaded --flip h --conf 0.4
~/onnx-env/bin/python main.py --model models/dfine_m_obj365.onnx --classes config/objects365_dfine_uk.names --runtime onnxruntime --device cuda --threaded --flip h --conf 0.4
```

* **Вибір декодера.** `main.py` розпізнає модель за полем `"arch"` (`rfdetr` або `dfine`) у `.meta.json`; без цього файлу програма зупиниться з поясненням.
* **Препроцесинг.** Кадр розтягується до квадрата без полів. RF-DETR додатково нормалізує вхід за ImageNet, D-FINE — ні.
* **Класи.** Службові й пропущені стовпці виходу відкидаються: `91 → 80` (COCO), `366 → 365` (Objects365).
* **Обмеження.** Лише FP32: `quantize_onnx.py` і `benchmark.py` підтримують тільки YOLO і зупиняться з повідомленням.
* **Перевірено:** `rfdetr_medium` і `dfine_m_obj365` на `onnxruntime` (CPU, CUDA) і `cv2.dnn` (`auto`). `rfdetr_nano` і `rfdetr_small` не запускалися.

### Крок 7. Юніт-тести

```bash
python -m unittest discover -s tests -v
```

Без пакета `onnx` тести голови пропускаються (`skipped`), решта проходить.

***

## Результати

> **Як читати.** **Виміряно** — число з логу або профайлера. **Висновок** — прямо випливає з вимірів. Усе, що ще не перевірено, зібрано в п. 6. Стенди: `NB1042` — `Snapdragon 8cx Gen 2`, WSL2, 6 vCPU; `Ryzen` — `Ryzen 7 3800X` + `RTX 3060`, WSL2.

### 1. Підсумок

Найкращі виміряні варіанти (`forward`, 32 кадри `data/eval`, 20 грудня 2026):

| Модель | `NB1042`: найкращий варіант | мс | `Ryzen`: найкращий варіант | мс |
| :----- | :-------------------------- | :-: | :------------------------- | :-: |
| `yolov8n` | `INT8`, `onnxruntime`, 4 потоки | `45,1` | `FP32`, `cv2.dnn/auto`, 12 потоків | `24,0` |
| `yolov8s` | `INT8`, `onnxruntime`, 4 потоки | `115,1` | `FP32`, `cv2.dnn/auto`, 12 потоків | `58,5` |
| `yolov8s-oiv7` | `INT8`, `onnxruntime`, 4 потоки | `104,5` | `INT8`, `onnxruntime`, 12 потоків | `69,7` |
| `yolov8x` | `INT8`, `onnxruntime`, 4 потоки | `607,0` | `INT8`, `cv2.dnn/ort` (`FP32` — `390,6`) | `337,7` |

**Головні висновки (виміряно):**

1. **`NB1042`: `INT8` + `onnxruntime` напряму, 4 потоки.** `INT8` в ORT швидший за `FP32` у `2,9–5,2×` (п. 3.1). `auto` (`ENGINE_OPENCV`) на `INT8` повільніший за власний `FP32` у `2,1–2,7×`: ядро згортки `INT8` у нашій збірці не має швидкого шляху для ARM, а Q/DQ не зливаються (п. 3.4).
2. **Потоки на `NB1042`: оптимум — 4** (п. 3.2). WSL2 має 6 vCPU; 5-й і 6-й потоки сповільнюють ORT `FP32` у `2,9×`, ORT `INT8` — у `1,4×`, OpenCV — на ~`20 %`.
3. **`--threads` не керує вбудованим в OpenCV ORT** (у коді OpenCV 5.1.0 сесія створюється з параметрами за замовчуванням), і `taskset` цього не виправляє (п. 3.3). 4 потоки для ORT дає лише `--runtime onnxruntime --threads 4`.
4. **`Ryzen`: `INT8` майже не прискорює** (`0,78–1,16×` до найкращого `FP32`): без `VNNI` ефективний пік `INT8` у `Zen 2` дорівнює піку `FP32` (п. 2.1). Якість `INT8` в ORT там гірша, ніж на `NB1042` (п. 4.1). Для `yolov8n`/`yolov8s` найкращий — `FP32` на `cv2.dnn/auto`.
5. **`Ryzen` проти `NB1042`:** у `FP32` швидший у `5,5–7,6×`, в `INT8` — у `1,5–1,9×`, у найкращих варіантах — у `1,5–2,0×` (п. 5).
6. **Ефективність:** найкраща частка піку — `52,7 %` 4× `A76` (`yolov8x` `INT8`, `NB1042`) і `61,4 %` 8 ядер (`yolov8x` `FP32`, `Ryzen`); один потік ORT `FP32` використовує `56 %` (`A76`) і `72 %` (`Zen 2`) піку свого ядра (п. 3.2, 4.2).
7. **GPU і NPU у WSL2 у проєкті не використовуються** — інференс іде лише на CPU (п. 2.4).

**Команди для реального часу:**

```bash
# NB1042
python main.py --model models/yolov8n_int8.onnx --source /dev/video0 --engine v4l2 --runtime onnxruntime --threads 4 --threaded
# Ryzen
python main.py --model models/yolov8n.onnx --source /dev/video0 --engine v4l2 --dnn-engine auto --threads 12 --threaded
```

Наскрізний `FPS` у цих режимах ще не виміряно (п. 6).

### 2. Обладнання і теоретичний пік

#### 2.1. Коротка довідка: пік CPU і GPU

Усі значення в таблиці — **сумарні для всього чипа або блока** (усі ядра CPU разом, весь GPU), а не на одне ядро чи один SM. Для CPU пік = кількість ядер × частота (ГГц) × FLOP (або OPS) за такт на ядро. Значення теоретичні; виміряні частки піку — у п. 3.6 і 4.1, повні параметри — у п. 2.2 і 2.3. Для Tensor-ядер GPU наведено `dense` (звичайні моделі) і `sparse` (потрібна структурна розрідженість 2:4, для звичайних YOLO-моделей не застосовується), порівнювати варто `dense`.

| Пристрій / блок | FP32 | FP16 | INT8 | FP64 |
| :------- | :--: | :--: | :--: | :--: |
| `Snapdragon 8cx Gen 2` (`Kryo 495`), 8 ядер: 4× `Cortex-A76` @ 3,15 ГГц + 4× `Cortex-A55` @ 1,80 ГГц | `259,2 GFLOPS` | `518,4 GFLOPS` | `1 036,8 GOPS` (≈ 1,04 TOPS) | `129,6 GFLOPS` |
| з них лише 4× `Cortex-A76` | `201,6 GFLOPS` | `403,2 GFLOPS` | `806,4 GOPS` | `100,8 GFLOPS` |
| 6 vCPU у WSL2 на `NB1042` (`processors=6`): припущення 4× `Cortex-A76` + 2× `Cortex-A55` | `230,4 GFLOPS` | `460,8 GFLOPS` | `921,6 GOPS` | `115,2 GFLOPS` |
| `Ryzen 7 3800X` (`Zen 2`), 8 ядер × 4,2 ГГц × 32 FLOP/такт (2 × 256-біт `FMA`) | `1 075,2 GFLOPS` | апаратної арифметики FP16 немає | `AVX2` без `VNNI`: ≈ `1 075 GOPS` ефективно (`32` OPS/такт), стеля однієї `VPMADDUBSW` — ≈ `2 150 GOPS`; NPU немає | `537,6 GFLOPS` |
| `Jetson Orin Nano 8GB`, GPU `Ampere`: 1024 `CUDA`-ядра + 32 `Tensor`-ядра, до 1,02 ГГц | `≈ 2,09 TFLOPS` (розрахунок: 1024 × 2 × 1,02 ГГц) | — | `33 TOPS` dense / `67 TOPS` sparse (`Tensor`) | — |
| `GeForce RTX 3060 12GB`: 3584 `CUDA`-ядра + 112 `Tensor`-ядра, boost 1,78 ГГц | `13 TFLOPS` | `25 TFLOPS` dense (`Tensor`) | `102 TOPS` dense / `204 TOPS` sparse (`Tensor`) | — |

* **`Snapdragon`:** GPU `Adreno 680` (≈ 1,8–2,1 TFLOPS FP32, ≈ 3,7 TOPS у FP16/INT8) і DSP `Hexagon 690` (≈ 7–9 TOPS INT8; у довідкових базах — і 7, і 9) у WSL2 не задіяні (чому — у п. 2.4). Це оцінки з довідкових баз (Wikipedia, cpu-monkey), а не дані виробника, і я їх не перевіряв. Арифметична сума піків CPU + GPU + NPU ≈ 1,04 + 3,7 + 9 ≈ 13,7 TOPS, але на практиці блоки одночасно не працюють.
* **`Jetson Orin Nano 8GB`:** значення з офіційної сторінки NVIDIA (режим до 25 Вт; у режимах 7 і 15 Вт частоти й TOPS нижчі, точних значень не перевіряв). `FP32` — розрахунок за формулою ядра × 2 × частота, а не цифра з документації. Окрім GPU, є CPU 6× `Cortex-A78AE` до 1,7 ГГц (його пік не розраховував).
* **`RTX 3060`:** значення `FP32`, `Tensor FP16` і `Tensor INT8` взято зі стороннього агрегатора характеристик (flopper.io), а не з whitepaper NVIDIA; значення `Tensor FP16` особливо потребує перевірки за офіційним документом.
* **`Ryzen`:** `4,2 ГГц` — типова частота під навантаженням на всі ядра, а не паспортна: перед порівнянням треба перевірити реальну частоту під навантаженням. Заміри `Ryzen` — у п. 4.
* **Пік `Zen 2` за таблицями інструкцій Agner Fog.** `VFMADD...PS` виконується на двох конвеєрах (`P0`, `P1`) з оберненою пропускною здатністю `0,5` такту, тобто 2 × 256-біт `FMA` за такт: 2 × 8 чисел `FP32` × 2 операції = `32` FLOP/такт на ядро, звідси `1 075,2 GFLOPS` для 8 ядер при `4,2 ГГц`. Оцінки на кшталт «`16` FLOP/такт, `0,54 TFLOPS`» відповідають `Zen 1` (2 × 128-біт `FMA`) або `FP64` і суперечать вимірам: окремі згортки на `Ryzen` досягають `825–865 GFLOPS` (п. 4.3), а один потік `yolov8n` — `96 GFLOPS` при такій оцінці піку ядра `67–72 GFLOPS`.
* **`INT8` на `Zen 2` (`AVX2` без `VNNI`).** Цілочисельний добуток з накопиченням у `int32` потребує двох інструкцій: `VPMADDUBSW` (32 добутки `u8 × s8` з попарним додаванням, `64` операції) і `VPMADDWD` (розширення до `int32`). За Agner Fog обидві виконуються лише на конвеєрі `P0`, по одній за такт, тож на 32 добутки йде 2 такти: `32` OPS/такт на ядро, ≈ `1 075 GOPS` для 8 ядер — стільки ж, скільки `FP32`. Цифра ≈ `2,15 TOPS` (`64` OPS/такт) враховує лише `VPMADDUBSW` і на практиці недосяжна. Виміряні `INT8`-шари (`774–904 GOPS`, п. 4.3) — це `72–84 %` ефективного піку, і це пояснює, чому `INT8` на `Ryzen` майже не швидший за `FP32` (п. 4.1).
* **Кількість ядер у WSL2 (`Snapdragon`).** WSL2 на `NB1042` налаштовано на 6 vCPU (`processors=6` у `.wslconfig`), тому `cv2.getNumThreads()` показує `6`, а не `8`. Розраховую, що 4 vCPU працюватимуть на `A76`, ще 2 — на `A55`, а решта 2 `A55` лишаються хосту Windows. Це очікування, а не гарантія: WSL2 не прив'язує vCPU до фізичних ядер, і планувальник Windows може віддати і `A76`, і `A55`. Виміряно: `lscpu -e` у WSL2 показує 6 CPU (`0…5`) з окремими L1/L2 і спільною групою L3, без стовпців частоти (`MAXMHZ`/`MINMHZ`): зсередини WSL2 усі vCPU виглядають однаково, і визначити, які з них на `A76`, а які на `A55`, неможливо. Перевірка лише ззовні: під час прогону дивлюсь навантаження окремих логічних процесорів у Диспетчері завдань Windows (вкладка «Продуктивність» → ЦП → «Логічні процесори»). Залежність від кількості потоків і частка піку задіяних ядер — у п. 3.2. Частки піку в п. 3.6 рахую для припущення `4× A76 + 2× A55` (`230,4 GFLOPS` FP32 і `921,6 GOPS` INT8) і окремо для 4× `A76`; якщо потоки сидять на меншій кількості великих ядер, реальний пік нижчий.

#### 2.2. Теоретична пікова продуктивність `Snapdragon 8cx Gen 2` (`SC8180XP`)

Опис величин:

| Символ | Зміст | Форма | Діапазон |
| :----- | :---- | :---- | :------- |
| $N$ | кількість ядер кластера | ціле | 4 (Gold), 4 (Silver) |
| $\nu$ | частота, ГГц | скаляр | до 3,15 (Gold), до 1,80 (Silver) |
| $F$ | FLOPs (або OPS) за такт на ядро | ціле | див. таблицю векторних блоків |
| $P$ | пікова продуктивність, GFLOPS (або GOPS) | скаляр, $P > 0$ | залежить від типу даних |
| $C$ | обчислення на один прямий прохід моделі, GFLOPs | скаляр | `8,7` для YOLOv8n 640 |
| $t$ | виміряний час, с | скаляр | `0,057…7,09` у заміряних режимах |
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

#### 2.3. Параметри векторних блоків CPU (`Kryo 495`, ARM64 NEON)

| Кластер | Кількість і частота | Векторні конвеєри | FP32 FLOPs/такт на ядро | FP16 FLOPs/такт на ядро | INT8 OPS/такт на ядро (`asimddp`) | Пік FP32 на 1 ядро |
| :------ | :-----------------: | :---------------- | :---------------------: | :---------------------: | :-----------------------------: | :----------------: |
| **`Cortex-A76` (`Gold`)** | 4 × до `3.15 GHz` | 2 × 128-біт ASIMD/FP (`FMA`) | `16` | `32` | `64` (`SDOT`/`UDOT`) | `50.4 GFLOPS` |
| **`Cortex-A55` (`Silver`)** | 4 × до `1.80 GHz` | 1 × 128-біт (2 × 64-біт) | `8` | `16` | `32` | `14.4 GFLOPS` |

*(Інструкцій `i8mm` та `SVE` у `Cortex-A76` немає — вони з'явилися в наступному поколінні `8cx Gen 3`.)* Пропускна здатність `SDOT`/`UDOT` у `Cortex-A76` — 2 інструкції за такт на конвеєрі `V` (Arm Cortex-A76 Software Optimization Guide, розділ 3.15, рядок «ASIMD dot product»), звідси `64` OPS/такт на ядро. Для `Cortex-A55` значення `32` OPS/такт за цим документом я не перевіряв. Деякі довідники оцінюють INT8-пік CPU `Snapdragon 8cx Gen 2` у ≈ 0,63 TOPS: це збігається з `32` OPS/такт для обох кластерів (`403,2 + 230,4 = 633,6` GOPS), тобто з однією інструкцією `SDOT` за такт на `A76`, що суперечить згаданому документу Arm. У таблицях цього README використано `64`. Числа таблиць узгоджуються з формулою $P = N \cdot \nu \cdot F$, наприклад $4 \cdot 3{,}15 \cdot 16 = 201{,}6$ GFLOPS.

#### 2.4. Чому GPU та NPU не задіяні у WSL2

**Виміряно / видно з коду:** увесь інференс у цьому проєкті йде на CPU.

* `ENGINE_OPENCV` у OpenCV 5.1 ігнорує цілі обчислення (`Targets are not supported by the new graph engine for now` у логу), тому CUDA- чи OpenCL-цілі через нього недоступні.
* У `scripts/benchmark.py` і `main.py` режим `--runtime onnxruntime` створює сесію з `providers=["CPUExecutionProvider"]` (`src/detectors/runtime.py`); pip-пакет `onnxruntime` — це CPU-збірка.
* Вбудований у OpenCV ORT на `NB1042` працює на `CPUExecutionProvider` (так записано в описі стенду, п. 8.1). За кодом OpenCV 5.1.0 (`finalizeOrt()`) `ENGINE_ORT` підключає CUDA EP, якщо ціль мережі — CUDA, а вбудований ORT зібрано з CUDA; інакше пише попередження і лишається на CPU. Для машини з `RTX 3060` це ще один можливий шлях, не перевірений.

**`RTX 3060` (машина з `Ryzen 7 3800X`).** WSL2 віддає GPU гостю через GPU-паравіртуалізацію: пристрій `/dev/dxg` та драйвер Windows. Для CUDA встановлюється лише драйвер NVIDIA у Windows, а Linux-драйвер усередині WSL ставити не можна, і доступні `libcuda.so`, cuDNN, cuBLAS, TensorRT ([Microsoft DirectX blog](https://devblogs.microsoft.com/directx/directx-heart-linux/), [CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)). Тобто карта в WSL доступна, але проєкт її не використовує. Щоб вона запрацювала, треба окреме середовище з `onnxruntime-gpu` (з бібліотеками CUDA і cuDNN) і сесія з `CUDAExecutionProvider` перед `CPUExecutionProvider`. У проєкті цього поки немає, і INT8 QDQ-модель на GPU не перевірялася.

**`Snapdragon 8cx Gen 2` (`NB1042`).**

* **NVIDIA/CUDA:** на цьому ноутбуці немає NVIDIA GPU; до того ж посібник NVIDIA описує CUDA для WSL лише на x86 і про ARM64 нічого не каже.
* **`Adreno 680`:** WSL2 керує GPU через `/dev/dxg`; OpenCL і OpenGL там реалізовано як шари відображення поверх D3D12 через Mesa, а інференс-стек — це DirectML (Microsoft DirectX blog). Чи експортує драйвер `Adreno` потрібні інтерфейси у WSL2 на ARM64, я не з'ясовував. Спостереження: ORT на `NB1042` пише `Failed to detect devices under "/sys/class/drm/card0"`, тобто DRM-пристрою у WSL2 він не бачить (на CPU-інференс це не впливає). Перевірка: `ls -l /dev/dxg; ls /usr/lib/wsl/lib; clinfo; vulkaninfo --summary`.
* **`Hexagon 690` NPU:** про NPU у документації WSL2 GPU-паравіртуалізації нічого немає, і підтвердження доступу з WSL2 я не знайшов. Раніше в README вказано, що Hexagon (QNN) і Adreno (DirectML) доступні лише у Windows-середовищі; це поза межами проєкту, і на цьому ноутбуці не перевірялося.

**Висновок:** єдиний підтверджений обчислювальний ресурс у цій конфігурації — CPU. Задіяти GPU/NPU можна тільки іншим стеком (CUDA на машині з `RTX 3060`; DirectML або QNN у Windows-середовищі на `Snapdragon`), і швидкість INT8 там треба буде міряти окремо.

### 3. `NB1042` (`Snapdragon 8cx Gen 2`, WSL2, 6 vCPU)

#### 3.1. Усі варіанти інференсу на 4 потоках

`NB1042`, 20 грудня 2026, 32 кадри `data/eval`, `--runs 20`, `--threads 4`.

Час `forward`, мс: `mean` (`p50`). Жирним — найшвидший варіант для кожного типу даних у рядку.

| Модель | `auto` `FP32` | `auto` `INT8` | `cv2.dnn/ort` `FP32`\* | `cv2.dnn/ort` `INT8`\* | `onnxruntime` `FP32` | `onnxruntime` `INT8` |
| :----- | :-----------: | :-----------: | :---------------------: | :---------------------: | :------------------: | :------------------: |
| `yolov8n` | `172,3` (`151,7`) | `391,5` (`387,6`) | `286,6` (`285,8`) | `65,2` (`61,7`) | **`132,9`** (`119,7`) | **`45,1`** (`43,3`) |
| `yolov8s` | `384,7` (`383,1`) | `1022,7` (`1014,2`) | `613,6` (`588,7`) | `123,9` (`119,7`) | **`342,9`** (`335,4`) | **`115,1`** (`121,8`) |
| `yolov8s-oiv7` | **`452,5`** (`434,1`) | `1160,0` (`1126,0`) | `606,2` (`598,1`) | `124,2` (`120,7`) | `456,6` (`465,4`) | **`104,5`** (`104,8`) |
| `yolov8x` | `3486,3` (`3368,1`) | `9071,2` (`9068,9`) | **`2956,7`** (`2886,0`) | `663,6` (`656,9`) | `3162,4` (`3504,2`) | **`607,0`** (`603,1`) |

\*`--threads` на вбудований ORT не діє (п. 3.3), тому `cv2.dnn/ort` фактично працював на всіх 6 vCPU; `taskset` у цьому прогоні не застосовувався.

**Найкращі варіанти для кожної моделі** (частка піку — як у п. 3.6, для 4× `A76`: `201,6 GFLOPS` FP32, `806,4 GOPS` INT8):

| Модель | Найкращий `FP32` | Найкращий `INT8` | `FPS` (лише `forward`) | `INT8` проти `FP32` | `FP32`: GFLOPS (частка піку 4× `A76`) | `INT8`: GOPS (частка піку 4× `A76`) |
| :----- | :--------------- | :--------------- | :--------------------: | :-----------------: | :-----------------------------------: | :---------------------------------: |
| `yolov8n` | `onnxruntime`, `132,9 мс` | `onnxruntime`, `45,1 мс` | `22,2` | `2,95×` | `65,5` (`32,5 %`) | `192,9` (`23,9 %`) |
| `yolov8s` | `onnxruntime`, `342,9 мс` | `onnxruntime`, `115,1 мс` | `8,7` | `2,98×` | `83,4` (`41,4 %`) | `248,5` (`30,8 %`) |
| `yolov8s-oiv7` | `auto`, `452,5 мс` | `onnxruntime`, `104,5 мс` | `9,6` | `4,33×` | `65,6` (`32,6 %`) | `284,2` (`35,2 %`) |
| `yolov8x` | `cv2.dnn/ort`, `2956,7 мс` | `onnxruntime`, `607,0 мс` | `1,6` | `4,87×` | `87,2` (`43,2 %`) | `424,7` (`52,7 %`) |

Якість `INT8` відносно `FP32` не змінилася проти п. 3.5 (`recall` `0,944` / `0,894` / `0,823` / `0,926` для `ort`), а `cv2.dnn/ort` і `onnxruntime` напряму дають однакові метрики якості.

**Відтворюваність.** `cv2.dnn/ort` у п. 3.5 і тут працював в однаковій конфігурації (6 потоків), і час відрізняється в межах `0,87–1,06×` (`yolov8n` `INT8`: `57,4` проти `65,2 мс`). Отже, різниця до ~`15 %` між окремими прогонами не є значущою.

**Висновки:**

1. **`INT8`: `onnxruntime` напряму з 4 потоками — найшвидший варіант для всіх чотирьох моделей.** Перевага над `cv2.dnn/ort` (6 потоків) значуща для `yolov8n` (`1,45×`: `45,1` проти `65,2 мс`); для `s`, `oiv7`, `x` (`1,08–1,19×`) вона в межах розкиду між прогонами. Найкраща частка піку — `52,7 %` від 4× `A76` (`yolov8x`, `424,7 GOPS`).
2. **`FP32`: єдиного переможця немає.** `onnxruntime` напряму найшвидший для `yolov8n` і `yolov8s` (`1,30×` і `1,12×` до `auto`), для `yolov8s-oiv7` `auto` і `onnxruntime` рівні (`452,5` проти `456,6 мс`), для `yolov8x` — `cv2.dnn/ort` (`2956,7 мс`).
3. **`auto` на `INT8` не використовую:** він у `8,7–14,9×` повільніший за найкращий `INT8` і повільніший за власний `FP32` у `2,3–2,7×`.
4. **Для реального часу на `NB1042`:** `yolov8n_int8` + `onnxruntime` напряму, 4 потоки — `45,1 мс` (`22,2 FPS` лише `forward`; наскрізний `FPS` нижчий, див. п. 3.5). Команда — у кроці 6 (`--runtime onnxruntime --threads 4`).

Частина значень у цьому прогоні відхиляється від окремих замірів (п. 6, «Шум між прогонами»).

#### 3.2. Потоки, завантаження ядер і частка піку (`yolov8n`)

Зведення з кроків 1 і 2b (деталі — нижче в цьому пункті). WSL2 має 6 vCPU; припущення: потоки `1–4` працюють на `A76`, 5-й і 6-й — на `A55`.

**Пік одного ядра** (з таблиці векторних блоків): `Cortex-A76` — `50,4 GFLOPS` `FP32`, `201,6 GOPS` `INT8`; `Cortex-A55` — `14,4 GFLOPS` `FP32`, `57,6 GOPS` `INT8`.

Величини: $T$ — кількість потоків (ціле, `1…6`); $t_T$ — виміряний час `forward`, с (скаляр, $t_T > 0$); $C$ — обчислення моделі на прохід (`8,7` GFLOPs); $P_T$ — сумарний пік задіяних ядер (скаляр: $T \cdot$ пік `A76` для $T \le 4$; для $T = 5, 6$ — 4 × `A76` + $(T - 4)$ × `A55`); $\eta_T$ — частка цього піку (скаляр, $\eta_T \in (0, 1]$).

$$\eta_T = \frac{C / t_T}{P_T}$$

| $T$ | $P_T$, `FP32` / `INT8` | `cv2.dnn/opencv` `FP32`: мс, $\eta_T$ | `onnxruntime` `FP32`: мс, $\eta_T$ | `onnxruntime` `INT8`: мс, $\eta_T$ |
| :-: | :--------------------: | :-----------------------------------: | :---------------------------------: | :---------------------------------: |
| 1 | `50,4` / `201,6` | `420,1` · `41,1 %` | `309,5` · **`55,8 %`** | `109,0` · **`39,6 %`** |
| 2 | `100,8` / `403,2` | `209,6` · **`41,2 %`** | `166,3` · `51,9 %` | `64,5` · `33,5 %` |
| 3 | `151,2` / `604,8` | `146,2` · `39,4 %` | `120,2` · `47,9 %` | `49,8` · `28,9 %` |
| **4** | `201,6` / `806,4` | **`122,7`** · `35,2 %` | **`109,6`** · `39,4 %` | **`44,6`** · `24,2 %` |
| 5 | `216,0` / `864,0` | `146,4` · `27,5 %` | `312,8` · `12,9 %` | `63,1` · `16,0 %` |
| 6 | `230,4` / `921,6` | `149,0` · `25,3 %` | `316,2` · `11,9 %` | `60,6` · `15,6 %` |

Жирним: найменший час (стовпчик «мс») і найбільша частка піку задіяних ядер у кожному стовпчику.

* **Найкращий час — при 4 потоках для всіх трьох варіантів:** `122,7` / `109,6` / `44,6 мс`. Це `35,2 %` / `39,4 %` / `24,2 %` піку 4× `A76`.
* **Найкраще використання одного ядра — при 1–2 потоках:** ORT `FP32` — `55,8 %` піку `A76`, ORT `INT8` — `39,6 %`, OpenCV `FP32` — `41,1–41,2 %`. З кожним новим потоком частка знижується: частина роботи не паралелиться, потоки синхронізуються.
* **5-й і 6-й потоки:** частка падає до `12–16 %` у ORT і до `25–28 %` в OpenCV, а час зростає; ORT `FP32` повільніший, ніж на одному потоці.
* **Великі моделі завантажують ядра краще:** на 4 потоках `yolov8x` досягає `52,7 %` (`INT8`) і `43,2 %` (`FP32`) піку 4× `A76` (п. 3.1).
* **Правило для `NB1042`:** 4 потоки. Для вбудованого в OpenCV ORT `--threads` не діє (п. 3.3), тому 4 потоки дає лише `--runtime onnxruntime --threads 4`.

##### Чому `ORT` у `FP32` програвав `auto` (розв'язано)

У бенчмарку з потоками за замовчуванням (п. 3.5) `cv2.dnn/ort` у `FP32` був повільніший за `auto` на малих моделях:

| Платформа · модель | `auto` `FP32` | `ort` `FP32` | `ort / auto` |
| :----------------- | :-----------: | :----------: | :----------: |
| `NB1042` · `yolov8n` | `163,6` | `289,1` | `1,77` |
| `NB1042` · `yolov8s` | `495,8` | `580,5` | `1,17` |
| `NB1042` · `yolov8s-oiv7` | `431,2` | `615,6` | `1,43` |
| `NB1042` · `yolov8x` | `3428,8` | `2764,6` | `0,81` |
| `Ryzen 7 3800X` · `yolov8x` (`main.py`, pip `onnxruntime`) | `422,6` | `377,8` | `0,89` |
| тестовий x86, 2 ядра · `yolov8n` (pip `onnxruntime`) | `68,1` | `89,0` | `1,31` |
| тестовий x86, 2 ядра · `yolov8s` (pip `onnxruntime`) | `219,1` | `211,2` | `0,96` |

**Розв'язок (виміряно):** причина — кількість потоків. Вбудований ORT працює на всіх 6 vCPU (п. 3.3), а з 5–6 потоками ORT у `FP32` утричі повільніший, ніж з 4 (крок 2). З 4 потоками `onnxruntime` напряму швидший за `auto` (`108,7` проти `122,7 мс` при однакових 4 потоках, `yolov8n`). Обгортка OpenCV ↔ ORT не винна: при однакових 6 потоках `cv2.dnn/ort` (`286–290 мс`) не повільніший за `onnxruntime` напряму (`315–328 мс`), а якість у них однакова. На `Ryzen` (однакові ядра) `auto` у `FP32` лишається швидшим для `yolov8n` і `yolov8s` (п. 4.1).

##### Крок 1. Масштабування `cv2.dnn/opencv` за потоками

Виміряно: `yolov8n` `FP32`, `NB1042`, 8 кадрів `data/eval`, `--runs 15`, 20 грудня 2026.

Величини: $T$ — кількість потоків `cv2.setNumThreads` (ціле, `1…6`); $t_T$ — середній час `forward` при $T$ потоках, мс (скаляр, $t_T > 0$); $S$ — прискорення відносно одного потоку (скаляр, $S > 0$, ідеально $S = T$); $E$ — ефективність паралелізації (скаляр, $E \in (0, 1]$ в ідеальному випадку).

$$S = \frac{t_1}{t_T}, \qquad E = \frac{S}{T}$$

Частка піку: $C$ — обчислення моделі на один прохід (скаляр, `8,7` GFLOPs для `yolov8n` `640×640`); $P$ — теоретичний пік 4× `Cortex-A76` (скаляр: `201,6 GFLOPS` для `FP32`, `806,4 GOPS` для `INT8`); $\eta$ — частка піку (скаляр, $\eta \in (0, 1]$). При $T < 4$ частка рахується від піку всіх чотирьох `A76`; від піку лише задіяних ядер вона в $4 / T$ разів більша.

$$\eta = \frac{C / t_T}{P}$$

Частка піку задіяних ядер: $P_T$ — сумарний пік ядер, на яких працюють $T$ потоків (скаляр, GFLOPS або GOPS). Для $T \le 4$ це $T$ ядер `A76` по `50,4 GFLOPS` (`FP32`) або `201,6 GOPS` (`INT8`); для $T = 5, 6$ до чотирьох `A76` додаються `A55` по `14,4 GFLOPS` / `57,6 GOPS` (припущення, що зайві vCPU потрапляють на `A55`). $\eta_T$ — частка цього піку (скаляр, $\eta_T \in (0, 1]$).

$$\eta_T = \frac{C / t_T}{P_T}$$

| $T$ | `mean`, мс | `p50` / `p95`, мс | $S$ | $E$ | GFLOPS | Частка піку 4× `A76` | Частка піку задіяних ядер |
| :-: | :--------: | :---------------: | :-: | :-: | :----: | :------------------: | :-------------------------: |
| 1 | `420,1` | `415,8` / `439,4` | `1,00` | `1,00` | `20,7` | `10,3 %` | `41,1 %` |
| 2 | `209,6` | `209,2` / `211,7` | `2,00` | `1,00` | `41,5` | `20,6 %` | **`41,2 %`** |
| 3 | `146,2` | `144,0` / `156,4` | `2,87` | `0,96` | `59,5` | `29,5 %` | `39,4 %` |
| **4** | **`122,7`** | `121,1` / `140,3` | **`3,42`** | `0,86` | **`70,9`** | **`35,2 %`** | `35,2 %` |
| 5 | `146,4` | `141,4` / `166,5` | `2,87` | `0,57` | `59,4` | `29,5 %` | `27,5 %` |
| 6 | `149,0` | `148,1` / `160,2` | `2,82` | `0,47` | `58,4` | `29,0 %` | `25,3 %` |

* **Виміряно:** до 3 потоків масштабування майже лінійне, найкращий час — при 4 потоках, а 5-й і 6-й потоки **уповільнюють** forward на `19–21 %` відносно 4 потоків. Значення `T = 6` (`149,0 мс`) збігається з прогонами за замовчуванням (`150,2 мс` у профілі, п. 3.4), тобто за замовчуванням OpenCV бере всі 6 vCPU.
* **Висновок:** на `NB1042` `--threads 4` для `ENGINE_OPENCV` дає `−18 %` часу (`149,0 → 122,7 мс`). При 4 потоках це `70,9 GFLOPS`, або `35 %` піку 4× `A76`; один потік — `20,7 GFLOPS`, `41 %` піку одного `A76`.

##### Крок 2. Масштабування `onnxruntime` напряму за потоками

Виміряно: `yolov8n` `FP32`, `intra_op_num_threads = T`, ті самі умови.

| $T$ | `mean`, мс | `p50` / `p95`, мс | $S$ (за `mean`) | $E$ | GFLOPS | Частка піку 4× `A76` | Частка піку задіяних ядер |
| :-: | :--------: | :---------------: | :-------------: | :-: | :----: | :------------------: | :-------------------------: |
| 1 | `312,6` | `311,7` / `319,2` | `1,00` | `1,00` | `27,8` | `13,8 %` | **`55,2 %`** |
| 2 | `215,5` | `172,2` / `360,8` | `1,45` | `0,73` | `40,4` | `20,0 %` | `40,1 %` |
| 3 | `120,1` | `115,5` / `136,0` | `2,60` | `0,87` | `72,4` | `35,9 %` | `47,9 %` |
| **4** | **`108,7`** | `96,0` / `159,9` | **`2,88`** | `0,72` | **`80,0`** | **`39,7 %`** | `39,7 %` |
| 5 | `328,0` | `324,3` / `365,0` | `0,95` | `0,19` | `26,5` | `13,2 %` | `12,3 %` |
| 6 | `314,9` | `310,7` / `337,5` | `0,99` | `0,17` | `27,6` | `13,7 %` | `12,0 %` |

* **Виміряно:** при 5 і 6 потоках ORT утричі повільніший, ніж при 4, і навіть трохи повільніший за 1 потік. Значення `T = 6` (`314,9 мс`) близьке до `cv2.dnn/ort` `FP32` з потоками за замовчуванням (`289,1 мс`, п. 3.5).
* **Висновок: програш ORT у `FP32` пояснюється кількістю потоків.** При однакових 4 потоках `onnxruntime` у `FP32` швидший за `ENGINE_OPENCV`: `108,7` проти `122,7 мс` (`1,13×`), і швидший за `auto` з потоками за замовчуванням (`149,0 мс`) у `1,37×`. При 4 потоках це `80,0 GFLOPS`, `40 %` піку 4× `A76`.
* **Перевірка розрахунком (не доказ).** Величини: $t_4$ — виміряний час при 4 потоках, мс (скаляр, $t_4 > 0$); $T$ — кількість потоків (`5` або `6`); $k$ — у скільки разів ядро `A55` повільніше за `A76` за піком FP32 на ядро (скаляр, $k = 50{,}4 / 14{,}4 = 3{,}5$). Якщо кожен потік отримує рівну частку роботи і хоча б один із них працює на `A55`, час визначає найповільніший потік:

  $$t_T \approx t_4 \cdot \frac{4}{T} \cdot k$$

  Для ORT це дає ≈ `304 мс` при `T = 5` і ≈ `254 мс` при `T = 6` (виміряно `328` і `315 мс`): порядок збігається. Для `ENGINE_OPENCV` та сама модель дає ≈ `344 мс`, а виміряно `146 мс`, тобто OpenCV розподіляє роботу динамічно. Чому саме так — у п. 6.
* **Розкид.** Великий `p95` при 2 і 4 потоках (`360,8` проти `172,2 мс`; `159,9` проти `96,0 мс`) узгоджується з тим, що Windows час від часу переносить vCPU на інші фізичні ядра. Тротлінгом стрибок `108,7 → 328,0 мс` між сусідніми прогонами пояснити важко.

##### Крок 2b. `onnxruntime` напряму: `FP32` і `INT8` за потоками

Виміряно: `yolov8n`, обидві моделі в одному прогоні, 8 кадрів, `--runs 15`, 20 грудня 2026. Позначення $T$, $S$, $E$, $\eta$, $\eta_T$ — як у кроці 1.

| $T$ | `FP32` `mean`, мс | `FP32` $S$ / $E$ | `FP32`: GFLOPS (частка піку) | `INT8` `mean` (`p50` / `p95`), мс | `INT8` $S$ / $E$ | `INT8`: GOPS (частка піку) | `FP32` / `INT8` | Частка піку задіяних ядер, `FP32` / `INT8` |
| :-: | :---------------: | :--------------: | :--------------------------: | :-------------------------------: | :--------------: | :------------------------: | :-------------: | :----------------------------------------: |
| 1 | `309,5` | `1,00` / `1,00` | `28,1` (`13,9 %`) | `109,0` (`108,9` / `110,6`) | `1,00` / `1,00` | `79,8` (`9,9 %`) | `2,84×` | **`55,8 %` / `39,6 %`** |
| 2 | `166,3` | `1,86` / `0,93` | `52,3` (`25,9 %`) | `64,5` (`64,3` / `66,5`) | `1,69` / `0,84` | `134,9` (`16,7 %`) | `2,58×` | `51,9 %` / `33,5 %` |
| 3 | `120,2` | `2,57` / `0,86` | `72,4` (`35,9 %`) | `49,8` (`49,5` / `51,5`) | `2,19` / `0,73` | `174,7` (`21,7 %`) | `2,41×` | `47,9 %` / `28,9 %` |
| **4** | **`109,6`** | `2,82` / `0,71` | **`79,4` (`39,4 %`)** | **`44,6`** (`43,1` / `48,7`) | `2,44` / `0,61` | **`195,1` (`24,2 %`)** | `2,46×` | `39,4 %` / `24,2 %` |
| 5 | `312,8` | `0,99` / `0,20` | `27,8` (`13,8 %`) | `63,1` (`61,1` / `82,0`) | `1,73` / `0,35` | `137,9` (`17,1 %`) | `4,96×` | `12,9 %` / `16,0 %` |
| 6 | `316,2` | `0,98` / `0,16` | `27,5` (`13,6 %`) | `60,6` (`56,3` / `89,4`) | `1,80` / `0,30` | `143,6` (`17,8 %`) | `5,22×` | `11,9 %` / `15,6 %` |

* **Виміряно:** обвал `FP32` на 5–6 потоках відтворився вдруге (`109,6 → 312,8 / 316,2 мс`, `2,85–2,89×`). `INT8` на 5–6 потоках теж повільніший, але лише в `1,36–1,41×` (`44,6 → 63,1 / 60,6 мс`). Найвища частка піку 4× `A76` — при 4 потоках: `39,4 %` для `FP32` і `24,2 %` для `INT8`. Найвища частка піку **задіяних** ядер — при одному потоці: `55,8 %` (`FP32`) і `39,6 %` (`INT8`) піку одного `A76`; з кожним новим потоком вона знижується (`39,4 %` і `24,2 %` при 4 потоках), а на 5–6 потоках падає до `12–16 %`. У `cv2.dnn/opencv` (крок 1) максимум — `41,1–41,2 %` при 1–2 потоках, і до 3 потоків частка майже не падає: OpenCV гірше використовує одне ядро, ніж ORT, але краще масштабується. Для великих моделей на 4 потоках частка вища: `yolov8x` — `52,7 %` (`INT8`) і `43,2 %` (`FP32`) піку 4× `A76` (п. 3.1). Значення `INT8` при 6 потоках (`60,6 мс`) збігається з вбудованим ORT (`55–70 мс`), а при 4 потоках (`44,6 мс`) — з п. 3.1 (`45,1 мс`).
* **Висновок:** 4 потоки — оптимум і для `INT8`. Розрахунок для рівного поділу роботи з потоком на `A55` дає для `INT8` ≈ `125 мс` при `T = 5` і ≈ `104 мс` при `T = 6`, а виміряно `63` і `61 мс`; для `FP32` той самий розрахунок збігається з виміром. Отже, `INT8`-ядра ORT ділять роботу інакше, ніж `FP32`-ядра (можливі пояснення — у п. 6).

##### Висновок

1. **Головна причина програшу ORT у `FP32` — кількість потоків, а не сам ORT.** З потоками за замовчуванням (6 vCPU) `onnxruntime` працює в темпі одного потоку (`314,9` проти `312,6 мс`), а з 4 потоками — `108,7 мс`. Це найшвидший виміряний `FP32`-варіант на `NB1042`: у `1,13×` швидший за `ENGINE_OPENCV` з 4 потоками (`122,7 мс`) і в `1,37×` — за `auto` з потоками за замовчуванням (`149,0 мс`).
2. **5-й і 6-й потоки шкодять обом рушіям, але різною мірою.** `ENGINE_OPENCV` сповільнюється на `19–21 %`, ORT — утричі. Розрахунок для рівного поділу роботи з одним потоком на `A55` (у `3,5×` повільнішому за `A76`) збігається з ORT за порядком величини і не збігається з OpenCV. Чому OpenCV страждає менше — відкрите питання (п. 6).
3. **Для `INT8` штраф за зайві потоки менший, ніж для `FP32`.** `A55` повільніший за `A76` приблизно в `3,5×` в обох типах даних (`14,4` проти `50,4 GFLOPS`, `57,6` проти `201,6 GOPS` на ядро), але виміряно на `onnxruntime` напряму (крок 2b): 5–6 потоків проти 4 сповільнюють `FP32` у `2,85–2,89×`, а `INT8` — лише в `1,36–1,41×`. Оптимум в обох випадках — 4 потоки. Чому `INT8`-ядра ORT менше страждають від повільних потоків, відкрите питання (п. 6).
4. **Правило для `NB1042`:** кількість потоків інференсу дорівнює кількості швидких ядер, тобто `4`. Таблиці п. 3.5 знято з 6 потоками; переміри з 4 потоками — у п. 3.1.

**Практично на `NB1042`:** кількість потоків обмежую чотирма. `INT8`: `onnxruntime` напряму з 4 потоками — найшвидший варіант для всіх чотирьох моделей (п. 3.1). `FP32`: залежить від моделі (п. 3.1). Обмеження потоків для вбудованого в OpenCV ORT через `--threads` не працює (п. 3.3).

#### 3.3. Потоки вбудованого в OpenCV ORT

`--threads` (тобто `cv2.setNumThreads`) на вбудований в OpenCV ORT не діє, і `taskset` цього не виправляє. Команди перевірок — у п. 7.4.

##### `--threads 4` проти `--threads 6`

**Виміряно (20 грудня 2026, 8 кадрів, `--runs 15`):**

| Модель | `--threads 4`: `mean` (`p50` / `p95`), мс | `--threads 6`: `mean` (`p50` / `p95`), мс |
| :----- | :---------------------------------------: | :---------------------------------------: |
| `yolov8n` `FP32` | `290,9` (`278,0` / `362,0`) | `286,4` (`285,8` / `304,2`) |
| `yolov8n` `INT8` | `62,1` (`60,4` / `79,2`) | `69,8` (`68,3` / `85,9`) |

* **Висновок:** `--threads` (тобто `cv2.setNumThreads`) пулом потоків вбудованого ORT **не керує**. `FP32` однаковий при 4 і 6 потоках і відповідає `onnxruntime` напряму з 5–6 потоками (`315–328 мс`, п. 3.2), а не з 4 (`108,7 мс`). Отже, вбудований ORT бере всі 6 vCPU.
* **Причина у вихідному коді OpenCV 5.1.0.** Сесію вбудованого ORT створює `Net::Impl::finalizeOrt()` у `modules/dnn/src/net_impl_backend.cpp`: там `Ort::SessionOptions opts;` лишається з параметрами за замовчуванням (додається лише CUDA EP для цілі CUDA і профайлер), `SetIntraOpNumThreads` не викликається, і `cv::getNumThreads()` не читається. Наш код викликає `cv2.setNumThreads()` до завантаження мережі (`src/detectors/runtime.py`), тож справа не в порядку викликів.
* Різниця в `INT8` (`62,1` проти `69,8 мс`) не доводить впливу `--threads`: той самий режим раніше дав `57,4 мс` (п. 3.5), тобто розкид між прогонами такого ж порядку.
* Якість `INT8` у цьому прогоні: `recall` `0,956`, `precision` `0,935` (8 кадрів).

##### `taskset -c 0-3`

**Виміряно (20 грудня 2026, 8 кадрів, `--runs 15`):**

| Запуск | `nproc` | `yolov8n` `FP32`: `mean` (`p50` / `p95`), мс | `yolov8n` `INT8`: `mean` (`p50` / `p95`), мс |
| :----- | :-----: | :------------------------------------------: | :------------------------------------------: |
| `taskset -c 0-3` | `4` | `290,3` (`288,1` / `309,1`) | `55,1` (`54,6` / `65,4`) |
| без `taskset` | `6` | `289,2` (`281,1` / `344,4`) | `57,5` (`58,9` / `69,6`) |

* **Висновок:** `taskset -c 0-3` не допомагає: `FP32` лишається ≈ `290 мс` проти `108,7–132,9 мс` у `onnxruntime` напряму з 4 потоками. Обмеження афінності процесу на кількість потоків вбудованого ORT не впливає (сесія створюється з параметрами за замовчуванням, див. вище).
* **Що лишається для `cv2.dnn/ort`:** `processors=4` у `.wslconfig` (з `wsl --shutdown`) або правка OpenCV — один рядок у `finalizeOrt()` з інкрементальною перезбіркою (`cmake --build build-ort && sudo cmake --install build-ort`):

  ```cpp
  Ort::SessionOptions opts;
  opts.SetIntraOpNumThreads(std::max(1, cv::getNumThreads()));
  ```

* **Практично:** для 4 потоків використовую `--runtime onnxruntime --threads 4`; у переміру п. 3.1 `cv2.dnn/ort` лишався на 6 потоках.

#### 3.4. Чому `INT8` на `ENGINE_OPENCV` повільніший за `FP32`

**Умови (виміряно):** `NB1042`, OpenCV 5.1.0 (`ENGINE_OPENCV`), `cv2.getNumThreads() = 6`, `yolov8n`, `640×640`, кадр `coco128_000000000529.jpg`, медіана за 20 прогонів після 5 прогрівальних. Прогони з `--runs 10` дали той самий результат (`405,8 мс`).

| | `yolov8n.onnx` (`FP32`) | `yolov8n_int8.onnx` (`INT8`) |
| :-- | :---------------------: | :--------------------------: |
| `forward()`, медіана | `150,21 мс` (p95 `160,68`) | `412,84 мс` (p95 `429,61`) |
| Сума часу шарів | `148,54 мс` (99 %) | `387,30 мс` (94 %) |
| Кількість шарів у графі | `128` | `547` |
| Окремі `QuantizeLinear` + `DequantizeLinear` | немає | `146 + 160`, `86,00 мс` (`22,2 %` суми шарів) |

**Час за типами шарів (медіана, мс):**

| Тип шару | `FP32`: шарів · мс | `INT8`: шарів · мс | Різниця `INT8 − FP32`, мс |
| :------- | :----------------: | :----------------: | :-----------------------: |
| `Conv2` (згортка `FP32`, злита з `SiLU`) | `64` · `138,41` | `1` · `0,16` | `−138,25` |
| `Conv2Int8` (згортка `INT8`) | — | `63` · `264,79` | `+264,79` |
| `QuantizeLinear` | — | `146` · `75,00` | `+75,00` |
| `DequantizeLinear` | — | `160` · `11,00` | `+11,00` |
| `Sigmoid` | `1` · `0,76` | `58` · `22,52` | `+21,76` |
| `NaryEltwise` (окремий `Mul` після `Sigmoid`) | `12` · `0,71` | `69` · `7,69` | `+6,98` |
| `TransformLayout` | `9` · `3,08` | `8` · `0,80` | `−2,28` |
| Решта (`Concat`, `Softmax`, `Split`, `Resize`, `MaxPool`, …) | `5,57` | `5,34` | `−0,23` |

**З чого складається приріст `forward()` на `+262,63 мс`:**

| Складова | Внесок, мс | Частка приросту |
| :------- | :--------: | :-------------: |
| Згортки: `Conv2Int8` `264,79` проти `Conv2` `138,41` | `+126,54` | `48,2 %` |
| Окремі `QuantizeLinear` | `+75,00` | `28,6 %` |
| Окремі `Sigmoid` | `+21,76` | `8,3 %` |
| Окремі `DequantizeLinear` | `+11,00` | `4,2 %` |
| Окремі `Mul` (`NaryEltwise`) | `+6,98` | `2,7 %` |
| `TransformLayout` і решта | `−2,51` | `−1,0 %` |
| Час поза шарами (`forward` мінус сума шарів: `25,54` проти `1,67 мс`) | `+23,87` | `9,1 %` |

**Висновки (випливають із вимірів):**

1. **Дві незалежні причини.** Приблизно `48 %` приросту дає сама згортка INT8, що працює у `1,9×` **повільніше** за `FP32`-згортку (≈ `33 GOPS` проти ≈ `63 GFLOPS`; оцінка, бо всі `8,7 GFLOPs` моделі віднесено до згорток). Ще `44 %` (`114,74 мс`) дають шари, які в `FP32` злиті зі згорткою: у `ENGINE_OPENCV` кожен блок `Conv2Int8 → DequantizeLinear → Sigmoid → QuantizeLinear → Mul` виконується окремими шарами, фузії QDQ немає.
2. **Фузія сама не врятувала б INT8.** Якщо відняти всі ці `114,74 мс`, INT8 лишився б ≈ `298 мс` проти `150 мс` у FP32 (груба оцінка зверху: частину накладних витрат на шари вона не враховує).
3. **`QuantizeLinear` аномально дорогий:** `0,51 мс` на шар проти `0,07 мс` у `DequantizeLinear` (`7,5×`); на x86 той самий розрив лише `1,5×` (`0,039` проти `0,026 мс`).
4. **Експеримент `--no-opt`** (`cv2.setUseOptimized(False)`, вимикає dispatch-гілки): `forward()` `405,83 → 406,53 мс`, `Conv2Int8` `265,88 → 263,41 мс`, `QuantizeLinear` `75,23 → 75,13 мс` — без змін. Збірка містить `NEON_DOTPROD` (`4 files`), OpenCV його вмикає на цьому CPU (`*NEON_DOTPROD` у `cv2.getCPUFeaturesLine()`), а процесор підтримує `asimddp`. Отже, ядра `Conv2Int8` і `QuantizeLinear` у `ENGINE_OPENCV` **не користуються dispatch-оптимізаціями**.
5. **Причина у вихідному коді OpenCV 5.1.0** (`modules/dnn/CMakeLists.txt`, `modules/dnn/src/int8layers/conv2_int8_kernels.simd.hpp`). Файл ядер згортки INT8 збирається з dispatch-гілками лише для `AVX2`, `RVV`, `AVX_VNNI` і `AVX512_CLX`: `ocv_add_dispatched_file("int8layers/conv2_int8_kernels" AVX2 RVV AVX_VNNI AVX512_CLX)`. Ядро для ARM з dot-product (`convInt8BlockNEON`) у файлі є, але компілюється лише за умови `CV_NEON && CV_NEON_DOT`, тобто коли `NEON_DOTPROD` входить у **базовий** набір (`CPU_BASELINE`), а не в dispatch. У нашій збірці `Baseline: NEON FP16`, тому `Conv2Int8` іде загальним кодом, а `--no-opt` нічого не змінює. `NEON_DOTPROD` з dispatch (`4 files`) отримують інші файли, серед них `int8layers/matmul_int8_kernels` (`MatMul`, не згортка).
6. **Що з цього випливає (не перевірено, п. 6):** перезбірка OpenCV з `NEON_DOTPROD` у базовому наборі, наприклад `-DCPU_BASELINE="NEON;FP16;NEON_DOTPROD"`, має увімкнути `convInt8BlockNEON` для `Conv2Int8`. Ціна: бінарник працюватиме лише на CPU з dot-product (`Cortex-A76`/`A55` його мають, `Cortex-A72` у Raspberry Pi 4 — ні). Окремі шари `QuantizeLinear`/`DequantizeLinear`/`Sigmoid` від цього не зникнуть, тож `INT8` на `ENGINE_OPENCV` прискориться, але не обов'язково обжене `FP32`; це треба виміряти `profile_opencv_layers.py` після перезбірки.
7. **На x86 картина інша.** На x86 тестового середовища (2 ядра) `Conv2Int8` швидший за `Conv2` (`28,35` проти `50,76 мс`), і INT8 навіть трохи швидший за FP32 (`57,3 → 54,4 мс`), хоч окремі Q/DQ-шари теж є (`306`, `9,93 мс`); `--no-opt` там уповільнює `Conv2Int8` у ~`30×` (`31 → 942 мс`): ядро використовує оптимізований код. Тестовий CPU — Xeon з `AVX512_VNNI`/`AVX_VNNI` (`*AVX_VNNI *AVX512-CLX` у `cv2.getCPUFeaturesLine()`), тобто працює VNNI-ядро. На `Ryzen 7 3800X` (`Zen 2`, лише `AVX2`) `Conv2Int8` повільніший за `FP32` у `3,0–4,1×` (п. 4.2). Тому сповільнення INT8 — властивість пари «рушій + набір інструкцій CPU», а не рушія загалом.

**Практично:** для INT8 на ARM використовую `onnxruntime` (`--runtime onnxruntime --threads 4`, п. 3.1); `auto` лишаю для FP32. Відкриті питання цього пункту (профіль з одним потоком, моделі `s`/`x`, перевірка перезбірки) — у п. 6.

#### 3.5. Бенчмарк із потоками за замовчуванням (19 грудня 2026)

Стенд: `NB1042`, WSL2 `aarch64`, `scripts/benchmark.py`, `19 грудня 2026`, потоки за замовчуванням (усі 6 vCPU; з 4 потоками рушії швидші, див. п. 3.1–3.2). Цей пункт зберігаю для порівняння: з ним зіставлено переміри. Порівнюються `cv2.dnn/auto` (`ENGINE_OPENCV`) та `cv2.dnn/ort` (`ENGINE_ORT`). Попередження `Failed to detect devices under "/sys/class/drm/card0"` в `OpenCV_DNN_ORT` — очікуване для WSL2 CPU. Час — лише `forward` (без препроцесингу й NMS). Формат колонки `ort INT8`: середнє мс (`p50` / `p95`, FPS).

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

Усі метрики якості вимірюють **збіг із власним FP32-еталоном** тієї самої моделі, а не точність відносно ручної розмітки; `F1` у таблиці — це F1 збігу. Виміряно лише на ARM.

**Висновки з бенчмарку:**

* **`cv2.dnn/ort` + `INT8` — найшвидший із перевірених режимів на цьому ноутбуці:** `4,01×–5,41×` до `ort FP32`, `2,85×–4,62×` до найшвидшого `FP32`-рушія, `7,62×–10,44×` до `auto INT8`. `auto` на `INT8` повільніший за власний `FP32` у `2,07×–2,67×` на всіх чотирьох моделях; причини розібрано в п. 3.4. Це один ноутбук і чотири моделі: на інших платформах результат інший (див. п. 4 і 8.2).
* **Практичний вибір** з потоками за замовчуванням застарів: актуальні найкращі варіанти — у п. 3.1 і п. 1. `FPS` у таблиці — це лише `forward`; наскрізний `FPS` нижчий (на `Ryzen`: `infer` `34,4 мс`, наскрізно `19,9 FPS` ≈ `50 мс` на кадр, ~`16 мс` накладних). Наскрізний `FPS` міряю через `main.py --headless` (рядок `[Summary]`).
* **Порівняння зі старим заміром не коректне.** Старий замір (`309,63 → 76,03 мс`) знято іншим скриптом, кадром і до зміни квантизації (DFL-згортка тоді була `INT8`); він не доводить, що нові скрипти прискорили інференс.
* **`yolov8s` проти `yolov8s-oiv7`.** Виміряно: `oiv7` має `+201 627` параметрів (`80 → 601` клас, `+1,12 GFLOPs`, вихідний тензор `2,82 → 20,33 МБ`) і на `ort` повільніша на `35,1 мс` у `FP32` та `23,8 мс` у `INT8`, а на `auto` — навпаки швидша на `46,5–64,6 мс`. Можливі пояснення — у п. 6.
* **Розкид `p95/p50` у `ort INT8` `yolov8n`** — `1,50` (`80,0` проти `53,3 мс`); у `auto INT8` — `1,17`.
* **Локалізація.** Виміряно: `box px` — `1,49` (`n`), `1,45` (`s`), `0,78` (`oiv7`), `0,57` (`x`), `mIoU` — `0,956 → 0,975`. Загалом похибка менша в більших моделей, але чотири точки — замало для «стабільної» залежності, `oiv7` вибивається, а `box px` рахується на різних наборах кандидатів.
* **Просідання `recall` у `yolov8s-oiv7`:** `0,823` при `precision` `0,981–0,990`, високий `cls Δ` (`0,76–0,87`) при малому `|Δs|` (`0,033–0,051`). Причини й перевірки — у п. 6.

#### 3.6. Частка піку CPU у бенчмарку п. 3.5

Величини: $C$ — обчислення моделі на один прохід у GFLOPs (скаляр: `8,7` для `yolov8n`, `28,6` для `yolov8s`, `29,7` для `yolov8s-oiv7`, `257,8` для `yolov8x` на `640×640`); $t$ — виміряний час forward у секундах (скаляр, $t > 0$); $P$ — теоретичний пік потрібного типу даних у GFLOPS або GOPS (скаляр, $P > 0$; для 6 vCPU, тобто `4× A76 + 2× A55`: FP32 `230,4`, INT8 `921,6`; для 4× `A76`: FP32 `201,6`, INT8 `806,4`). Частка піку $\eta \in (0, 1]$:

$$\eta = \frac{C / t}{P}$$

Зі значень бенчмарку з потоками за замовчуванням (п. 3.5) виходить така частка піку (перше число — від піку 6 vCPU, тобто `4× A76 + 2× A55`: `230,4 GFLOPS` FP32 і `921,6 GOPS` INT8; друге — від піку 4× `A76`: `201,6` і `806,4`):

| Модель | `auto` `FP32` | `ort` `FP32` | `ort` `INT8` | `auto` `INT8` |
| :----- | :-----------: | :----------: | :----------: | :-----------: |
| `yolov8n` | `23,1 %` / `26,4 %` | `13,1 %` / `14,9 %` | `16,4 %` / `18,8 %` | `2,2 %` / `2,5 %` |
| `yolov8s` | `25,0 %` / `28,6 %` | `21,4 %` / `24,4 %` | `28,9 %` / `33,1 %` | `2,8 %` / `3,2 %` |
| `yolov8s-oiv7` | `29,9 %` / `34,2 %` | `20,9 %` / `23,9 %` | `24,6 %` / `28,1 %` | `3,0 %` / `3,4 %` |
| `yolov8x` | `32,6 %` / `37,3 %` | `40,5 %` / `46,3 %` | `40,5 %` / `46,3 %` | `3,9 %` / `4,5 %` |

**Що з цього випливає (виміряне).** Найкращий результат — `40,5 %` піку 6 vCPU (`46,3 %` піку 4× `A76`; `yolov8x`, `ort`, і FP32, і INT8). Те, що частки для FP32 і INT8 збігаються, випливає з того, що INT8-пік у 4× більший за FP32-пік, а INT8 швидший приблизно у 4×. `auto` на INT8 використовує лише `2,2–3,9 %` піку 6 vCPU (`2,5–4,5 %` піку 4× `A76`), що узгоджується з експериментом `--no-opt` (п. 3.4): INT8-ядра `ENGINE_OPENCV` не використовують dispatch-оптимізацій. Загалом частка піку зростає з розміром моделі.

**Чому частки низькі.** Значна частина пояснена вимірами: 6 потоків замість 4 (п. 3.2) і повільні ядра `INT8` в `ENGINE_OPENCV` (п. 3.4). З 4 потоками частки вищі (п. 3.1). Інші можливі причини — у п. 6.

**Орієнтири подальшого прискорення:**

* **Той самий CPU, `640×640`:** 4 потоки замість 6 (виміряно, п. 3.1–3.2); `ENGINE_OPENCV` з `NEON_DOTPROD` у базовому наборі для `INT8` (не перевірено, п. 3.4).
* **Менший вхід:** `416×416` (~3,7 GFLOPs) або `320×320` (~2,2 GFLOPs) — менше обчислень ціною дрібних об'єктів.
* **Windows GPU/DSP:** DirectML (`Adreno 680`) або QNN (`Hexagon 690`) — окремі рушії поза цим проєктом.

### 4. `Ryzen 7 3800X` (`Zen 2`, WSL2)

#### 4.1. Усі варіанти інференсу

Умови: 32 кадри `data/eval`, `--runs 20`, пауза `60 с` між моделями; `cv2.dnn/auto` і `onnxruntime` напряму — `--threads 12`, `cv2.dnn/ort` — потоки за замовчуванням (`--threads` на нього не діє, п. 3.3). Час `forward`, мс: `mean` (`p50`). Жирним — найшвидший варіант для кожного типу даних у рядку.

| Модель | `auto` `FP32` | `auto` `INT8` | `cv2.dnn/ort` `FP32` | `cv2.dnn/ort` `INT8` | `onnxruntime` `FP32` | `onnxruntime` `INT8` |
| :----- | :-----------: | :-----------: | :------------------: | :------------------: | :------------------: | :------------------: |
| `yolov8n` | **`24,0`** (`23,9`) | `97,3` (`96,8`) | `29,6` (`28,8`) | `34,0` (`31,3`) | `29,4` (`29,3`) | **`30,8`** (`30,9`) |
| `yolov8s` | **`58,5`** (`58,2`) | `222,2` (`222,4`) | `64,7` (`60,9`) | **`61,3`** (`61,5`) | `65,6` (`65,3`) | `61,6` (`61,6`) |
| `yolov8s-oiv7` | `81,3` (`81,2`) | `247,5` (`247,5`) | `89,7` (`84,7`) | `71,0` (`70,5`) | **`73,6`** (`73,5`) | **`69,7`** (`69,7`) |
| `yolov8x` | `445,6` (`443,0`) | `1426,5` (`1426,3`) | **`390,6`** (`379,5`) | **`337,7`** (`332,7`) | `440,0` (`437,3`) | `373,6` (`373,2`) |

**Якість `INT8` відносно `FP32` (32 кадри):**

| Модель | `auto`: `recall` / `precision` / `box px` | ORT (`cv2.dnn/ort` = `onnxruntime`): `recall` / `precision` / `box px` | ORT на `NB1042` (п. 3.5): `recall` / `precision` / `box px` |
| :----- | :---------------------------------------: | :--------------------------------------------------------------------: | :-------------------------------------------------------: |
| `yolov8n` | `0,924` / `0,957` / `1,82` | `0,868` / `0,912` / `5,33` | `0,944` / `0,944` / `1,49` |
| `yolov8s` | `0,953` / `0,988` / `0,73` | `0,883` / `0,883` / `4,16` | `0,894` / `0,933` / `1,45` |
| `yolov8s-oiv7` | `0,895` / `0,957` / `0,57` | `0,742` / `0,929` / `2,63` | `0,823` / `0,981` / `0,78` |
| `yolov8x` | `0,960` / `0,988` / `0,54` | `0,880` / `0,928` / `2,25` | `0,926` / `0,970` / `0,57` |

**Найкращі варіанти** (частка піку — від піку 8 ядер: `1 075,2 GFLOPS` для `FP32` і ефективні ≈ `1 075 GOPS` для `INT8` без `VNNI`, п. 2.1):

| Модель | Найкращий `FP32` | Найкращий `INT8` | `INT8` проти `FP32` | `FP32`: GFLOPS (частка піку) | `INT8`: GOPS (частка піку) |
| :----- | :--------------- | :--------------- | :-----------------: | :--------------------------: | :----------: |
| `yolov8n` | `auto`, `24,0 мс` (`41,7 FPS`) | `onnxruntime`, `30,8 мс` | `0,78×` | `362,5` (`33,7 %`) | `282,5` (`26,3 %`) |
| `yolov8s` | `auto`, `58,5 мс` (`17,1 FPS`) | `cv2.dnn/ort`, `61,3 мс` | `0,95×` | `488,9` (`45,5 %`) | `466,6` (`43,4 %`) |
| `yolov8s-oiv7` | `onnxruntime`, `73,6 мс` | `onnxruntime`, `69,7 мс` | `1,06×` | `403,5` (`37,5 %`) | `426,1` (`39,6 %`) |
| `yolov8x` | `cv2.dnn/ort`, `390,6 мс` | `cv2.dnn/ort`, `337,7 мс` | `1,16×` | `660,0` (`61,4 %`) | `763,4` (`71,0 %`) |

**Висновки (виміряно):**

1. **На `Ryzen` `INT8` майже не прискорює і погіршує якість ORT.** Найкращий `INT8` повільніший за найкращий `FP32` для `yolov8n` (`0,78×`), рівний для `s` і `oiv7` (`0,95–1,06×`) і швидший лише для `yolov8x` (`1,16×`). `auto` `INT8` у `3,0–4,1×` повільніший за `auto` `FP32`.
2. **`FP32`: для малих моделей найшвидший `auto` (`ENGINE_OPENCV`),** для `yolov8x` — `cv2.dnn/ort` (`390,6` проти `440,0 мс` у `onnxruntime` напряму з 12 потоками).
3. **Якість `INT8` ORT на `Ryzen` помітно гірша, ніж на `NB1042`:** `recall` нижчий на `0,01–0,08`, `box px` у `2,9–4,0×` більший (`yolov8n`: `5,33` проти `1,49 px`). `auto` `INT8` на тих самих моделях і тій самій машині дає `recall` `0,895–0,960` і `box px` `0,54–1,82`. Причина гіршої якості ORT і перевірка (`reduce_range`) — у п. 6.
4. **Найкраща частка піку `FP32` — `61,4 %`** (`yolov8x`, `cv2.dnn/ort`); для `yolov8n` — `33,7 %`.

**Практично на `Ryzen`:** `FP32`; `yolov8n` і `yolov8s` — `cv2.dnn/auto` з 12 потоками, `yolov8x` — `cv2.dnn/ort`. `INT8` на `Zen 2` не варто: виграш у швидкості до `1,16×` лише для `yolov8x` ціною якості.

#### 4.2. Масштабування за потоками (`yolov8n`)

Умови: WSL2 на `Ryzen 7 3800X` (`Zen 2`, 8 ядер / 16 потоків SMT), `scripts/benchmark.py`, 8 кадрів `data/eval`, `--runs 15`, `FP32` і `INT8` в одному прогоні; `onnxruntime` напряму та `cv2.dnn/opencv` (`ENGINE_OPENCV`). Кількість vCPU у WSL (`nproc`) для цього прогону не записано.

Величини: $T$ — кількість потоків (ціле, `1…16`); $t_T$ — середній час `forward`, с (скаляр, $t_T > 0$); $C$ — обчислення моделі на прохід (`8,7` GFLOPs); $p$ — пік `FP32` одного ядра `Zen 2` (скаляр, `32` FLOP/такт × `4,2 ГГц` = `134,4 GFLOPS`; частота — припущення, у однопотоковому режимі буст до `4,5 ГГц`, тож частка при $T = 1$ може бути завищена до ~`7 %`); $P_T$ — пік задіяних ядер (скаляр, $P_T = \min(T, 8) \cdot p$: SMT пік FLOP не збільшує); $\eta_T$ — частка цього піку (скаляр, $\eta_T \in (0, 1]$).

$$\eta_T = \frac{C / t_T}{P_T}$$

| $T$ | `onnxruntime` `FP32`: мс · $\eta_T$ | `onnxruntime` `INT8`: мс · GOPS | `cv2.dnn/opencv` `FP32`: мс · $\eta_T$ | `cv2.dnn/opencv` `INT8`: мс · GOPS |
| :-: | :---------------------------------: | :-----------------------------: | :-------------------------------------: | :--------------------------------: |
| 1 | `90,5` · **`71,5 %`** | `90,2` · `96,5` | `96,3` · **`67,2 %`** | `298,9` · `29,1` |
| 2 | `49,5` · `65,4 %` | `51,0` · `170,6` | `51,4` · `63,0 %` | `155,2` · `56,1` |
| 4 | `36,5` · `44,3 %` | `31,4` · `277,1` | `32,3` · `50,1 %` | `100,2` · `86,8` |
| 6 | `35,2` · `30,6 %` | `32,9` · `264,4` | `27,1` · `39,8 %` | **`91,2`** · `95,4` |
| 8 | `32,0` · `25,3 %` | **`29,5`** · `294,9` | `26,5` · `30,5 %` | `95,9` · `90,7` |
| 12 | **`28,9`** · `28,0 %` | `30,8` · `282,5` | **`23,7`** · `34,1 %` | `96,4` · `90,2` |
| 16 | `31,3` · `25,9 %` | `32,7` · `266,1` | `24,1` · `33,6 %` | `98,1` · `88,7` |

Для `INT8` наведено GOPS; ефективний пік `INT8` без `VNNI` дорівнює `FP32`-піку (`134,4` GOPS на ядро, п. 2.1), тож частку можна рахувати так само, як для `FP32`.

**Висновки (виміряно):**

1. **Найшвидший варіант `yolov8n` на `Ryzen` — `cv2.dnn/opencv` у `FP32`:** `23,7 мс` при 12 потоках (`24,1 мс` при 16). Це в `4,6×` швидше за найкращий `FP32` на `NB1042` (`108,7 мс`) і швидше за будь-який `INT8` на `Ryzen`.
2. **`INT8` на `Zen 2` не дає виграшу.** У `onnxruntime` `INT8` і `FP32` практично рівні (співвідношення `0,94–1,16×`; найкраще `29,5` проти `28,9 мс`). У `cv2.dnn/opencv` `INT8` у `3,0–4,1×` повільніший за `FP32` і перестає прискорюватися після 6 потоків (`91–98 мс`). Для порівняння: на `NB1042` `INT8` в ORT швидший за `FP32` у `2,5–2,8×`.
3. **Немає обвалу на «зайвих» потоках, як на ARM:** ядра однакові. Але ефективність падає з кількістю потоків: один потік використовує `67–72 %` піку ядра, 8 потоків — `25–31 %` піку 8 ядер. SMT (12–16 потоків) додає ще ~`10 %` у `cv2.dnn/opencv` `FP32` (`26,5 → 23,7 мс`).
4. **Якість `INT8` на цій машині залежить від рушія** (причини — п. 6): на тій самій моделі `onnxruntime` дає `recall` `0,889` / `precision` `0,952`, а `cv2.dnn/opencv` — `0,933` / `0,977`.

**Практично на `Ryzen`:** `yolov8n` у `FP32` через `cv2.dnn/opencv` (`--dnn-engine auto`), потоки — за замовчуванням або 12; `INT8` тут не потрібен.

#### 4.3. Профіль ORT по шарах (`yolov8x`, pip `onnxruntime`)

**Фузія QDQ у графі `yolov8x_int8.onnx`:**

* **Виміряно.** Вхідний `.onnx` — чистий **`U8S8` per-channel `QDQ`** (`350 Q + 350 DQ` `UINT8` для активацій і `206` per-channel `DQ` для `103` ваг `INT8` та `103` `bias` `INT32`). Після `ORT_ENABLE_ALL` граф стиснувся з **`1 271` до `396` вузлів**: злито **`98,3 %`** QDQ-обгорток (`906 → 15`: залишилося лише `14 DequantizeLinear` і `1 QuantizeLinear` на межах із `FP32`), а основні обчислення перетворилися на **`328` цілочисельних операторів** (`103 QLinearConv`, `97 QLinearSigmoid`, `97 QLinearMul`, `18 QLinearAdd`, `13 QLinearConcat`) і `3 NhwcMaxPool`.
* **Висновок.** У ORT формат QDQ не означає «розпакування у float перед кожним шаром»: перетворення `Q/DQ` на швах графа займають лише **`~0,9 %` часу** (`3,04 + 0,39 = 3,43 мс` у першому профілі). Ту саму фузію незалежно відтворено на x86 для `yolov8n_int8` (`795 → 264` вузли, `Q/DQ 218/344 → 1/14`).
* **Не перевірялося.** Профіль вбудованого в OpenCV ORT 1.25.1 (`ENGINE_ORT`) на ARM не знімався: для нього це поки припущення за аналогією.
* **Інший рушій.** `ENGINE_OPENCV` фузії QDQ не робить; причини повільності його `INT8` — у п. 3.4.

**Розподіл часу за операторами (`yolov8x`, `Ryzen 7 3800X`, pip `onnxruntime`, `5` warm runs):**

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

**Як пояснюються результати на рівні шарів:**

* **Виміряно: вузьке місце — сама `QLinearConv` (`81,6–82,1 %` часу), а не `Transpose` чи `Q/DQ`.** `15` нових `NHWC`-транспозицій майже безкоштовні (`1,97–2,58 мс`, `0,5–0,7 %`), а разом із `DQ` (`5,33 мс`) навіть дешевші за `FP32` `ReorderInput/ReorderOutput` (`20,50 мс`). Роздільні `QLinearSigmoid + QLinearMul` (`21,68 мс`) швидші за злитий `FP32` `QuickGelu` (`28,89 мс`). Приховані втрати `INT8` — у `QLinearConcat` (`20,87` проти `19,39 мс`) і `Resize` (`6,95` проти `≤ 2,43 мс`); причину `QLinearConcat` не встановлено (п. 6).
* **Виміряно: `memory-bound` проти `compute-bound` у згортках.**
  * `/model.1/conv` (`80→160`, `3×3`, `s=2`, `5,90 GFLOPs`) — **`1,44×` швидше** в `INT8` (`9,73 → 6,76 мс`; `606,2 GFLOPS` проти `872,5 GOPS`). Тензори входу й виходу в `FP32` займають `32,77 + 16,38 = 49,15 МБ`, а в `INT8` — `8,19 + 4,10 = 12,29 МБ`.
  * `/model.22/cv3.0/cv3.0.{0,1}/conv` (`320→320`, `3×3`, `80×80`, по `11,80 GFLOPs`, разом **`9,2 %`** мережі) — **`1,05×` і `0,94×`** (`13,64 → 13,05 мс` та `14,30 → 15,24 мс`): активація (`8,19 МБ`) і ваги (`3,69 МБ`) поміщаються в кеш навіть у `FP32` (пояснення через кеш — п. 6), де `AVX2/FMA` уже дає `824,9–864,8 GFLOPS` (`~77–80 %` піку на `~4,2 ГГц`).
* **Прискорення `INT8` на `Ryzen` мале, і це загальна властивість `Zen 2`, а не однієї моделі.** У профайлері `yolov8x` `INT8` швидший у `1,21×`, у `main.py` — у `1,14×`; повний бенчмарк (п. 4.1) дає для всіх чотирьох моделей `0,78–1,16×`. На `NB1042` `INT8` в ORT швидший у `2,9–5,2×` (п. 3.1): `Cortex-A76` має `SDOT`/`UDOT` (`asimddp`), що підвищують пік `INT8` у `4×` відносно `FP32`, а в `Zen 2` немає `VNNI`. Виміряна пропускна здатність окремих `INT8`-шарів на `Ryzen` (`~774–904 GOPS`) близька до `FP32 FMA` (`~998–1 152 GFLOPS` піку): без `VNNI` ефективний пік `INT8` дорівнює піку `FP32` (п. 2.1). Якість `INT8` ORT на `Ryzen` гірша, ніж на `NB1042` (п. 4.1). Чому якість гірша — у п. 6.
  * **Виміряно.** `yolov8x` + `ORT`: `Ryzen` швидший у `FP32` у **`7,32×`** (`377,8` проти `2764,6 мс`), а в `INT8` — лише у **`2,09×`** (`330,5` проти `690,1 мс`, `780,0` проти `373,6 GOPS`).

### 5. Порівняння `NB1042` і `Ryzen`

| Модель | `NB1042` `FP32`, мс | `Ryzen` `FP32`, мс | `Ryzen` швидший у `FP32` | `NB1042` `INT8`, мс | `Ryzen` `INT8`, мс | `Ryzen` швидший в `INT8` | Найкраще взагалі: `NB1042` → `Ryzen`, мс |
| :----- | :-----------------: | :----------------: | :----------------------: | :-----------------: | :----------------: | :----------------------: | :--------------------------------------: |
| `yolov8n` | `132,9` | `24,0` | `5,54×` | `45,1` | `30,8` | `1,46×` | `45,1` (`INT8`) → `24,0` (`FP32`), `1,88×` |
| `yolov8s` | `342,9` | `58,5` | `5,86×` | `115,1` | `61,3` | `1,88×` | `115,1` (`INT8`) → `58,5` (`FP32`), `1,97×` |
| `yolov8s-oiv7` | `452,5` | `73,6` | `6,15×` | `104,5` | `69,7` | `1,50×` | `104,5` (`INT8`) → `69,7` (`INT8`), `1,50×` |
| `yolov8x` | `2956,7` | `390,6` | `7,57×` | `607,0` | `337,7` | `1,80×` | `607,0` (`INT8`) → `337,7` (`INT8`), `1,80×` |

* У `FP32` `Ryzen` швидший у `5,5–7,6×` (пік `FP32` 8 ядер `Zen 2` — `1 075,2 GFLOPS` проти `201,6` у 4× `A76`, тобто у `5,3×`).
* В `INT8` розрив лише `1,5–1,9×`: на `NB1042` `INT8` прискорює ORT у `2,9–5,2×` (п. 3.1) завдяки `SDOT`, а на `Zen 2` без `VNNI` — ні.
* Найкраще на кожній машині: `NB1042` — `INT8` + `onnxruntime`, 4 потоки; `Ryzen` — `FP32` (крім `yolov8x`).

### 6. Відкриті питання

Тут зібрано все, що ще не перевірено. Решта висновків у розділі спирається на виміри.

| № | Питання | Що відомо | Як перевірити |
| :-: | :------ | :-------- | :------------ |
| 1 | Чи прискорить `INT8` на `ENGINE_OPENCV` перезбірка OpenCV з `NEON_DOTPROD` у базовому наборі | ядро `convInt8BlockNEON` є в коді, але компілюється лише з `CV_NEON_DOT` у `CPU_BASELINE` (п. 3.4) | перезібрати з `-DCPU_BASELINE="NEON;FP16;NEON_DOTPROD"`, повторити `profile_opencv_layers.py` (п. 7.2) |
| 2 | Чому якість `INT8` ORT на `Ryzen` гірша (`recall` нижчий на `0,01–0,08`, `box px` у `2,9–4,0×` більший) | на тій самій машині `auto` `INT8` дає кращу якість, ORT на `NB1042` — теж (п. 4.1); гіпотеза — насичення `U8S8` у `int16` (`VPMADDUBSW`) на `AVX2` без `VNNI`, проти якого документація ORT радить `reduce_range` | квантизація з `reduce_range` (у `quantize_onnx.py` прапорця поки немає); переконатися, що файли моделей ті самі, що на `NB1042` |
| 3 | На `NB1042` 5-й і 6-й vCPU потрапляють на `A55` чи їх відсуває хост Windows | симптом однаковий (п. 3.2); зсередини WSL2 тип ядра не видно | Диспетчер завдань Windows під час прогону з 5 потоками; `grep -E '^processor\|CPU part' /proc/cpuinfo` |
| 4 | Чому OpenCV і ORT `INT8` страждають від зайвих потоків менше, ніж ORT `FP32` | розрахунок для рівних часток збігається лише з ORT `FP32` (п. 3.2) | гіпотези: динамічний розподіл роботи в OpenCV (TBB); більша непаралельна частка або дрібніший поділ роботи в `INT8`-ядрах ORT |
| 5 | Шум між прогонами | `yolov8n` `FP32` з 4 потоками: `172,3` проти `122,7 мс` (`auto`) і `132,9` проти `108,7 мс` (ORT); `yolov8x` `auto` `INT8`: `9071` проти `7090 мс`; розкид однакових конфігурацій до ~`15 %` (п. 3.1) | повтори окремо, у перемішаному порядку, з паузами на охолодження |
| 6 | Просідання `recall` у `yolov8s-oiv7` (`0,823` на `NB1042`, `0,742` ORT на `Ryzen`) | калібрування на `COCO128` для моделі з `601` класом; детекції біля порога `conf 0,25`; високий `cls Δ` при малому `|Δs|` (п. 3.5) | `benchmark.py --conf 0.15`; `--protect tail+final`; `--calib-method percentile` (`--max-calib 16`) або `entropy`; калібрування кадрами, схожими на OIV7; `p99` для `cls Δ`; більша вибірка |
| 7 | `yolov8s-oiv7` проти `yolov8s` на `NB1042` | `+22 %` часу `INT8` при `+3,8 %` обчислень; на `auto` `oiv7` швидша (п. 3.5) | гіпотези: більший `FP32`-хвіст голови (`Sigmoid`/`DQ` на ≈ `5 млн` елементів); тротлінг (порядок прогонів `oiv7` → `x` → `s` → `n`) |
| 8 | Деталі профілю ORT на `Ryzen` | `QLinearConcat` дорожчий за `FP32`-`Concat`; `INT8` прискорює лише частину згорток (п. 4.3) | гіпотези: переквантування різних `scale`/`zero_point`; кеш L3 `2 × 16 МБ` (по одному на `CCX`): `12,29 МБ` уміщуються, `49,15 МБ` — ні |
| 9 | Чому частки піку малих моделей низькі | `yolov8n` завантажує 4 ядра гірше за `yolov8x` (п. 3.1–3.2) | гіпотеза — більша частка операцій, обмежених пам'яттю (`Concat`, `Resize`, `Sigmoid`, Q/DQ); профіль ORT по шарах на `NB1042` (п. 7.1) |
| 10 | Повнота профілю `ENGINE_OPENCV` на ARM | профіль лише `yolov8n`, без прогону з одним потоком (п. 3.4) | `profile_opencv_layers.py` з `--threads 1` і для `yolov8s`/`yolov8x` |
| 11 | Наскрізний `FPS` у найкращих режимах | виміряно лише `forward` | `main.py --headless` (рядок `[Summary]`) з командами п. 1 |
| 12 | Пік і частки на `Ryzen` | частота `4,2 ГГц` і кількість vCPU не перевірені | `nproc`, `lscpu`, частота під навантаженням |
| 13 | `Adreno 680` і `Hexagon 690` у WSL2 | не перевірялося (п. 2.4) | `ls -l /dev/dxg; ls /usr/lib/wsl/lib; clinfo; vulkaninfo --summary` |

### 7. Методика: скрипти й команди

Усі команди виконую з кореня проєкту в `~/onnx-env`. Результати пишу в `out/`.

#### 7.1. Профайлінг ONNX Runtime

Скрипти 1.1–1.2 використовують pip-пакет `onnxruntime` (версії 1.29–1.32 на момент замірів), а **не** ONNX Runtime 1.25.1, вбудований в OpenCV (`ENGINE_ORT`). Вхід — нулі: для щільних згорток це допустиме, але реальний кадр надійніший. Скрипт 1.3 працює лише з `ENGINE_OPENCV`.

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

#### 7.2. Пошаровий профіль `cv2.dnn` (`ENGINE_OPENCV`)

**1.3. Пошаровий профіль `cv2.dnn` (`ENGINE_OPENCV`)** — `scripts/profile_opencv_layers.py`:

```bash
# потоки за замовчуванням; --csv зберігає таблицю всіх шарів
~/onnx-env/bin/python scripts/profile_opencv_layers.py \
    --models models/yolov8n.onnx models/yolov8n_int8.onnx \
    --image data/eval/coco128_000000000529.jpg --threads 0 --runs 20 --csv out/prof_n_t0.csv

# один потік: чи пов'язана повільність INT8 з паралелізацією
~/onnx-env/bin/python scripts/profile_opencv_layers.py \
    --models models/yolov8n.onnx models/yolov8n_int8.onnx \
    --image data/eval/coco128_000000000529.jpg --threads 1 --runs 10

# без dispatch-оптимізацій (NEON_DOTPROD тощо): чи користується ними ядро INT8
~/onnx-env/bin/python scripts/profile_opencv_layers.py \
    --models models/yolov8n_int8.onnx \
    --image data/eval/coco128_000000000529.jpg --runs 10 --top 0 --no-opt
```

Час шару береться з `net.getPerfProfile()` (в OpenCV 5.1 тік дорівнює 1 нс), для кожного шару — медіана за `--runs` прогонів. Скрипт друкує суму шарів у відсотках від виміряного `forward()`: якщо вона суттєво менша за 100 %, висновки по шарах ненадійні (у замірах нижче — 94–99 %). Імена шарів беруться після першого `forward()`, бо рушій перебудовує граф.

#### 7.3. Масштабування за потоками

На `NB1042` — `T` від 1 до 6; на `Ryzen` — `1 2 4 6 8 12 16` (не більше за `nproc`). Для `INT8` у `--models` додаю `models/yolov8n_int8.onnx` (перша модель — еталон).

```bash
# 0. скільки ядер бачить WSL2 (виміряно: 6 CPU; частот і типу ядер lscpu -e у WSL2 не показує)
nproc; lscpu -e; ~/onnx-env/bin/python -c "import cv2; print(cv2.getNumThreads())"
grep -E '^processor|CPU part' /proc/cpuinfo   # чи віддає гіпервізор різні коди ядер (не перевірено)

# 1. скалювання по потоках: власний рушій OpenCV
for T in 1 2 3 4 5 6; do
  echo "== cv2.dnn/opencv, threads=$T =="
  ~/onnx-env/bin/python scripts/benchmark.py --models models/yolov8n.onnx --images data/eval \
    --max-images 8 --runtimes opencv --dnn-engine opencv --threads $T --runs 15
done

# 2. те саме для onnxruntime напряму (окремий запуск: не змішувати з --dnn-engine ort)
for T in 1 2 3 4 5 6; do
  echo "== onnxruntime, threads=$T =="
  ~/onnx-env/bin/python scripts/benchmark.py --models models/yolov8n.onnx --images data/eval \
    --max-images 8 --runtimes onnxruntime --threads $T --runs 15
done

# 3. розклад за операторами ORT: скрипт 7.1 (1.2), у profile() підставити потрібну модель
```

#### 7.4. Перевірка потоків вбудованого ORT

```bash
cd ~/PyProjects/yolo_opencv_onnx && mkdir -p out
for T in 4 6; do
  echo "== cv2.dnn/ort, threads=$T =="
  ~/onnx-env/bin/python scripts/benchmark.py --models models/yolov8n.onnx models/yolov8n_int8.onnx \
    --images data/eval --max-images 8 --runtimes opencv --dnn-engine ort --threads $T --runs 15
done 2>&1 | tee out/ort_threads_check.txt
```

```bash
cd ~/PyProjects/yolo_opencv_onnx && mkdir -p out
for P in "taskset -c 0-3" ""; do
  echo "== cv2.dnn/ort ${P:-без taskset} =="
  $P nproc
  $P ~/onnx-env/bin/python scripts/benchmark.py --models models/yolov8n.onnx models/yolov8n_int8.onnx \
    --images data/eval --max-images 8 --runtimes opencv --dnn-engine ort --runs 15
done 2>&1 | tee out/ort_taskset_check.txt
```

#### 7.5. Повний перемір усіх моделей

Усі чотири моделі, `FP32` і `INT8`, три варіанти рушія; пауза `60 с` між моделями проти тротлінгу:

```bash
cd ~/PyProjects/yolo_opencv_onnx && mkdir -p out
for M in yolov8n yolov8s yolov8s-oiv7 yolov8x; do
  echo "=== $M: cv2.dnn/auto, 4 потоки ==="
  ~/onnx-env/bin/python scripts/benchmark.py --models models/$M.onnx models/${M}_int8.onnx \
    --images data/eval --runtimes opencv --dnn-engine auto --threads 4 --runs 20
  echo "=== $M: cv2.dnn/ort, 4 потоки ==="
  ~/onnx-env/bin/python scripts/benchmark.py --models models/$M.onnx models/${M}_int8.onnx \
    --images data/eval --runtimes opencv --dnn-engine ort --threads 4 --runs 20
  echo "=== $M: onnxruntime напряму, 4 потоки ==="
  ~/onnx-env/bin/python scripts/benchmark.py --models models/$M.onnx models/${M}_int8.onnx \
    --images data/eval --runtimes onnxruntime --threads 4 --runs 20
  sleep 60
done 2>&1 | tee out/bench_t4.txt
```

`cv2.dnn/ort` і `onnxruntime` запускаються окремими процесами, щоб не завантажувати дві копії ONNX Runtime в один процес. `yolov8x` на `auto INT8` займає ≈ `7 с` на прохід, тому весь цикл триває кілька десятків хвилин.

На `Ryzen` замість `--threads 4` — `--threads 12` (п. 4.2).

### 8. Довідкові виміри

#### 8.1. Старий замір (WSL2 ARM64, збірка з `ENGINE_ORT`)

Виміряно: старий `quantize_onnx.py` (DFL-Conv був INT8) і старий `benchmark.py` (CosSim/MAE). **Це історичні числа** (частки піку в них рахувалися для 8 ядер, хоча WSL2 має 6 vCPU): їх знято іншим скриптом, кадром і до зміни квантизації, тому вони не порівнюються напряму з таблицями п. 3; актуальні виміри — там.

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

#### 8.2. Вимірювання на x86 у тестовому середовищі (для довідки, не для ARM `NB1042`)

Умови: Linux x86_64, 2 ядра, pip wheel `opencv-python-headless 5.1.0` (**без** ONNX Runtime), `onnxruntime` з pip, `640×640`, калібрування на 64 кадрах COCO128, перевірка на 32 **інших** кадрах COCO128, `minmax`, `--protect tail`. Один прогін на кожну комірку.

| Модель | Рушій | FP32, мс | INT8, мс | Прискорення | recall / precision (INT8 проти FP32) |
| :----- | :---- | :------: | :------: | :---------: | :----------------------------------: |
| `yolov8n` | `cv2.dnn` (`ENGINE_OPENCV`) | 68,1 | 69,7 | ≈ 1× | 0,917 / 0,923 |
| `yolov8n` | `onnxruntime` напряму | 89,0 | 48,7 | 1,8× | 0,910 / 0,903 |
| `yolov8s` | `cv2.dnn` (`ENGINE_OPENCV`) | 219,1 | 145,6 | 1,5× | 0,883 / 0,962 |
| `yolov8s` | `onnxruntime` напряму | 211,2 | 81,5 | 2,6× | 0,865 / 0,961 |

Для YOLO11n на `onnxruntime`: 81,4 → 49,1 мс, recall / precision 0,951 / 0,925. Середній IoU збіглих детекцій ≈ 0,96, середня похибка координат ≈ 1,5 px.

Висновки (в межах цих вимірювань):

* INT8 втрачає приблизно 5–12 % детекцій FP32 на цій вибірці з 32 кадрів: це **не «безкоштовне» стиснення**. Вибірка мала, довірчі інтервали широкі.
* **Прискорення INT8 залежить від рушія, моделі й платформи.** На цьому x86 `ENGINE_OPENCV` дає ≈ 1× для `yolov8n` і 1,5× для `yolov8s`, а `onnxruntime` — 1,8× і 2,6×. На `Snapdragon 8cx Gen 2` той самий `ENGINE_OPENCV` дає **сповільнення** у 2,07–2,67× (п. 3.4–3.5). Причина — набір інструкцій: тестовий Xeon має `AVX512_VNNI`, для якого в OpenCV є швидке ядро `INT8`, а для ARM у нашій збірці такого ядра немає (п. 3.4). Міряти треба на цільовому пристрої.
* `cv2.dnn` на FP32 дає той самий вихід, що й `onnxruntime` (різниця `0.00` на `yolov8n`).
* `ENGINE_ORT` у цьому середовищі перевірити неможливо (wheel без ORT): поведінку на нашій збірці підтверджують лише заміри на `NB1042`.

***

## Глосарій: `forward` і фузія QDQ

### `forward`

`forward` — один прямий прохід мережі: вхідний тензор → вихідний тензор, без навчання. У проєкті це `net.forward()` у `cv2.dnn` або `session.run()` в ONNX Runtime, тобто `forward()` у `src/detectors/runtime.py`.

* **Входить у час `forward`:** лише робота моделі від підготовленого тензора (`1×3×640×640`, `float32`, значення `0…1`) до «сирого» виходу (`1×84×8400` для 80 класів).
* **Не входить:** letterbox і `blobFromImage` до проходу, а також декодування й NMS після нього.
* **`infer` у `main.py`** вимірює той самий інтервал (у `infer()` таймер стоїть навколо `forward()`), тому `infer mean` у `[Summary]` дорівнює `forward`.
* **Наскрізний `FPS`** додатково враховує читання кадра, препроцесинг, декодування й малювання, тому він нижчий (на `Ryzen`: `infer` `34,4 мс`, наскрізно `19,9 FPS`).

### Фузія QDQ

Величини, які є у виразах нижче:

| Символ | Зміст | Форма | Діапазон |
| :----- | :---- | :---- | :------- |
| $x$ | float-тензор активації | наприклад $N \times C \times H \times W$ | довільні дійсні значення |
| $s$ | scale (масштаб квантизації) | скаляр або вектор по каналах | $s > 0$ |
| $z$ | zero point (нуль квантизації) | скаляр або вектор по каналах | ціле, для `uint8` $z \in [0, 255]$ |
| $q$ | квантизоване значення | та сама форма, що й $x$ | ціле, $q \in [q_{\min}, q_{\max}] = [0, 255]$ |

$$q = \mathrm{clip}\big(\mathrm{round}(x / s) + z,\; q_{\min},\; q_{\max}\big), \qquad \hat{x} = s \cdot (q - z)$$

Перший вираз — `QuantizeLinear` (Q), другий — `DequantizeLinear` (DQ). У форматі QDQ кожна згортка записана як `DQ → Conv → Q`: файл лише **декларує**, що вхід і вихід квантизовані, а `Conv` у такому графі рахується у float.

Фузія робить дві речі:

1. **Злиття в один цілочисельний оператор.** `DQ → Conv → Q` стає одним `QLinearConv`: він приймає цілі входи, накопичує суму в `int32` і одразу перекодовує її в цілий вихід з новими $s$ і $z$. Проміжного float-тензора немає.
2. **Скасування пар `Q → DQ` між сусідніми операторами.** Якщо вихід одного оператора квантизовано з тими самими $s$ і $z$, з якими наступний його розквантизує, пара є тотожністю в цілій області й видаляється: ціле значення йде далі напряму.

Якщо $s$ чи $z$ різні, скасування неможливе, і значення треба перекодувати в інший масштаб (гіпотеза: саме це робить `QLinearConcat` повільнішим за `FP32`-`Concat`, не перевірено). Q/DQ лишаються там, де наступний оператор не вміє рахувати в INT8 (хвіст із `Softmax`, DFL-згортка в `FP32`): у графі `yolov8x_int8` після фузії залишилося `15` із `906`.

**Де фузія є, а де ні (виміряно):** ORT на x86 її робить (`yolov8x`: `906 → 15`, `yolov8n`: `795 → 264` вузли). `ENGINE_OPENCV` виконує кожну Q/DQ окремим шаром (`306` шарів у `yolov8n`, `22 %` суми шарів на ARM) і не зливає їх зі згорткою; деталі — у розділі «Результати», п. 3.4.

***

## Джерела

* OpenCV 5.1 release wiki: https://github.com/opencv/opencv/wiki/OpenCV-5.1
* OpenCV DNN Engine Selection: https://docs.opencv.org/5.0/main_modules/dnn_engine_selection.html
* OpenCV FFmpeg detection (`detect_ffmpeg.cmake`): https://github.com/opencv/opencv/blob/4.x/modules/videoio/cmake/detect_ffmpeg.cmake
* FFmpeg devices documentation: https://www.ffmpeg.org/ffmpeg-devices
* Ultralytics (YOLOv8/YOLO11/YOLO26, AGPL-3.0): https://github.com/ultralytics/ultralytics
* ONNX Runtime quantization: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
* Arm Cortex-A76 Software Optimization Guide: https://documentation-service.arm.com/static/5ed4bd67ca06a95ce53f917d
* NVIDIA Jetson Orin: https://www.nvidia.com/en-eu/autonomous-machines/embedded-systems/jetson-orin/
* GeForce RTX 3060 12GB (flopper.io, сторонній агрегатор): https://flopper.io/gpu/nvidia-geforce-rtx-3060-12gb
* CUDA on WSL User Guide: https://docs.nvidia.com/cuda/wsl-user-guide/index.html
* DirectX ❤ Linux (GPU-паравіртуалізація в WSL2): https://devblogs.microsoft.com/directx/directx-heart-linux/
* Agner Fog, Instruction tables (розділ AMD Zen 2): https://www.agner.org/optimize/instruction_tables.pdf
* Qualcomm Hexagon (Wikipedia): https://en.wikipedia.org/wiki/Qualcomm_Hexagon
* Snapdragon 8cx vs 8cx Gen 2 (cpu-monkey): https://www.cpu-monkey.com/en/compare_cpu-qualcomm_snapdragon_8cx-vs-qualcomm_snapdragon_8cx_gen._2
