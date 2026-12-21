from __future__ import annotations

import sys
from pathlib import Path

import cv2


def main() -> None:
    print("OpenCV:", cv2.__version__, "|", cv2.__file__)

    info = cv2.getBuildInformation()
    for section in ("Video I/O:", "ONNX Runtime:", "OpenCL:", "Parallel framework:"):
        idx = info.find(section)
        if idx != -1:
            print(f"\n=== {section} ===")
            print(info[idx : idx + 650].rstrip())

    print("\n=== ENGINE константи у cv2.dnn ===")
    for k in sorted(dir(cv2.dnn)):
        if "ENGINE" in k or "ONNX" in k:
            print(f"  {k} = {getattr(cv2.dnn, k)!r}")

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.detectors.runtime import opencv_has_onnxruntime, resolve_engine

    print("\n=== Що реально буде використано ===")
    print("  OpenCV зібрано з ONNX Runtime:", opencv_has_onnxruntime())
    for name in ("auto", "opencv", "ort"):
        try:
            print(f"  --dnn-engine {name:6s} ->", resolve_engine(name))
        except RuntimeError as exc:
            print(f"  --dnn-engine {name:6s} -> ПОМИЛКА: {str(exc).splitlines()[0]}")

    print("\n=== readNetFromONNX.__doc__ ===")
    print(cv2.dnn.readNetFromONNX.__doc__)

    print("\n=== readNet.__doc__ ===")
    print(cv2.dnn.readNet.__doc__)

    print("\n=== Методи cv2.dnn.Net (engine/backend/target/onnx/prefer) ===")
    methods = [
        m for m in dir(cv2.dnn.Net)
        if any(tok in m.lower() for tok in ("engine", "backend", "target", "onnx", "prefer"))
    ]
    print(" ", methods)

    print("\n=== OpenCL runtime ===")
    print("  haveOpenCL:", cv2.ocl.haveOpenCL(), "| useOpenCL:", cv2.ocl.useOpenCL())
    if cv2.ocl.haveOpenCL():
        dev = cv2.ocl.Device.getDefault()
        print("  Device:", dev.name(), "| Vendor:", dev.vendorName())

    print("\n=== Окремий Python-пакет onnxruntime ===")
    try:
        import onnxruntime as ort
        print(f"  встановлено: {ort.__version__} | providers: {ort.get_available_providers()}")
    except ImportError:
        print("  не встановлено (для OpenCV ENGINE_ORT він і не обов'язковий)")


if __name__ == "__main__":
    main()
