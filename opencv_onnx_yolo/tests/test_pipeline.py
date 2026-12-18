from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.capture import CaptureEngine, ThreadedCapture, resolve_v4l2_index
from src.detector import decode_yolov8_output
from src.draw import draw_detections, draw_hud
from src.preprocess import letterbox, preprocess_image, scale_boxes
from scripts.quantize_onnx import find_head_nodes_to_exclude


class TestPreprocess(unittest.TestCase):
    def test_letterbox_640x480_to_640x640(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        padded, info = letterbox(img, 640)
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertEqual(info.pad_left, 0)
        self.assertEqual(info.pad_top, 80)
        self.assertAlmostEqual(info.ratio_x, 1.0, places=5)
        self.assertAlmostEqual(info.ratio_y, 1.0, places=5)

    def test_preprocess_bgr_to_rgb_nchw_float32(self) -> None:
        # Чисто червоний піксель у BGR = (0, 0, 255)
        img = np.full((480, 640, 3), (0, 0, 255), dtype=np.uint8)
        blob, info = preprocess_image(img, 640)
        self.assertEqual(blob.shape, (1, 3, 640, 640))
        self.assertEqual(blob.dtype, np.float32)
        # У центрі кадру (y=320, x=320) RGB = (1.0, 0.0, 0.0)
        self.assertAlmostEqual(float(blob[0, 0, 320, 320]), 1.0, places=5)
        self.assertAlmostEqual(float(blob[0, 1, 320, 320]), 0.0, places=5)
        self.assertAlmostEqual(float(blob[0, 2, 320, 320]), 0.0, places=5)
        # На верхньому полі (y=10) сірий padding 114/255
        self.assertAlmostEqual(float(blob[0, 0, 10, 320]), 114.0 / 255.0, places=4)
        self.assertEqual(info.pad_top, 80)

    def test_scale_boxes_round_trip(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        _, info = letterbox(img, 640)
        orig_box = np.array([[100.0, 50.0, 500.0, 600.0]], dtype=np.float32)
        lb_box = orig_box.copy()
        lb_box[:, [0, 2]] = lb_box[:, [0, 2]] * info.ratio_x + info.pad_left
        lb_box[:, [1, 3]] = lb_box[:, [1, 3]] * info.ratio_y + info.pad_top
        recovered = scale_boxes(lb_box, info)
        np.testing.assert_allclose(recovered, orig_box, atol=1e-3)


class TestDecodeAndDraw(unittest.TestCase):
    def test_decode_yolov8_with_class_aware_nms(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        _, info = preprocess_image(img, 640)

        # (1, 84, 8400): 4 координати + 80 класів
        out = np.zeros((1, 84, 8400), dtype=np.float32)
        # Два сильно перекритих бокси класу 0 ("person") — NMS має лишити кращий (0.90)
        out[0, :4, 10] = [320, 320, 100, 200]
        out[0, 4 + 0, 10] = 0.90
        out[0, :4, 11] = [322, 320, 100, 200]
        out[0, 4 + 0, 11] = 0.70
        # Третій бокс у тому ж місці, але клас 2 ("car") — class-aware NMS має зберегти!
        out[0, :4, 12] = [320, 320, 100, 200]
        out[0, 4 + 2, 12] = 0.80

        dets = decode_yolov8_output(out, info, conf_thres=0.25, iou_thres=0.45, class_names=["person", "bicycle", "car"])
        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0].class_name, "person")
        self.assertAlmostEqual(dets[0].score, 0.90, places=4)
        # У вихідному 640x480: y = 320 - 80 = 240 ± 100 -> [140, 340]
        self.assertAlmostEqual(dets[0].y1, 140.0, places=1)
        self.assertAlmostEqual(dets[0].y2, 340.0, places=1)
        self.assertEqual(dets[1].class_name, "car")

        # Перевірка малювання
        drawn = draw_detections(img.copy(), dets)
        draw_hud(drawn, "V4L2", "ENGINE_ORT", 18.5, 30.0, len(dets))
        self.assertEqual(drawn.shape, img.shape)


class TestCaptureHelpers(unittest.TestCase):
    def test_resolve_v4l2_index(self) -> None:
        self.assertEqual(resolve_v4l2_index(0), 0)
        self.assertEqual(resolve_v4l2_index("2"), 2)
        self.assertEqual(resolve_v4l2_index("/dev/video0"), 0)
        self.assertEqual(resolve_v4l2_index("/dev/video12"), 12)

    def test_threaded_capture(self) -> None:
        class FakeEngine(CaptureEngine):
            name = "Fake"

            def __init__(self) -> None:
                self.i = 0

            def read(self):
                if self.i >= 5:
                    return False, None
                f = np.full((16, 16, 3), self.i, dtype=np.uint8)
                self.i += 1
                return True, f

            def release(self) -> None:
                pass

        tc = ThreadedCapture(FakeEngine())
        ok, frame = tc.read()
        self.assertTrue(ok)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (16, 16, 3))
        tc.release()


class TestQuantizeHeadProtection(unittest.TestCase):
    def test_find_head_nodes_stops_at_conv(self) -> None:
        nodes = [
            SimpleNamespace(name="backbone_conv", op_type="Conv", input=["images"], output=["f1"]),
            SimpleNamespace(name="head_cls_conv", op_type="Conv", input=["f1"], output=["cls_logits"]),
            SimpleNamespace(name="head_box_conv", op_type="Conv", input=["f1"], output=["box_dfl"]),
            SimpleNamespace(name="head_sigmoid", op_type="Sigmoid", input=["cls_logits"], output=["cls_prob"]),
            SimpleNamespace(name="head_softmax", op_type="Softmax", input=["box_dfl"], output=["box_prob"]),
            SimpleNamespace(name="head_concat", op_type="Concat", input=["box_prob", "cls_prob"], output=["output0"]),
        ]
        graph = SimpleNamespace(node=nodes, output=[SimpleNamespace(name="output0")])
        fake_model = SimpleNamespace(graph=graph)

        excl = find_head_nodes_to_exclude(fake_model, exclude_final_convs=False)
        self.assertEqual(excl, ["head_concat", "head_sigmoid", "head_softmax"])

        excl_with_convs = find_head_nodes_to_exclude(fake_model, exclude_final_convs=True)
        self.assertEqual(
            excl_with_convs,
            ["head_box_conv", "head_cls_conv", "head_concat", "head_sigmoid", "head_softmax"],
        )
        self.assertNotIn("backbone_conv", excl_with_convs)


if __name__ == "__main__":
    unittest.main()
