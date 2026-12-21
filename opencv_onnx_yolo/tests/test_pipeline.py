from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.capture import CaptureEngine, ThreadedCapture, resolve_v4l2_index
from src.detectors import Detection, load_class_names, resolve_imgsz
from src.detectors.detr import COCO91_IDS, decode_detr_output, preprocess_detr, split_outputs
from src.detectors.yolo import decode_yolov8_output
from src.metrics import AgreementStats, iou_xyxy
from src.draw import draw_detections, draw_hud
from src.preprocess import letterbox, preprocess_image, scale_boxes
from src.detectors.runtime import resolve_engine
from scripts.quantize_onnx import find_head_nodes_to_exclude

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError:  # onnx є лише в onnx-env/export-env
    onnx = None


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

    def test_decode_rejects_end2end_output(self) -> None:
        _, info = preprocess_image(np.zeros((480, 640, 3), dtype=np.uint8), 640)
        out = np.zeros((1, 300, 6), dtype=np.float32)
        out[0, 0] = [10, 20, 110, 220, 0.9, 25]
        with self.assertRaisesRegex(ValueError, "end-to-end"):
            decode_yolov8_output(out, info)

    def test_decode_accepts_two_class_model(self) -> None:
        _, info = preprocess_image(np.zeros((480, 640, 3), dtype=np.uint8), 640)
        out = np.zeros((1, 6, 8400), dtype=np.float32)
        out[0, :, 5] = [320, 320, 100, 200, 0.1, 0.8]
        dets = decode_yolov8_output(out, info)
        self.assertEqual([d.class_id for d in dets], [1])


class TestDetr(unittest.TestCase):
    def test_preprocess_stretches_and_normalizes(self) -> None:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (0, 0, 255)  # BGR: чистий червоний
        blob, info = preprocess_detr(img, 576, imagenet_norm=True)
        self.assertEqual((blob.shape, blob.dtype), ((1, 3, 576, 576), np.float32))
        np.testing.assert_allclose(
            blob[0, :, 0, 0], [(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225], atol=1e-5)
        self.assertEqual((info.pad_left, info.pad_top), (0, 0))

    def test_decode_maps_coco91_and_scales_boxes(self) -> None:
        _, info = preprocess_detr(np.zeros((480, 640, 3), dtype=np.uint8), 576, imagenet_norm=True)
        boxes = np.zeros((1, 300, 4), dtype=np.float32)
        logits = np.full((1, 300, 91), -10.0, dtype=np.float32)
        boxes[0, 7] = [0.5, 0.5, 0.5, 0.25]
        logits[0, 7, 28] = 3.0    # COCO-91: 28 = umbrella -> 25 у coco80.names
        logits[0, 9, 12] = 9.0    # невикористана категорія не має давати детекцію
        names = (Path(__file__).resolve().parent.parent / "config/coco80.names").read_text(encoding="utf-8").split("\n")
        for order in ((boxes, logits), (logits, boxes)):  # порядок виходів моделі не важливий
            dets = decode_detr_output(*split_outputs(order), info, 0.25, names)
            self.assertEqual([d.class_name for d in dets], ["umbrella"])
            self.assertAlmostEqual(dets[0].score, 0.9526, places=3)
            np.testing.assert_allclose([dets[0].x1, dets[0].y1, dets[0].x2, dets[0].y2], [160, 180, 480, 300], atol=0.01)

    def test_coco91_has_80_classes_and_names_files_match(self) -> None:
        self.assertEqual((len(COCO91_IDS), COCO91_IDS[0], COCO91_IDS[-1]), (80, 1, 90))
        root = Path(__file__).resolve().parent.parent / "config"
        for name, count in (("coco80.names", 80), ("coco80_uk.names", 80),
                            ("objects365.names", 365), ("objects365_uk.names", 365),
                            ("objects365_dfine.names", 365), ("objects365_dfine_uk.names", 365)):
            self.assertEqual(len(load_class_names(root / name)), count, name)

    def test_dfine_input_range_and_service_column(self) -> None:
        blob, info = preprocess_detr(np.full((480, 640, 3), 255, dtype=np.uint8), 640, imagenet_norm=False)
        np.testing.assert_allclose(blob, 1.0, atol=1e-6)
        boxes = np.full((300, 4), 0.5, dtype=np.float32)
        logits = np.full((300, 366), -10.0, dtype=np.float32)
        logits[3, 0] = 9.0  # стовпець 0 — службовий "None"
        logits[5, 1] = 3.0  # стовпець 1 — person, перший рядок файлу назв
        dets = decode_detr_output(boxes, logits, info, 0.25, ["person"])
        self.assertEqual([(d.class_id, d.class_name) for d in dets], [(0, "person")])

    def test_split_outputs_rejects_single_yolo_output(self) -> None:
        with self.assertRaises(ValueError):
            split_outputs([np.zeros((1, 84, 8400), dtype=np.float32)])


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


def build_mini_yolo_head():
    """Мінімальний граф зі структурою голови YOLOv8: backbone-Conv, два фінальні Conv (box 64 / cls 3 канали),
    DFL (Reshape->Transpose->Softmax->Conv з 1 вихідним каналом), декодування (Mul), Sigmoid для класів, Concat."""
    rng = np.random.default_rng(0)

    def w(name, *shape):
        return numpy_helper.from_array(rng.standard_normal(shape).astype(np.float32) * 0.1, name)

    init = [w("w_bb", 8, 3, 3, 3), w("w_box", 64, 8, 1, 1), w("w_cls", 3, 8, 1, 1), w("w_dfl", 1, 16, 1, 1),
            numpy_helper.from_array(np.array([1, 4, 16, 16], dtype=np.int64), "shape_dfl"),
            numpy_helper.from_array(np.array([1, 4, 16], dtype=np.int64), "shape_out"),
            numpy_helper.from_array(np.array([1, 3, 16], dtype=np.int64), "shape_cls"),
            numpy_helper.from_array(np.array([8.0], dtype=np.float32), "stride")]
    nodes = [
        helper.make_node("Conv", ["images", "w_bb"], ["f"], name="backbone", kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[2, 2]),
        helper.make_node("Conv", ["f", "w_box"], ["box"], name="box_final", kernel_shape=[1, 1]),
        helper.make_node("Conv", ["f", "w_cls"], ["cls"], name="cls_final", kernel_shape=[1, 1]),
        helper.make_node("Reshape", ["box", "shape_dfl"], ["box_r"], name="dfl_reshape"),
        helper.make_node("Transpose", ["box_r"], ["box_t"], name="dfl_transpose", perm=[0, 2, 1, 3]),
        helper.make_node("Softmax", ["box_t"], ["box_sm"], name="dfl_softmax", axis=1),
        helper.make_node("Conv", ["box_sm", "w_dfl"], ["box_d"], name="dfl_conv", kernel_shape=[1, 1]),
        helper.make_node("Reshape", ["box_d", "shape_out"], ["box_flat"], name="box_flat"),
        helper.make_node("Mul", ["box_flat", "stride"], ["box_px"], name="box_scale"),
        helper.make_node("Reshape", ["cls", "shape_cls"], ["cls_flat"], name="cls_flat"),
        helper.make_node("Sigmoid", ["cls_flat"], ["cls_p"], name="cls_sigmoid"),
        helper.make_node("Concat", ["box_px", "cls_p"], ["output0"], name="out_concat", axis=1),
    ]
    graph = helper.make_graph(
        nodes, "mini",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 7, 16])], init)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


@unittest.skipIf(onnx is None, "потрібен пакет onnx")
class TestQuantizeHeadProtection(unittest.TestCase):
    def test_tail_includes_dfl_conv_but_not_final_convs(self) -> None:
        model = build_mini_yolo_head()
        excl = find_head_nodes_to_exclude(model, "tail")
        self.assertIn("dfl_conv", excl)  # DFL-Conv (1 вихідний канал) лишається FP32
        self.assertIn("dfl_softmax", excl)
        self.assertIn("cls_sigmoid", excl)
        self.assertNotIn("backbone", excl)
        self.assertNotIn("box_final", excl)
        self.assertNotIn("cls_final", excl)

    def test_tail_plus_final_adds_final_convs_only(self) -> None:
        model = build_mini_yolo_head()
        excl = find_head_nodes_to_exclude(model, "tail+final")
        self.assertIn("box_final", excl)
        self.assertIn("cls_final", excl)
        self.assertNotIn("backbone", excl)

    def test_none_and_invalid(self) -> None:
        model = build_mini_yolo_head()
        self.assertEqual(find_head_nodes_to_exclude(model, "none"), [])
        with self.assertRaises(ValueError):
            find_head_nodes_to_exclude(model, "bogus")


class TestEngineResolution(unittest.TestCase):
    def test_ort_refused_when_opencv_built_without_ort(self) -> None:
        with mock.patch("src.detectors.runtime.opencv_has_onnxruntime", return_value=False):
            if hasattr(__import__("cv2").dnn, "ENGINE_ORT"):
                with self.assertRaises(RuntimeError):
                    resolve_engine("ort")

    def test_auto_and_opencv_never_pick_ort(self) -> None:
        import cv2
        ort = getattr(cv2.dnn, "ENGINE_ORT", None)
        for name in ("auto", "opencv"):
            const, _label = resolve_engine(name)
            if ort is not None and const is not None:
                self.assertNotEqual(const, int(ort))

    def test_unknown_engine(self) -> None:
        with self.assertRaises(ValueError):
            resolve_engine("magic")


class TestImgsz(unittest.TestCase):
    def test_from_model_shape_and_conflict(self) -> None:
        meta = {"input_shape": [1, 3, 320, 320], "imgsz": 320}
        self.assertEqual(resolve_imgsz(None, meta), (320, 320))
        self.assertEqual(resolve_imgsz(320, meta), (320, 320))
        with self.assertRaises(ValueError):
            resolve_imgsz(640, meta)
        self.assertEqual(resolve_imgsz(None, {}), (640, 640))


class TestMetrics(unittest.TestCase):
    def test_iou_and_agreement(self) -> None:
        a = Detection(0, 0, 10, 10, 0.9, 0, "a")
        b = Detection(0, 0, 10, 10, 0.8, 0, "a")
        c = Detection(0, 0, 10, 10, 0.8, 1, "b")
        self.assertAlmostEqual(iou_xyxy(a, b), 1.0)
        self.assertAlmostEqual(iou_xyxy(a, Detection(5, 0, 15, 10, 0.5, 0, "a")), 1 / 3, places=5)
        st = AgreementStats()
        st.add([a], [b, c])  # збіг по класу 0; c — зайва детекція іншого класу
        self.assertEqual((st.n_ref, st.n_cur, st.n_match), (1, 2, 1))
        self.assertAlmostEqual(st.recall, 1.0)
        self.assertAlmostEqual(st.precision, 0.5)
        self.assertAlmostEqual(st.mean_dscore, 0.1, places=5)


class TestBlobEquivalence(unittest.TestCase):
    def test_blob_matches_manual_numpy(self) -> None:
        import cv2
        rng = np.random.default_rng(1)
        img = rng.integers(0, 256, size=(300, 500, 3), dtype=np.uint8)
        blob, _ = preprocess_image(img, 640)
        padded, _ = letterbox(img, 640)
        manual = np.transpose(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None]
        np.testing.assert_allclose(blob, manual, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
