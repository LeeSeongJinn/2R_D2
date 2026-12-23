import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import cv2
import numpy as np
from vision.settings import load_config
from vision.detection.detector import analyze
from vision.grasp.geometry import estimate as estimate_bottle

CFG = load_config()["vision_probe"]


def estimate(mask):
    return estimate_bottle(mask, CFG["bottle"])


def silhouette(deg):
    # Rotated synthetic body with a neck and cap, canonical long axis = x.
    mask = np.zeros((360, 360), np.uint8)
    polygon = np.array(
        [
            [-120, -34],
            [75, -34],
            [100, -14],
            [120, -14],
            [120, 14],
            [100, 14],
            [75, 34],
            [-120, 34],
        ]
    )
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    pts = polygon @ [[c, s], [-s, c]] + 180
    cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
    return mask


def error(a, b):
    return abs((a - b + 90) % 180 - 90)


class TestMask(unittest.TestCase):
    def test_rotation_and_width(self):
        for a in [0, 15, 30, 45, 60, 90, 117, 150, 179]:
            with self.subTest(angle=a):
                r = estimate(silhouette(a))
                self.assertEqual(r["status"], "candidate_2d")
                self.assertLess(error(r["body_axis_deg"], a), 1)
                self.assertLess(error(r["closing_axis_deg"], a + 90), 1)
                self.assertLess(abs(r["width_px"] - 69), 3)
                self.assertLess(np.linalg.norm(np.array(r["center_px"]) - 180), 10)

    def test_round_top(self):
        m = np.zeros((200, 200), np.uint8)
        cv2.circle(m, (100, 100), 50, 1, -1)
        self.assertEqual(estimate(m)["status"], "uncertain_axis")

    def test_clipped(self):
        self.assertEqual(estimate(silhouette(0)[:, 100:])["status"], "clipped")

    def test_empty(self):
        self.assertEqual(estimate(np.zeros((5, 5)))["status"], "empty_mask")

    def test_tiny(self):
        self.assertEqual(estimate(np.eye(10))["status"], "too_small")

    def test_split(self):
        m = silhouette(0)
        m[:, 180] = 0
        self.assertEqual(estimate(m)["status"], "fragmented")

    def test_hole(self):
        m = silhouette(0)
        m[175:185, 100:260] = 0
        self.assertEqual(estimate(m)["status"], "no_stable_body")

    def test_unusable_detection(self):
        for count, reason in [
            (0, "not_detected"),
            (1, "no_mask"),
            (2, "multiple_bottles"),
        ]:
            with self.subTest(count=count):
                model = Mock()
                model.predict.return_value = [
                    SimpleNamespace(
                        boxes=[None] * count, masks=None, speed={"inference": 1.0}
                    )
                ]
                report, mask = analyze(model, np.zeros((20, 20, 3)), CFG)
                self.assertEqual(report["status"], reason)
                self.assertNotIn("center_px", report)
                self.assertIsNone(mask)


class OneBox:
    conf = [0.9]

    def __len__(self):
        return 1


def test_cup_is_segmented_without_bottle_grasp():
    image = np.zeros((360, 360, 3), np.uint8)
    mask = silhouette(30)
    model = Mock()
    output = Mock()
    output.boxes = OneBox()
    output.speed = {"inference": 10}
    output.masks.data = [Mock()]
    output.masks.data[0].cpu.return_value.numpy.return_value = mask
    model.predict.return_value = [output]
    report, actual = analyze(model, image, CFG, target="cup")
    assert model.predict.call_args.kwargs["classes"] == [CFG["classes"]["cup"]]
    assert report["status"] == "mask_only"
    assert "center_px" not in report
    assert "closing_axis_deg" not in report
    np.testing.assert_array_equal(actual, mask)


def test_restore_original_coordinates_after_retry():
    image = np.zeros((360, 480, 3), np.uint8)
    expected = np.zeros(image.shape[:2], np.uint8)
    expected[50:115, 70:310] = 1
    model = Mock()
    miss = SimpleNamespace(boxes=[], masks=None, speed={"inference": 1})
    hit = Mock()
    hit.boxes = OneBox()
    hit.speed = {"inference": 1}
    hit.masks.data = [Mock()]
    hit.masks.data[0].cpu.return_value.numpy.return_value = np.rot90(expected, -1)
    model.predict.side_effect = [[miss], [hit]]
    cfg = {**CFG, "rotations_ccw": [0, -90]}
    report, mask = analyze(model, image, cfg)
    assert report["attempts"] == 2
    assert report["status"] == "candidate_2d"
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_allclose(report["center_px"], [190, 82], atol=1)
