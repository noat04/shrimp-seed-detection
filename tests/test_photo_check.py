import unittest

import numpy as np
from PIL import Image

from ai_service.photo_check import check_photo


def codes(image, detections, max_det=1000, summary=None):
    return {w["code"] for w in check_photo(image, detections, max_det, summary or {})}


def det(size, conf=0.9):
    return {"confidence": conf, "box": {"x1": 0, "y1": 0, "x2": size, "y2": size}}


def textured(width, height):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(90, 200, (height, width, 3), dtype=np.uint8))


class PhotoCheckTest(unittest.TestCase):
    def test_good_photo_has_no_warning(self):
        self.assertEqual(codes(textured(1800, 1200), [det(36)] * 50), set())

    def test_small_image_and_empty_result_are_flagged(self):
        self.assertLessEqual({"low_resolution", "no_detection"}, codes(textured(500, 400), []))

    def test_dark_and_flat_image_flagged(self):
        flat = Image.fromarray(np.full((1200, 1800, 3), 10, dtype=np.uint8))
        self.assertLessEqual({"too_dark", "blurry"}, codes(flat, [det(36)]))

    def test_shrimp_size_relative_to_image(self):
        self.assertIn("shrimp_too_small", codes(textured(1800, 1200), [det(5)]))
        self.assertIn("shrimp_too_large", codes(textured(1800, 1200), [det(300)]))

    def test_max_det_and_low_confidence(self):
        found = codes(textured(1800, 1200), [det(36)] * 3, max_det=3,
                      summary={"low_confidence_ratio": 0.8, "mean_confidence": 0.3})
        self.assertLessEqual({"max_det_reached", "low_confidence"}, found)


if __name__ == "__main__":
    unittest.main()
