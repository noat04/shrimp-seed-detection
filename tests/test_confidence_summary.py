"""Unit tests for the confidence summary and max_det flag added to the prediction response."""

from io import BytesIO
import unittest
from unittest.mock import patch

from fastapi import UploadFile
from PIL import Image
import torch
from ultralytics.engine.results import Results
import numpy as np

from ai_service import main


def det(confidence: float) -> dict:
    return {"class_id": 0, "class": "shrimp-seed", "confidence": confidence,
            "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1}}


class ConfidenceSummaryTests(unittest.TestCase):
    def test_empty_detections_have_no_summary(self):
        self.assertEqual(main.summarize_confidence([]), {"mean_confidence": None, "low_confidence_ratio": None})

    def test_mean_and_low_ratio(self):
        summary = main.summarize_confidence([det(0.9), det(0.3), det(0.2), det(0.6)])
        self.assertEqual(summary["mean_confidence"], 0.5)
        self.assertEqual(summary["low_confidence_ratio"], 0.5)

    def test_threshold_is_exclusive(self):
        self.assertEqual(main.summarize_confidence([det(0.4)])["low_confidence_ratio"], 0.0)


class FullDetector:
    """Returns three boxes whatever max_det is, as if the model hit the ceiling."""

    def predict(self, **kwargs):
        boxes = torch.tensor([[0, 0, 2, 2, 0.9, 0], [3, 3, 5, 5, 0.8, 0], [6, 6, 7, 7, 0.7, 0]], dtype=torch.float32)
        return [Results(orig_img=np.asarray(kwargs["source"])[..., ::-1].copy(), path="",
                        names={0: "shrimp-seed"}, boxes=boxes)]


class MaxDetFlagTests(unittest.IsolatedAsyncioTestCase):
    async def test_flag_is_set_when_count_reaches_max_det(self):
        buffer = BytesIO()
        Image.new("RGB", (8, 8), color="white").save(buffer, format="JPEG")
        asset = {"secure_url": "https://res.cloudinary.com/test/image/upload/a.jpg", "public_id": "a"}
        with (
            patch.object(main, "CLOUDINARY_CONFIGURED", True),
            patch.object(main, "get_model", return_value=FullDetector()),
            patch("cloudinary.uploader.upload", return_value=asset),
        ):
            response = await main.predict(UploadFile(filename="a.jpg", file=BytesIO(buffer.getvalue())),
                                          conf=0.25, imgsz=640, max_det=3)

        self.assertEqual(response["count"], 3)
        self.assertTrue(response["max_det_reached"])
        self.assertEqual(response["mean_confidence"], 0.8)


if __name__ == "__main__":
    unittest.main()
