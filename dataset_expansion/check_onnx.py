"""Evidence for thesis experiment 5: best.onnx (served without PyTorch) counts the same as best.pt.

Needs .venv26 plus onnxruntime 1.20.1 and the service's fastapi, cloudinary, python-dotenv, python-multipart:

  .venv26\\Scripts\\python.exe dataset_expansion\\check_onnx.py --service ..\\ChillShrimp_GROUP\\AI_SERVICE

Both models go through the service's own run_detection (app/main.py). Writes onnx_so_sanh.csv and onnx_tom_tat.txt
to docs/01_tong_quan/minh_chung/. Peak memory is measured in a separate process that loads only the ONNX service.
"""
import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True  # leave no __pycache__ in the service folder
OUT = Path(__file__).resolve().parents[1] / "docs/01_tong_quan/minh_chung"
SETTINGS = [(0.35, 0), (0.25, 0), (0.25, 320)]  # (conf, tile_size)
OLD_SETTINGS = [(0.35, 0), (0.35, 320), (0.25, 0)]  # used by the 138/138 run of 2026-11-15
ROOT = Path(__file__).resolve().parents[1]


def old_images():
    """The 39 images of the 138/138 run that can still be identified (it used 46; the other 7 picks are gone)."""
    patterns = [(ROOT.parent / "Demo_anh_mau", "*.jpg", "demo"),
                (ROOT / "dataset_v8/test/images", "*", "v8_test"),
                (ROOT / "dataset_v8/valid/images", "*", "v8_valid"),
                (ROOT / "dataset_v8/train/images", "A__real_004_x0_y0.jpg", "v8_train_cat")]
    return [(name, path) for folder, pattern, name in patterns for path in sorted(folder.glob(pattern))]


def peak_memory(service, image_path, long_side):
    """Run inside a fresh process: peak working set (MB) after one request-like detection."""
    import os

    os.environ["ORT_NUM_THREADS"] = "1"
    sys.path.insert(0, str(service))
    import psutil
    from app import main

    image = Image.open(image_path).convert("RGB")
    gain = long_side / max(image.size)
    image = image.resize((round(image.width * gain), round(image.height * gain)))
    main.run_detection(image, 0.35, 640, 1000, 0, 0.2, 0.5)
    assert "torch" not in sys.modules, "PyTorch was loaded, the figure would not be the service's"
    info = psutil.Process().memory_info()
    print(round(getattr(info, "peak_wset", info.rss) / 2**20))


def compare(service, old=False):
    sys.path.insert(0, str(service))
    from app import main
    from app.detector import Detection
    from ultralytics import YOLO

    from compare_v8_v9 import eval_sets

    class TorchDetector:
        """best.pt behind the interface of OnnxYoloDetector (RGB array in, Detection list out)."""

        def __init__(self, path):
            self.model = YOLO(str(path))
            self.names = self.model.names

        def predict(self, image_rgb, conf, imgsz, max_det):
            boxes = self.model.predict(image_rgb[..., ::-1].copy(), conf=conf, imgsz=imgsz, max_det=max_det,
                                       device="cpu", verbose=False)[0].boxes
            return [Detection(int(k), float(s), *map(float, b))
                    for b, s, k in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())]

        annotate = staticmethod(main.OnnxYoloDetector.annotate)

    pt, onnx = service / "models/best.pt", service / "models/best.onnx"
    detectors = {"pt": TorchDetector(pt), "onnx": main.OnnxYoloDetector(onnx)}
    if old:
        images, settings, suffix = old_images(), OLD_SETTINGS, "_39anh"
    else:
        sets = eval_sets()
        images = [(name, path) for name in ("test_A", "test_C", "plbaby_new", "mlpro_A", "mlpro_C") for path, _ in sets[name]]
        images += [("H4H8", path) for path, _ in sets["H4H8"]]
        settings, suffix = SETTINGS, ""
    rows, worst = [], 0.0
    for set_name, path in images:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        for conf, tile in settings:
            found = {}
            for key, detector in detectors.items():
                main.model = detector
                detections = main.run_detection(image, conf, 640, 1000, tile, 0.2, 0.5)[0]
                found[key] = np.array(sorted([list(d["box"].values()) for d in detections])).reshape(-1, 4)
            same = len(found["pt"]) == len(found["onnx"])
            diff = float(np.abs(found["pt"] - found["onnx"]).max()) if same and len(found["pt"]) else 0.0
            worst = max(worst, diff)
            rows.append([set_name, path.name, conf, tile, len(found["pt"]), len(found["onnx"]),
                         "trung" if same else "LECH", round(diff, 3) if same else ""])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"onnx_so_sanh{suffix}.csv", "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([["tap", "anh", "conf", "tile_size", "dem_pt", "dem_onnx", "ket_qua", "lech_khung_px"], *rows])

    test_image = max((p for _, p in images), key=lambda p: Image.open(p).width)
    memory = {}
    for side in () if old else (640, 2048, 4000):
        done = subprocess.run([sys.executable, __file__, "--service", str(service), "--memory", str(test_image), str(side)],
                              capture_output=True, text=True, check=True)
        memory[side] = int(done.stdout.strip().splitlines()[-1])

    matched = sum(r[6] == "trung" for r in rows)
    lines = [f"best.pt   sha256 {hashlib.sha256(pt.read_bytes()).hexdigest()}",
             f"best.onnx sha256 {hashlib.sha256(onnx.read_bytes()).hexdigest()}",
             f"So anh: {len(images)}; cau hinh (conf, tile_size): {settings}; so lan chay: {len(rows)}",
             f"So dem trung nhau: {matched}/{len(rows)}",
             f"Lech toa do khung lon nhat (cac lan trung so dem): {worst:.3f} px"]
    lines += [f"Bo nho dinh, anh canh dai {side} px: {mb} MB" for side, mb in memory.items()]
    (OUT / f"onnx_tom_tat{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--service", type=Path, required=True, help="AI_SERVICE folder that holds app/ and models/")
    ap.add_argument("--memory", nargs=2, metavar=("IMAGE", "LONG_SIDE"), help=argparse.SUPPRESS)
    ap.add_argument("--old", action="store_true", help="re-run the images of the 138/138 measurement")
    args = ap.parse_args()
    if args.memory:
        peak_memory(args.service.resolve(), args.memory[0], int(args.memory[1]))
    else:
        compare(args.service.resolve(), args.old)
