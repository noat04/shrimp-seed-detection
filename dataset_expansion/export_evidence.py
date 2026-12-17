"""Write the evidence behind thesis section 4.6: per-image counts, annotated test images and copies of the training logs.

Run from the project root (needs .venv26, takes a few minutes):

  .venv26\\Scripts\\python.exe dataset_expansion\\export_evidence.py

Everything goes to docs/01_tong_quan/minh_chung/. Counting settings are those of compare_v8_v9.py
(imgsz 640, max_det 1000, whole image, no tiling).
"""
import csv
import hashlib
import shutil
import sys

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from compare_v8_v9 import ROOT, eval_sets, label_boxes

sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "docs/01_tong_quan/minh_chung"
NEW = ROOT / "runs/detect"
OLD = ROOT / "_archive/runs/detect"

# model name -> (run folder, confidence thresholds)
MODELS = {
    "v5_yolov8s_seed0": (OLD / "shrimp_domains_v3", [0.25]),
    "v5_yolo26s_seed0": (OLD / "shrimp_domains_yolo26s", [0.25]),
    "v6_yolov8s_seed0": (OLD / "v6_yolov8s_seed0_r2", [0.25]),
    "v6_yolo26s_seed0": (OLD / "v6_yolo26s_seed0", [0.25]),
    "v8_yolo26s_seed0": (NEW / "v8_yolo26s_seed0", [0.25, 0.30, 0.35]),
    "v8_yolo26s_seed1": (NEW / "v8_yolo26s_seed1", [0.25, 0.30]),
    "v8_yolo26s_seed2": (NEW / "v8_yolo26s_seed2", [0.25, 0.30]),
    "v9_yolo26s_seed0": (NEW / "v9_yolo26s_seed0", [0.30]),
    "v9_yolo26s_seed1": (NEW / "v9_yolo26s_seed1", [0.30]),
    "v9_yolo26s_seed2": (NEW / "v9_yolo26s_seed2", [0.30]),
}


def predict(model, image, conf):
    return model.predict(source=image, conf=conf, imgsz=640, max_det=1000, verbose=False)[0].boxes.xyxy.tolist()


def draw(path, boxes, truth, out):
    """Save the picture (long side 1280 px) with the predicted boxes and 'truth / predicted' in a header."""
    image = np.asarray(Image.open(path).convert("RGB"))[..., ::-1].copy()
    gain = 1280 / max(image.shape[:2])
    image = cv2.resize(image, None, fx=gain, fy=gain)
    for box in boxes:
        x1, y1, x2, y2 = (int(v * gain) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 80, 0), 2)
    header = np.full((60, image.shape[1], 3), 255, np.uint8)
    cv2.putText(header, f"that: {truth}   may dem: {len(boxes)}", (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    cv2.imencode(".jpg", np.vstack([header, image]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out))


def main():
    for sub in ("anh_test_v8_seed0_conf035", "log_train"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    sets = eval_sets()
    rows, h4h8, hashes, test_images = [], [], [], 0
    for name, (run_dir, confs) in MODELS.items():
        weights = run_dir / "weights/best.pt"
        if not weights.is_file():
            sys.exit(f"missing {weights}")
        hashes.append(f"{hashlib.sha256(weights.read_bytes()).hexdigest()}  {weights.relative_to(ROOT).as_posix()}")
        target = OUT / "log_train" / name
        target.mkdir(exist_ok=True)
        for file in ("args.yaml", "results.csv", "results.png"):
            if (run_dir / file).is_file():
                shutil.copy2(run_dir / file, target / file)
        model = YOLO(str(weights))
        for conf in confs:
            for set_name, items in sets.items():
                if set_name == "H4H8":
                    inside = lambda c, t: t[0] <= c[0] <= t[2] and t[1] <= c[1] <= t[3]
                    for path, labels in items:
                        image = Image.open(path).convert("RGB")
                        truth = label_boxes(labels, *image.size)
                        centres = [((a + c) / 2, (b + d) / 2) for a, b, c, d in predict(model, image, conf)]
                        h4h8.append([name, conf, path.name, len(truth), sum(any(inside(c, t) for c in centres) for t in truth),
                                     len(centres), sum(any(inside(c, t) for t in truth) for c in centres)])
                    continue
                for path, truth in items:
                    boxes = predict(model, str(path), conf)
                    rel = round(100 * abs(len(boxes) - truth) / truth, 1) if truth else ""
                    rows.append([name, conf, set_name, path.name, truth, len(boxes), rel])
                    if name == "v8_yolo26s_seed0" and conf == 0.35 and set_name in ("test_A", "test_C"):
                        test_images += 1
                        draw(path, boxes, truth, OUT / "anh_test_v8_seed0_conf035" / f"{set_name}_{test_images:02d}.jpg")
        print("done", name, flush=True)

    def write(file, header, data):
        with open(OUT / file, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([header, *data])

    write("so_dem_tung_anh.csv", ["model", "conf", "tap", "anh", "so_that", "so_may_dem", "sai_so_pct"], rows)
    write("H4_H8.csv", ["model", "conf", "anh", "so_con_that", "tim_duoc", "so_khung_may", "khung_dung"], h4h8)
    (OUT / "ma_bam_model_sha256.txt").write_text("\n".join(hashes) + "\n", encoding="utf-8")
    for file in ("verify_report.json", "compare_v8_v9.json"):
        if (ROOT / "runs" / file).is_file():
            shutil.copy2(ROOT / "runs" / file, OUT / file)

    # Summary recomputed from the per-image rows, so it can be checked against the thesis tables.
    groups = {}
    for name, conf, set_name, _, truth, count, _ in rows:
        groups.setdefault((name, conf, set_name), []).append((truth, count))
    summary = []
    for key, v in groups.items():
        rels = [abs(c - t) / t for t, c in v if t]
        summary.append([*key, len(v), round(100 * sum(rels) / len(rels), 1), round(sum(abs(c - t) for t, c in v) / len(v), 1)])
    write("tong_hop.csv", ["model", "conf", "tap", "so_anh", "sai_so_pct", "mae"], summary)
    totals = {}
    for name, conf, _, truth, found, predicted, hit in h4h8:
        t = totals.setdefault((name, conf), [0, 0, 0, 0])
        for i, value in enumerate((truth, found, predicted, hit)):
            t[i] += value
    write("H4_H8_tong_hop.csv", ["model", "conf", "recall_pct", "precision_pct"],
          [[*k, round(100 * f / n, 1), round(100 * h / max(p, 1), 1)] for k, (n, f, p, h) in totals.items()])
    for row in summary:
        print(*row, sep="\t")


if __name__ == "__main__":
    main()
