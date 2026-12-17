"""Re-measure the numbers quoted in thesis section 4.6 (tables 4.4 to 4.10) from the saved datasets and models.

Run from the project root (needs .venv26; the v5/v6 weights are read from _archive/runs/detect):

  .venv26\\Scripts\\python.exe dataset_expansion\\verify_report.py

Writes runs/verify_report.json. Counting error = |pred - truth| / truth; evaluation sets and metrics come from
compare_v8_v9.py (imgsz 640, max_det 1000, whole image, no tiling).
"""
import collections
import json
import sys
import tempfile
import time

from PIL import Image
from ultralytics import YOLO

from compare_v8_v9 import ROOT, eval_sets, label_boxes, run

sys.stdout.reconfigure(encoding="utf-8")
NEW = ROOT / "runs/detect"
OLD = ROOT / "_archive/runs/detect"

# model key -> (weights, confidence thresholds used by the report)
MODELS = {
    "v5_yolov8s": (OLD / "shrimp_domains_v3", [0.25]),
    "v5_yolo26s": (OLD / "shrimp_domains_yolo26s", [0.25]),
    "v6_yolov8s": (OLD / "v6_yolov8s_seed0_r2", [0.25]),
    "v6_yolo26s": (OLD / "v6_yolo26s_seed0", [0.25]),
    "v8_s0": (NEW / "v8_yolo26s_seed0", [0.15, 0.25, 0.30, 0.35, 0.45, 0.55]),
    "v8_s1": (NEW / "v8_yolo26s_seed1", [0.25, 0.30, 0.35]),
    "v8_s2": (NEW / "v8_yolo26s_seed2", [0.25, 0.30, 0.35]),
    "v9_s0": (NEW / "v9_yolo26s_seed0", [0.30]),
    "v9_s1": (NEW / "v9_yolo26s_seed1", [0.30]),
    "v9_s2": (NEW / "v9_yolo26s_seed2", [0.30]),
}


def dataset_summary(name):
    """Files and boxes per split, domain and source (table 4.4)."""
    root = ROOT / name
    rows = collections.defaultdict(lambda: [0, 0])
    for e in json.load(open(root / "domain_manifest.json", encoding="utf-8"))["files"]:
        stem = (root / e["file"]).stem
        n = len(label_boxes(root / e["split"] / "labels" / f"{stem}.txt", 1, 1))
        row = rows[f"{e['split']} | {e['domain']} | {e['source']}"]
        row[0] += 1
        row[1] += n
    return {k: {"files": v[0], "boxes": v[1]} for k, v in sorted(rows.items())}


def speed(weights, images, device):
    """Mean milliseconds per image for a full predict call, three passes after one warm-up."""
    model = YOLO(str(weights))
    kwargs = dict(device=device, imgsz=640, max_det=1000, conf=0.35, verbose=False)
    model.predict(images[0], **kwargs)
    passes = []
    for _ in range(3):
        start = time.perf_counter()
        for image in images:
            model.predict(image, **kwargs)
        passes.append(round((time.perf_counter() - start) * 1000 / len(images), 1))
    return passes


def main():
    out = {"datasets": {n: dataset_summary(n) for n in ("dataset_v8", "dataset_v9")}, "counting": {}, "detection": {}}
    sets = eval_sets()
    for key, (run_dir, confs) in MODELS.items():
        weights = run_dir / "weights/best.pt"
        if not weights.is_file():
            print("missing", weights)
            continue
        model = YOLO(str(weights))
        for conf in confs:
            out["counting"][f"{key}_c{conf}"] = result = run(model, sets, conf)
            print(key, conf, json.dumps(result), flush=True)
    for key, run_name, data in (("v8_s0", "v8_yolo26s_seed0", "dataset_v8"), ("v9_s2", "v9_yolo26s_seed2", "dataset_v9")):
        model = YOLO(str(NEW / run_name / "weights/best.pt"))
        out["parameters"] = sum(p.numel() for p in model.model.parameters())
        for split in ("val", "test"):
            box = model.val(data=str(ROOT / data / "data.yaml"), split=split, imgsz=640, max_det=1000, batch=4, workers=0,
                            plots=False, verbose=False, project=tempfile.mkdtemp(), name=split).box
            out["detection"][f"{key}_{split}"] = {"P": round(float(box.mp), 3), "R": round(float(box.mr), 3),
                                                  "mAP50": round(float(box.map50), 3), "mAP50-95": round(float(box.map), 3)}
    images = [Image.open(p).convert("RGB") for p, _ in sets["test_A"] + sets["test_C"]]
    best = NEW / "v8_yolo26s_seed0/weights/best.pt"
    out["speed_ms"] = {"gpu": speed(best, images, 0), "cpu": speed(best, images, "cpu")}
    print(json.dumps({k: out[k] for k in ("detection", "parameters", "speed_ms")}, indent=1))
    json.dump(out, open(ROOT / "runs/verify_report.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
