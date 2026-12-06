"""Count shrimp seed in one image or a folder of images and save the annotated copies.

Runs locally: nothing is uploaded to Cloudinary.

Usage (YOLO26 models need the .venv26 environment):
  .\\.venv26\\Scripts\\python.exe predict_folder.py --source path\\to\\image_or_folder
      [--model runs/detect/v8_yolo26s_seed0/weights/best.pt] [--conf 0.25] [--imgsz 640]
      [--tile 0] [--out predict_out]
"""
import argparse
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from ai_service.photo_check import check_photo

DEFAULT_MODEL = "runs/detect/v8_yolo26s_seed0/weights/best.pt"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="an image or a folder of images")
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--tile", type=int, default=0, help="crop size in px for dense small shrimp; 0 = whole image")
    parser.add_argument("--out", type=Path, default=Path("predict_out"))
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model does not exist: {args.model}")
    if args.source.is_dir():
        images = sorted(p for p in args.source.iterdir() if p.suffix.lower() in EXTENSIONS)
    elif args.source.is_file():
        images = [args.source]
    else:
        parser.error(f"Source does not exist: {args.source}")
    if not images:
        parser.error("No images found")

    args.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model))
    print(f"model: {args.model}  conf={args.conf}  imgsz={args.imgsz}  tile={args.tile}")
    print(f"{'image':50} {'count':>6}  mean_conf")
    for path in images:
        image = Image.open(path).convert("RGB")
        if args.tile:
            from ai_service.main import detect_tiled, plot_detections
            names, detections = detect_tiled(model, image, args.conf, args.imgsz, args.max_det, args.tile, 0.2, 0.5)
            count = len(detections)
            mean_conf = sum(d["confidence"] for d in detections) / count if count else 0.0
            plotted = plot_detections(image, names, detections)
        else:
            result = model.predict(source=image, conf=args.conf, imgsz=args.imgsz, max_det=args.max_det, verbose=False)[0]
            count = len(result.boxes)
            mean_conf = float(result.boxes.conf.mean()) if count else 0.0
            plotted = result.plot(labels=False, conf=False)
        Image.fromarray(plotted[..., ::-1]).save(args.out / f"{path.stem}_pred.jpg", quality=92)
        if not args.tile:
            detections = [
                {"confidence": float(b.conf[0]), "box": dict(zip(("x1", "y1", "x2", "y2"), map(float, b.xyxy[0].tolist())))}
                for b in result.boxes
            ]
        confs = [d["confidence"] for d in detections]
        summary = {
            "mean_confidence": mean_conf if confs else None,
            "low_confidence_ratio": sum(c < 0.4 for c in confs) / len(confs) if confs else None,
        }
        warns = check_photo(image, detections, args.max_det, summary)
        print(f"{path.name[:50]:50} {count:>6}  {mean_conf:.2f}")
        for w in warns:
            print(f"    [{w['level']}] {w['message']}")
    print(f"annotated images saved in: {args.out.resolve()}")


if __name__ == "__main__":
    main()
