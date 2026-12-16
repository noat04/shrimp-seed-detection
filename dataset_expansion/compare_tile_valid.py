"""Compare whole-image inference with tiled (SAHI-style) inference on the VALID set, 3 seeds per model version.

Modes (all use the same weights, imgsz 640 per crop, max_det 1000):
  full          one pass on the whole image (what the service does with tile_size=0)
  tile_iou      overlapping tiles + greedy NMS by IoU  (exactly ai_service/main.py detect_tiled)
  tile_ios      same tiles, merge by IOS = intersection / smaller area (SAHI default; handles a shrimp cut in two)
  tile_ios_edge tile_ios + drop boxes that touch an INTERNAL tile border (the neighbouring tile sees them whole)

Metrics are the same as sweep_conf_valid.py: relative count error, bias, and P/R/F1 with greedy IoU >= 0.5, per domain
(A = 320 px tiles, C = whole 640 px images) and overall. Predict once at the lowest conf, then filter by score.
NOTE: valid domain A images are already 320 px, so with --tile 320 they are a single tile and identical in every
mode; only the few domain C images can change. Treat the result as weak evidence.

  .venv26\\Scripts\\python.exe dataset_expansion\\compare_tile_valid.py [--versions v9] [--tile 320] [--overlap 0.2]
"""
import argparse, json, statistics as st, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_conf_valid import gt_boxes, matches  # noqa: E402

MODES = ("full", "tile_iou", "tile_ios", "tile_ios_edge")


def tile_origins(length, tile, overlap):  # same as ai_service/main.py
    if length <= tile:
        return [0]
    step = max(1, int(tile * (1 - overlap)))
    return list(range(0, length - tile, step)) + [length - tile]


def merge(xy, sc, metric, thr):
    """Greedy suppression in descending score order; metric 'iou' or 'ios'. Returns kept indices."""
    order = sc.argsort(descending=True)
    area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
    kept = []
    for i in order.tolist():
        if kept:
            k = torch.tensor(kept)
            iw = (torch.minimum(xy[i, 2], xy[k, 2]) - torch.maximum(xy[i, 0], xy[k, 0])).clamp(min=0)
            ih = (torch.minimum(xy[i, 3], xy[k, 3]) - torch.maximum(xy[i, 1], xy[k, 1])).clamp(min=0)
            inter = iw * ih
            denom = area[i] + area[k] - inter if metric == "iou" else torch.minimum(area[i], area[k])
            if (inter / denom.clamp(min=1e-9) >= thr).any():
                continue
        kept.append(i)
    return torch.tensor(kept, dtype=torch.long)


def predict_all(model, path, min_conf, tile, overlap, ios_thr, iou_thr, edge):
    """Return {mode: (xyxy, scores)} in whole-image coordinates, scores >= min_conf."""
    r = model.predict(source=str(path), conf=min_conf, imgsz=640, max_det=1000, verbose=False)[0]
    out = {"full": (r.boxes.xyxy.cpu(), r.boxes.conf.cpu())}
    pix = np.asarray(Image.open(path).convert("RGB"))[..., ::-1].copy()  # BGR like the service
    H, W = pix.shape[:2]
    boxes, scores, touches = [], [], []
    for y0 in tile_origins(H, tile, overlap):
        for x0 in tile_origins(W, tile, overlap):
            crop = pix[y0:y0 + tile, x0:x0 + tile]
            ch, cw = crop.shape[:2]
            t = model.predict(source=crop, conf=min_conf, imgsz=640, max_det=1000, verbose=False)[0]
            xy = t.boxes.xyxy.cpu()
            if not len(xy):
                continue
            hit = torch.zeros(len(xy), dtype=torch.bool)  # touches an internal border of this tile
            if x0 > 0: hit |= xy[:, 0] <= edge
            if y0 > 0: hit |= xy[:, 1] <= edge
            if x0 + cw < W: hit |= xy[:, 2] >= cw - edge
            if y0 + ch < H: hit |= xy[:, 3] >= ch - edge
            boxes.append(xy + torch.tensor([x0, y0, x0, y0])); scores.append(t.boxes.conf.cpu()); touches.append(hit)
    if boxes:
        xy, sc, hit = torch.cat(boxes), torch.cat(scores), torch.cat(touches)
    else:
        xy, sc, hit = torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.bool)
    for mode, metric, thr, drop in (("tile_iou", "iou", iou_thr, False), ("tile_ios", "ios", ios_thr, False),
                                    ("tile_ios_edge", "ios", ios_thr, True)):
        a, b = (xy[~hit], sc[~hit]) if drop else (xy, sc)
        k = merge(a, b, metric, thr) if len(a) else torch.zeros(0, dtype=torch.long)
        out[mode] = (a[k], b[k])
    return out


def score(preds, confs):
    res = {}
    for c in confs:
        res[c] = {}
        for key, doms in (("A", {"A"}), ("C", {"C"}), ("all", {"A", "C"})):
            rel, bias, tp, npred, ngt = [], [], 0, 0, 0
            for dom, (xy, sc), gt in preds:
                if dom not in doms:
                    continue
                pb = xy[sc >= c]
                rel.append(abs(len(pb) - len(gt)) / len(gt)); bias.append(len(pb) - len(gt))
                tp += matches(pb, gt); npred += len(pb); ngt += len(gt)
            if not rel:
                continue
            P, R = tp / max(npred, 1), tp / max(ngt, 1)
            res[c][key] = {"n": len(rel), "rel_err_pct": round(100 * st.mean(rel), 1), "bias": round(st.mean(bias), 1),
                           "P": round(P, 3), "R": round(R, 3), "F1": round(2 * P * R / max(P + R, 1e-9), 3)}
    return res


def load_items(args):
    man = json.load(open(ROOT / f"{args.dataset}/domain_manifest.json", encoding="utf-8"))
    items = [(ROOT / args.dataset / e["file"], e["domain"]) for e in man["files"] if e["split"] == "valid"]
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="dataset_v9")
    ap.add_argument("--versions", nargs="+", default=["v9"])
    ap.add_argument("--tile", type=int, nargs="+", default=[320])
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--iou-thr", type=float, default=0.5)
    ap.add_argument("--ios-thr", type=float, default=0.5)
    ap.add_argument("--edge", type=float, default=2.0, help="px margin that counts as touching a tile border")
    ap.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.30, 0.35])
    ap.add_argument("--out", type=Path, default=ROOT / "runs/compare_tile_valid.json")
    args = ap.parse_args()
    items = load_items(args)
    labels = {str(p): p.parent.parent / "labels" / (p.stem + ".txt") for p, _ in items}
    out, min_conf = {}, min(args.confs)
    for ver in args.versions:
        for s in (0, 1, 2):
            w = ROOT / f"runs/detect/{ver}_yolo26s_seed{s}/weights/best.pt"
            if not w.exists():
                print("missing", w); continue
            m = YOLO(str(w))
            for tile in args.tile:
                per_mode = {mode: [] for mode in MODES}
                for p, dom in items:
                    P = predict_all(m, p, min_conf, tile, args.overlap, args.ios_thr, args.iou_thr, args.edge)
                    wd, h = Image.open(p).size
                    gt = gt_boxes(labels[str(p)], wd, h)
                    for mode in MODES:
                        per_mode[mode].append((dom, P[mode], gt))
                for mode in MODES:
                    out[f"{ver}_s{s}_t{tile}_{mode}"] = score(per_mode[mode], args.confs)
                print(ver, "seed", s, "tile", tile, "done", flush=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)

    n = {d: sum(1 for _, x in items if x == d) for d in ("A", "C")}
    print(f"\nvalid: {len(items)} ảnh ({n['A']} ô A 320 px, {n['C']} ảnh C). Domain A chỉ có 1 ô nên giống hệt ở mọi mode.")
    for ver in args.versions:
        for tile in args.tile:
            for c in args.confs:
                print(f"\n{ver} tile={tile} overlap={args.overlap} conf={c}: trung bình 3 seed [nhỏ nhất..lớn nhất]")
                print(f"{'mode':14} | sai số C %          | sai số tất cả %     | bias tất cả        | F1 tất cả")
                for mode in MODES:
                    row = [f"{mode:14}"]
                    for key, mt in (("C", "rel_err_pct"), ("all", "rel_err_pct"), ("all", "bias"), ("all", "F1")):
                        v = [out[f"{ver}_s{s}_t{tile}_{mode}"][c][key][mt] for s in (0, 1, 2) if f"{ver}_s{s}_t{tile}_{mode}" in out]
                        row.append(f"{st.mean(v):6.2f} [{min(v):.2f}..{max(v):.2f}]")
                    print(" | ".join(row))
                # paired rule: real gain only if all seeds beat the baseline (full)
                for mode in MODES[1:]:
                    d = [out[f"{ver}_s{s}_t{tile}_full"][c]["all"]["rel_err_pct"] - out[f"{ver}_s{s}_t{tile}_{mode}"][c]["all"]["rel_err_pct"]
                         for s in (0, 1, 2) if f"{ver}_s{s}_t{tile}_{mode}" in out]
                    verdict = "CẢ 3 seed tốt hơn full" if all(x > 0 for x in d) else "KHÔNG đủ (không phải cả 3 seed tốt hơn full)"
                    print(f"  {mode:14} giảm sai số vs full theo từng seed (điểm %): {d} -> {verdict}")


if __name__ == "__main__":
    main()
