"""Pick the confidence threshold on the VALID set (not on test), for v8 and v9, 3 seeds each.

For each conf: relative count error |pred - truth| / truth and bias (pred - truth) per image, for domain A (tiles),
domain C and all valid images; plus precision / recall / F1 with greedy IoU >= 0.5 box matching.
The valid set is the same for v8 and v9 (byte-identical), so the numbers are directly comparable.

  .venv26\\Scripts\\python.exe dataset_expansion\\sweep_conf_valid.py [--out runs/sweep_conf_valid.json]
"""
import argparse, json, statistics as st
from pathlib import Path
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou

ROOT = Path(__file__).resolve().parents[1]
CONFS = [round(0.15 + 0.05 * i, 2) for i in range(9)]   # 0.15 .. 0.55


def gt_boxes(lab, w, h):
    out = []
    for line in lab.read_text().splitlines():
        q = line.split()
        if len(q) == 5:
            _, x, y, bw, bh = map(float, q)
            out.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    return torch.tensor(out).reshape(-1, 4)


def matches(pred, gt, thr=0.5):
    if not len(pred) or not len(gt):
        return 0
    iou = box_iou(pred, gt)
    tp = 0
    while True:
        v, idx = iou.flatten().max(0)
        if v < thr:
            return tp
        i, j = divmod(idx.item(), iou.shape[1])
        tp += 1; iou[i, :] = -1; iou[:, j] = -1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/sweep_conf_valid.json")
    args = ap.parse_args()
    man = json.load(open(ROOT / "dataset_v9/domain_manifest.json", encoding="utf-8"))
    items = [(ROOT / "dataset_v9" / e["file"], e["domain"]) for e in man["files"] if e["split"] == "valid"]
    out = {}
    for ver in ("v8", "v9"):
        for s in (0, 1, 2):
            m = YOLO(str(ROOT / f"runs/detect/{ver}_yolo26s_seed{s}/weights/best.pt"))
            # predict once at the lowest conf, then filter by score for every threshold
            preds = []
            for p, dom in items:
                r = m.predict(source=str(p), conf=min(CONFS), imgsz=640, max_det=1000, verbose=False)[0]
                h, w = r.orig_shape
                preds.append((dom, r.boxes.xyxy.cpu(), r.boxes.conf.cpu(), gt_boxes(p.parent.parent / "labels" / (p.stem + ".txt"), w, h)))
            for c in CONFS:
                res = {}
                for key, doms in (("A", {"A"}), ("C", {"C"}), ("all", {"A", "C"})):
                    rel, bias, tp, npred, ngt = [], [], 0, 0, 0
                    for dom, xy, sc, gt in preds:
                        if dom not in doms:
                            continue
                        pb = xy[sc >= c]
                        rel.append(abs(len(pb) - len(gt)) / len(gt)); bias.append(len(pb) - len(gt))
                        tp += matches(pb, gt); npred += len(pb); ngt += len(gt)
                    P, R = tp / max(npred, 1), tp / max(ngt, 1)
                    res[key] = {"n": len(rel), "rel_err_pct": round(100 * st.mean(rel), 1), "bias": round(st.mean(bias), 1),
                                "P": round(P, 3), "R": round(R, 3), "F1": round(2 * P * R / max(P + R, 1e-9), 3)}
                out[f"{ver}_s{s}_c{c}"] = res
            print(ver, s, "done", flush=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print(f"\nvalid: {len(items)} ảnh ({sum(d == 'A' for _, d in items)} ô A, {sum(d == 'C' for _, d in items)} ảnh C)")
    print("trung bình 3 seed [nhỏ nhất..lớn nhất]")
    for ver in ("v8", "v9"):
        print(f"\n{ver}  conf | sai số A %          | sai số C %          | sai số tất cả %     | bias tất cả | F1 tất cả")
        for c in CONFS:
            row = [f"{ver}  {c:4.2f}"]
            for key, mt in (("A", "rel_err_pct"), ("C", "rel_err_pct"), ("all", "rel_err_pct"), ("all", "bias"), ("all", "F1")):
                v = [out[f"{ver}_s{s}_c{c}"][key][mt] for s in (0, 1, 2)]
                row.append(f"{st.mean(v):6.2f} [{min(v):.2f}..{max(v):.2f}]")
            print(" | ".join(row))


if __name__ == "__main__":
    main()
