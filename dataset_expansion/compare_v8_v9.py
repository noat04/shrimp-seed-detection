"""Compare dataset_v8 and dataset_v9 models (3 seeds each) on the same evaluation sets.

Sets: old test (A, C, and C without the 4 pictures whose scene also appears in train), H4/H8 (recall/precision by
centre-in-box), the 22 mlpro hold-out patches (provisional hand counts) and the PL-BABY new-source test (24 images,
6 samples never trained). Counting error = |pred - truth| / truth on images with truth > 0; bias = mean(pred - truth).

  .venv26\\Scripts\\python.exe dataset_expansion\\compare_v8_v9.py [--confs 0.25 0.35] [--out runs/compare_v8_v9.json]
"""
import argparse, csv, json, statistics as st
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
# test C pictures whose scene also appears in train (dHash 7-13, same bowl and camera angle)
SCENE_OVERLAP = {"C__benur5_02_01_6_png.rf.8b430cc5e1f9dafabce785a781b1fa00.jpg", "C__benur4_04_05_20_png.rf.9c68def9e0835ea7666423ce00c658b4.jpg",
                 "C__benur3_01_05_5_png.rf.08cb78407455699ba7635fddd9fc619a.jpg", "C__benur3_01_05_5_png.rf.104fcc386e37e8d46186891a26a04843.jpg"}


def label_boxes(path, w, h):
    out = []
    for line in Path(path).read_text().splitlines():
        q = line.split()
        if len(q) == 5:
            _, x, y, bw, bh = map(float, q)
            out.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return out


def eval_sets():
    sets = {"test_A": [], "test_C": [], "test_C_clean": [], "mlpro_A": [], "mlpro_C": [], "plbaby_new": [], "H4H8": []}
    man = json.load(open(ROOT / "dataset_v8/domain_manifest.json", encoding="utf-8"))
    for e in man["files"]:
        if e["split"] == "test":
            p = ROOT / "dataset_v8" / e["file"]
            t = len(label_boxes(ROOT / "dataset_v8/test/labels" / (p.stem + ".txt"), 1, 1))
            sets[f"test_{e['domain']}"].append((p, t))
            if e["domain"] == "C" and p.name not in SCENE_OVERLAP:
                sets["test_C_clean"].append((p, t))
    for r in csv.DictReader(open(ROOT / "external_mlpro/holdout_review/review_template.csv", encoding="utf-8")):
        p = ROOT / "external_mlpro/holdout_review" / r["domain"] / "images" / r["file"]
        sets[f"mlpro_{r['domain']}"].append((p, int((r["agreed_count"] or r["hand_count_person1"]).strip())))
    for p in sorted((ROOT / "external_plbaby/test/images").iterdir()):
        sets["plbaby_new"].append((p, len(label_boxes(ROOT / "external_plbaby/test/labels" / (p.stem + ".txt"), 1, 1))))
    for n in ("H4_green_630x475", "H8_large_1200x800"):
        sets["H4H8"].append((ROOT / f"to_label/holdout_real/images/{n}.jpg", ROOT / f"to_label/holdout_real/label/{n}.txt"))
    return sets


def run(model, sets, conf):
    res = {}
    for name, items in sets.items():
        if name == "H4H8":
            found = total = hit = npred = 0
            for p, lab in items:
                im = Image.open(p).convert("RGB")
                gt = label_boxes(lab, *im.size)
                r = model.predict(source=im, conf=conf, imgsz=640, max_det=1000, verbose=False)[0]
                cs = [((a + c) / 2, (b + d) / 2) for a, b, c, d in r.boxes.xyxy.tolist()]
                inside = lambda c, t: t[0] <= c[0] <= t[2] and t[1] <= c[1] <= t[3]
                found += sum(1 for t in gt if any(inside(c, t) for c in cs)); total += len(gt)
                hit += sum(1 for c in cs if any(inside(c, t) for t in gt)); npred += len(cs)
            res[name] = {"recall": round(found / total, 3), "precision": round(hit / max(npred, 1), 3)}
            continue
        errs, rels = [], []
        for p, t in items:
            n = len(model.predict(source=str(p), conf=conf, imgsz=640, max_det=1000, verbose=False)[0].boxes)
            errs.append(n - t)
            if t:
                rels.append(abs(n - t) / t)
        res[name] = {"n": len(items), "rel_err_pct": round(100 * sum(rels) / len(rels), 1), "bias": round(sum(errs) / len(errs), 1),
                     "mae": round(sum(abs(e) for e in errs) / len(errs), 1)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.35])
    ap.add_argument("--out", type=Path, default=ROOT / "runs/compare_v8_v9.json")
    args = ap.parse_args()
    sets = eval_sets()
    print({k: len(v) for k, v in sets.items()})
    out = {}
    for ver in ("v8", "v9"):
        for s in (0, 1, 2):
            w = ROOT / f"runs/detect/{ver}_yolo26s_seed{s}/weights/best.pt"
            if not w.exists():
                print("missing", w); continue
            m = YOLO(str(w))
            for c in args.confs:
                out[f"{ver}_s{s}_c{c}"] = run(m, sets, c)
                print(ver, s, c, json.dumps(out[f"{ver}_s{s}_c{c}"], ensure_ascii=False), flush=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # summary: mean and range over seeds
    print("\n=== tóm tắt (trung bình [nhỏ nhất..lớn nhất] qua các seed) ===")
    for c in args.confs:
        for key in sets:
            metric = ("recall", "precision") if key == "H4H8" else ("rel_err_pct", "bias")
            line = [f"conf {c} {key:13}"]
            for ver in ("v8", "v9"):
                for mt in metric:
                    vals = [out[k][key][mt] for k in out if k.startswith(ver) and k.endswith(f"c{c}")]
                    if vals:
                        line.append(f"{ver} {mt} {st.mean(vals):6.2f} [{min(vals):.2f}..{max(vals):.2f}]")
            print("  ".join(line))


if __name__ == "__main__":
    main()
