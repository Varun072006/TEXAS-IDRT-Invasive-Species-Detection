"""Score an interim whole-frame checkpoint and render the proof images for the progress report."""
import json, base64, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from invasive.ab import evaluate_detections, _iou
from invasive.tiling import make_grid

DATA = Path(r"C:\Projects\Invasive Species Detection\invasive_pipeline\data\images")
OUT = ROOT / "reports" / "progress_2026-12-04"; IMG = OUT / "img"
NAMES = ["macartney_rose", "chinese_tallow"]; COL = {0: (255, 40, 40), 1: (255, 220, 0)}
W, H = 6000, 4000
split = json.loads((ROOT / "work/hires/split.json").read_text())

def read(n): return np.asarray(Image.open(DATA / n).convert("RGB"))
def gt(n):
    a = np.array([[float(v) for v in l.split()] for l in (ROOT / "work/hires/labels" / f"{Path(n).stem}.txt").read_text().splitlines() if l.strip()]).reshape(-1, 5)
    cx, cy, w, h = a[:, 1] * W, a[:, 2] * H, a[:, 3] * W, a[:, 4] * H
    return np.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], 1), a[:, 0].astype(int)

def draw(img, boxes, cls, scores=None, width=14):
    im = Image.fromarray(np.array(img)); d = ImageDraw.Draw(im); font = ImageFont.truetype("arial.ttf", 70)
    for i, (b, c) in enumerate(zip(boxes, cls)):
        d.rectangle([float(v) for v in b], outline=COL[int(c)], width=width)
        if scores is not None: d.text((b[0] + 18, b[1] + 10), f"{scores[i]:.2f}", fill=COL[int(c)], font=font)
    return im

def sheet(panels, titles, path, w=900):
    ims = [p.resize((w, int(p.height * w / p.width)), Image.LANCZOS) for p in panels]
    s = Image.new("RGB", (len(ims) * (w + 12) - 12, max(i.height for i in ims) + 50), "white")
    d = ImageDraw.Draw(s); font = ImageFont.truetype("arial.ttf", 28)
    for k, (im, t) in enumerate(zip(ims, titles)):
        s.paste(im, (k * (w + 12), 50)); d.text((k * (w + 12) + 6, 10), t, fill="black", font=font)
    s.save(path, quality=90)

from ultralytics import YOLO
model = YOLO(str(OUT / "A_full1280_interim_epoch47.pt"))

def predict(n):
    small = cv2.resize(read(n), (1280, 853), interpolation=cv2.INTER_AREA)
    r = model.predict(np.ascontiguousarray(small[:, :, ::-1]), imgsz=1280, conf=0.001, iou=0.5, max_det=300, device=0, verbose=False)[0]
    return (r.boxes.xyxy.cpu().numpy() * np.array([W/1280, H/853] * 2), r.boxes.conf.cpu().numpy().astype(float), r.boxes.cls.cpu().numpy().astype(int))

preds = {s: {n: predict(n) for n in split[s]} for s in ["val", "test"]}
ev = {s: evaluate_detections({n: gt(n) for n in split[s]}, preds[s]) for s in preds}
thr = {i: ev["val"][c]["best_f1_conf"] for i, c in enumerate(NAMES)}      # chosen on validation only

def keep(p):
    b, s, c = p; k = np.array([x >= thr[int(y)] for x, y in zip(s, c)], bool); return b[k], s[k], c[k]

rows = []
for s in preds:
    for i, name in enumerate(NAMES):
        tp = fp = fn = 0
        for n in split[s]:
            gb, gc = gt(n); gb = gb[gc == i]; b, sc, c = keep(preds[s][n]); b = b[c == i][np.argsort(-sc[c == i])]
            used = np.zeros(len(gb), bool); iou = _iou(b, gb) if len(b) and len(gb) else np.zeros((len(b), len(gb)))
            for j in range(len(b)):
                cand = np.where(~used & (iou[j] >= 0.5))[0]
                if len(cand): used[cand[np.argmax(iou[j, cand])]] = True; tp += 1
                else: fp += 1
            fn += int((~used).sum())
        e = ev[s][name]
        rows.append(dict(split=s, species=name, images=len(split[s]), ground_truth=e["n_gt"], threshold=round(thr[i], 3), TP=tp, FP=fp, FN=fn,
                         precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn), mAP50=e["AP50"], mAP50_95=e["AP50_95"]))
m = pd.DataFrame(rows); m.to_csv(OUT / "interim_metrics.csv", index=False); print(m.round(3).to_string())
for s in ev: print(s, "mean mAP50", round(ev[s]["mean"]["AP50"], 3), "mAP50-95", round(ev[s]["mean"]["AP50_95"], 3))
(OUT / "interim_summary.json").write_text(json.dumps({s: ev[s]["mean"] for s in ev}, indent=1))

# prediction proof: first three test frames with most annotations, plus one validation frame
pick = sorted(split["test"], key=lambda n: -len(gt(n)[1]))[:3] + [max(split["val"], key=lambda n: len(gt(n)[1]))]
for n in pick:
    img = read(n); gb, gc = gt(n); b, sc, c = keep(preds["test" if n in split["test"] else "val"][n])
    sheet([Image.fromarray(img), draw(img, gb, gc), draw(img, b, c, sc)],
          ["Original", f"Ground truth: {(gc==0).sum()} rose, {(gc==1).sum()} tallow", f"Prediction: {(c==0).sum()} rose, {(c==1).sum()} tallow"],
          IMG / f"pred_{'test' if n in split['test'] else 'val'}_{Path(n).stem[-5:]}.jpg")
print("pred images", pick)

# pair proof: supplied annotated image next to its original
n = "AB_Oppenheimer_Flight_01_00018.JPG"
sheet([Image.open(ROOT / "data/Annotated Images" / f"{Path(n).stem}.jpg").convert("RGB"), Image.open(DATA / n).convert("RGB"), draw(read(n), *gt(n))],
      ["Annotated image 2000x1333 (boxes drawn in)", "Original 6000x4000 (clean)", "Original + Labelbox boxes transferred"], IMG / "pair.jpg")

# tiling proof
img = read(n)
def grid_img(scale):
    im = Image.fromarray(np.array(img)); d = ImageDraw.Draw(im); tiles = make_grid(W, H, 1024, scale, 0.2)
    for t in tiles: d.rectangle([t.x + 6, t.y + 6, t.x + t.src - 6, t.y + t.src - 6], outline=(0, 255, 255), width=12)
    return im, len(tiles)
(a, na), (b_, nb) = grid_img(0.75), grid_img(0.5)
sheet([a, b_], [f"Tile scale 0.75: 1365 px tiles to 1024, 20% overlap ({na} per photo)", f"Tile scale 0.5: 2048 px tiles to 1024, 20% overlap ({nb} per photo)"], IMG / "tile_grid.jpg")
Image.fromarray(img).resize((1280, 853), Image.BOX).save(IMG / "resized_1280.jpg", quality=90)

# figures already produced by the notebook
nbk = json.loads((ROOT / "training_phase_1/train_yolo11m_original_resolution.ipynb").read_text(encoding="utf-8"))
found = {}
for c in nbk["cells"]:
    src = "".join(c["source"])
    for key, mark in [("orientation", "EXIF-rotated view"), ("root_cause", "for cname, src in CONDITIONS.items():\n    s = src(n); pb"),
                      ("split", "camera positions"), ("tiles_boxes", "Check tile-level boxes")]:
        if mark in src:
            pngs = [o["data"]["image/png"] for o in c.get("outputs", []) if "image/png" in o.get("data", {})]
            if pngs: (IMG / f"{key}.png").write_bytes(base64.b64decode(pngs[0])); found[key] = True
print("notebook figures:", list(found))

# training curves
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a_, (run, title) in zip(ax, [("repro_old_notebook", "Old method (boxes drawn in, val = train)"), ("A_full1280", "Corrected, whole frame (unseen val zone)")]):
    d = pd.read_csv(ROOT / "work/hires/runs" / run / "results.csv"); d.columns = [c.strip() for c in d.columns]
    a_.plot(d.epoch, d["metrics/mAP50(B)"], label="mAP@50"); a_.plot(d.epoch, d["metrics/mAP50-95(B)"], label="mAP@50-95")
    a_.set_ylim(0, 1.05); a_.set_title(title, fontsize=10); a_.set_xlabel("epoch"); a_.grid(alpha=.3); a_.legend(fontsize=8)
    print(run, "best epoch", int(d.epoch[d["metrics/mAP50(B)"].idxmax()]), "best mAP50", round(d["metrics/mAP50(B)"].max(), 3), "epochs", len(d))
plt.tight_layout(); plt.savefig(IMG / "curves.png", dpi=170)
