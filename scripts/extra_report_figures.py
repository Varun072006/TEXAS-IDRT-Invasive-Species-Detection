import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]; H = ROOT / "work/hires"; IMG = ROOT / "reports/progress_2026-12-04/img"
DATA = Path(r"C:\Projects\Invasive Species Detection\invasive_pipeline\data\images")
font = ImageFont.truetype("arial.ttf", 30)

def boxes(path):
    out = []
    for l in path.read_text().splitlines():
        if l.strip():
            c, x, y, w, h = map(float, l.split()[:5]); out.append((int(c), (x-w/2)*6000, (y-h/2)*4000, (x+w/2)*6000, (y+h/2)*4000))
    return out

# box-count reconciliation: the photo where outline extraction lost the most boxes
stems = [p.stem for p in (H / "labels").glob("*.txt")]
old_dir = ROOT / "training_phase_1/dataset/labels/train"
worst = max(stems, key=lambda s: len(boxes(H / "labels" / f"{s}.txt")) - len(boxes(old_dir / f"{s}.txt")))
panels = []
for lab, title in [(old_dir, "Used in old training (read from outlines)"), (H / "labels", "True Labelbox boxes")]:
    im = Image.open(DATA / f"{worst}.JPG").convert("RGB"); d = ImageDraw.Draw(im); b = boxes(lab / f"{worst}.txt")
    for c, *xy in b: d.rectangle(xy, outline=(255, 40, 40) if c == 0 else (255, 220, 0), width=16)
    panels.append((im.resize((1100, 733), Image.LANCZOS), f"{title}: {len(b)} boxes"))
s = Image.new("RGB", (2212, 783), "white"); d = ImageDraw.Draw(s)
for k, (im, t) in enumerate(panels): s.paste(im, (k*1112, 50)); d.text((k*1112+6, 8), t, fill="black", font=font)
s.save(IMG / "box_counts.jpg", quality=90); print("reconciliation photo", worst)

# pipeline diagram
fig, ax = plt.subplots(figsize=(12, 4.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
def box(x, y, t, col="#D9E2F3"):
    ax.add_patch(FancyBboxPatch((x, y), 2.4, 0.95, boxstyle="round,pad=0.05", fc=col, ec="#2F5496")); ax.text(x+1.2, y+0.475, t, ha="center", va="center", fontsize=9.5)
def arrow(a, b): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#2F5496", lw=1.4))
top = ["Original photos\n6000 x 4000", "Labelbox boxes\ntransferred + checked", "Split by ground zone\ntrain / val / test", "Resize (1280)\nor tile (1024, 20%)"]
bot = ["Test on unseen zone\nper species", "Detect on originals\nmap back, de-duplicate", "Choose model on\nvalidation only", "Train YOLO11m\n3 variants"]
for i, t in enumerate(top): box(0.15 + i*3.05, 2.8, t)
for i, t in enumerate(bot): box(0.15 + i*3.05, 0.55, t, "#E2F0D9")
for i in range(3): arrow((2.62 + i*3.05, 3.27), (3.15 + i*3.05, 3.27)); arrow((3.15 + i*3.05, 1.02), (2.62 + i*3.05, 1.02))
arrow((10.5, 2.72), (10.5, 1.58))
plt.savefig(IMG / "pipeline.png", dpi=170, bbox_inches="tight"); plt.close()

# per-species result chart
fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(3); w = 0.36
for k, (n, col, v) in enumerate([("Validation", "#8EA9DB", [0.707, 0.014, 0.360]), ("Unseen test", "#2F5496", [0.234, 0.040, 0.137])]):
    bars = ax.bar(x + (k-0.5)*w, v, w, label=n, color=col); ax.bar_label(bars, fmt="%.3f", fontsize=9)
ax.set_xticks(x, ["Chinese Tallow", "McCartney Rose", "Mean of both"]); ax.set_ylim(0, 1); ax.set_ylabel("mAP@50"); ax.legend(); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(IMG / "results_chart.png", dpi=170); plt.close()

# two unannotated photos with model output (illustration only)
import pandas as pd
p = pd.read_csv(H / "outputs/predictions_unlabelled.csv")
tall = p[p.species == "chinese_tallow"].groupby("image").confidence.max().sort_values(ascending=False).index[:2]
extra = Path(r"C:\Users\varun\Downloads\AB Oppenheimer Flight 01\IMAGES")
s = Image.new("RGB", (2212, 783), "white"); d0 = ImageDraw.Draw(s)
for k, n in enumerate(tall):
    im = Image.open(extra / n).convert("RGB"); d = ImageDraw.Draw(im); q = p[p.image == n]
    for r in q.itertuples(): d.rectangle([r.x1, r.y1, r.x2, r.y2], outline=(255, 40, 40) if r.class_id == 0 else (255, 220, 0), width=16)
    s.paste(im.resize((1100, 733), Image.LANCZOS), (k*1112, 50))
    d0.text((k*1112+6, 8), f"{n[-9:-4]}: {(q.class_id==0).sum()} Rose, {(q.class_id==1).sum()} Tallow candidates", fill="black", font=font)
s.save(IMG / "unannotated.jpg", quality=90); print("ok")
