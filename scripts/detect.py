"""Detect McCartney Rose and Chinese Tallow in original drone photos with the selected model.

Usage:  .venv\Scripts\python.exe scripts\detect.py "path\to\photo.JPG" [more photos or folders]
Output: work/hires/detections/<name>_detected.jpg and detections.csv (pixel boxes in the stored, unrotated image grid).
"""
import csv, json, sys
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import batched_nms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from invasive.tiling import make_grid, extract_tile, boxes_tile_to_frame
from ultralytics import YOLO

NAMES = ["macartney_rose", "chinese_tallow"]
COL = {0: (255, 40, 40), 1: (255, 220, 0)}


def detect(model, cfg, img):
    H, W = img.shape[:2]
    device = 0 if torch.cuda.is_available() else "cpu"
    if cfg["scale"] is None:                                   # whole frame resized to 1280
        size = (1280, int(round(1280 * H / W)))
        small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        r = model.predict(np.ascontiguousarray(small[:, :, ::-1]), imgsz=1280, conf=0.001, iou=0.7, max_det=300, device=device, verbose=False)[0]
        B = r.boxes.xyxy.cpu().numpy() * np.array([W / size[0], H / size[1]] * 2)
        S, C = r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
    else:                                                      # tiles, mapped back to the full frame
        B, S, C = [], [], []
        for t in make_grid(W, H, cfg["tile"], cfg["scale"], cfg["overlap"]):
            r = model.predict(np.ascontiguousarray(extract_tile(img, t)[:, :, ::-1]), imgsz=cfg["tile"], conf=0.001, device=device, verbose=False)[0]
            xy = r.boxes.xyxy.cpu().numpy()
            cut = (((xy[:, 0] <= 2) & (t.x > 0)) | ((xy[:, 1] <= 2) & (t.y > 0)) |
                   ((xy[:, 2] >= cfg["tile"] - 2) & (t.x + t.src < W)) | ((xy[:, 3] >= cfg["tile"] - 2) & (t.y + t.src < H)))
            ok = ~cut if cfg["drop_cut"] else np.ones(len(xy), bool)
            B.append(boxes_tile_to_frame(xy[ok], t)); S.append(r.boxes.conf.cpu().numpy()[ok]); C.append(r.boxes.cls.cpu().numpy().astype(int)[ok])
        B, S, C = np.vstack(B), np.concatenate(S), np.concatenate(C)
    if len(B):
        k = batched_nms(torch.tensor(B, dtype=torch.float32), torch.tensor(S, dtype=torch.float32), torch.tensor(C), cfg["nms_iou"]).numpy()
        B, S, C = B[k], S[k], C[k]
    thr = np.array([cfg["thresholds"][NAMES[c]] for c in C])
    k = S >= thr
    return B[k], S[k], C[k]


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cfg = json.loads((ROOT / "work" / "hires" / "selected.json").read_text())
    model = YOLO(cfg["weights"])
    files = []
    for a in map(Path, sys.argv[1:]):
        files += sorted(p for p in a.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith(".")) if a.is_dir() else [a]
    out = ROOT / "work" / "hires" / "detections"; out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        with Image.open(f) as im:                              # PIL keeps the stored grid (no EXIF rotation), as in training
            img = np.array(im.convert("RGB"))
        B, S, C = detect(model, cfg, img)
        pic = Image.fromarray(img); d = ImageDraw.Draw(pic); font = ImageFont.load_default(size=max(14, pic.width // 90))
        for b, s, c in zip(B, S, C):
            d.rectangle([float(v) for v in b], outline=COL[int(c)], width=max(2, pic.width // 430))
            d.text((float(b[0]) + 15, float(b[1]) + 8), f"{NAMES[c]} {s:.2f}", fill=COL[int(c)], font=font)
            rows.append([f.name, NAMES[c], round(float(s), 4)] + [round(float(v), 1) for v in b])
        pic.save(out / f"{f.stem}_detected.jpg", quality=90)
        print(f"{f.name}: {(C == 0).sum()} rose, {(C == 1).sum()} tallow candidates")
    with open(out / "detections.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "species", "confidence", "x1", "y1", "x2", "y2"]); w.writerows(rows)
    print("saved to", out)


if __name__ == "__main__":
    main()
