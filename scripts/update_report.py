from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd(); H = ROOT / "work" / "hires"; IMG = ROOT / "reports/progress_2026-12-04/img"
fig, ax = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
for a, (run, t) in zip(ax, [("repro_old_notebook", "Old method (invalid)"), ("A_full1280", "A: whole frame 1280"), ("B_tile075", "B: tiles 0.75"), ("B_tile050", "B: tiles 0.5")]):
    d = pd.read_csv(H / "runs" / run / "results.csv"); d.columns = [c.strip() for c in d.columns]
    a.plot(d.epoch, d["metrics/mAP50(B)"], label="mAP@50"); a.plot(d.epoch, d["metrics/mAP50-95(B)"], label="mAP@50-95")
    a.set_title(t, fontsize=10); a.set_xlabel("epoch"); a.set_ylim(0, 1.05); a.grid(alpha=.3)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(IMG / "curves.png", dpi=170)

p = ROOT / "scripts/build_progress_report.py"; s = p.read_text(encoding="utf-8")
def block(start, end, new):
    global s
    i, j = s.index(start), s.index(end); s = s[:i] + new + s[j:]

block('H("1. Summary")', 'H("2. Data")', '''H("1. Summary")
B(["The earlier result of about 98% mAP@50 is not valid. The training images had the red and yellow annotation boxes drawn into them, and validation used the training images. The model learned to find the drawn boxes.",
   "We reproduced this: 0.980 mAP@50 with drawn boxes, 0.000 on the same photos without them.",
   "We rebuilt the pipeline on clean 6000×4000 originals with the true Labelbox boxes and a leakage-free split, and trained three models: one on resized whole photos and two on tiles.",
   "Final result of the model selected on validation (whole photo at 1280 px): mAP@50 = 0.360 on validation and 0.137 on unseen test photos. On test: Chinese Tallow 0.234, McCartney Rose 0.040.",
   "Tiling did not clearly improve results on this data.",
   "The model is not reliable enough for field use. More annotated data is the main need."])

''')

block('H("4.5 Inference for original photos", 2)', 'H("6. Limitations")', '''H("4.5 Inference for original photos", 2)
P("Original 6000×4000 photos are processed in their stored orientation, with the same resizing or tiling as in training. Boxes are mapped back to original coordinates, duplicates are removed, and results are saved as images and CSV. A script (scripts/detect.py) runs this on any photo.")

H("5. Results and comparison")
H("5.1 Old method against corrected method", 2)
T([["", "Old method", "Corrected method"],
   ["Training images", "2000×1333 with boxes drawn in", "Clean originals"], ["Labels", "Extracted from outlines (747)", "Labelbox boxes (1,167)"],
   ["Validation", "Same as training", "Separate ground zones"], ["mAP@50", "0.980 (reproduced), not valid", "0.360 validation, 0.137 test"],
   ["Same test photos without drawn boxes", "0.000", "0.137"]], [3.0, 3.1, 3.1])
H("5.2 The three approaches", 2)
T([["Model", "Validation mAP@50", "Test mAP@50", "Test Rose", "Test Tallow", "Epochs run"],
   ["A. Whole photo at 1280 (selected)", "0.360", "0.137", "0.040", "0.234", "64"],
   ["B. Tiles, scale 0.75", "0.336", "0.166", "0.056", "0.277", "40"],
   ["B. Tiles, scale 0.5", "0.342", "0.043", "0.027", "0.058", "38"]], [3.2, 1.5, 1.2, 1.1, 1.1, 1.0])
P("The model was chosen on validation only. Tiles at 0.75 scored slightly higher on test, but the validation scores are very close and the test set is small, so no approach is shown to be better. Changing the choice after seeing test scores would make the test result unreliable.")
F("curves.png", "Proof 7. Training curves. The old method climbs to nearly 1.0 because it reads the drawn boxes. These curves use the training tool's own validation (on tiles for B), so compare the models with the table above.", 9.3)
H("5.3 Final results per species (selected model)", 2)
T([["Split", "Species", "True boxes", "Found", "False alarms", "Missed", "Precision", "Recall", "mAP@50", "mAP@50–95"],
   ["Validation", "McCartney Rose", 35, 7, 241, 28, "0.028", "0.200", "0.014", "0.004"],
   ["Validation", "Chinese Tallow", 16, 9, 2, 7, "0.818", "0.563", "0.707", "0.415"],
   ["Test", "McCartney Rose", 153, 36, 438, 117, "0.076", "0.235", "0.040", "0.010"],
   ["Test", "Chinese Tallow", 50, 12, 20, 38, "0.375", "0.240", "0.234", "0.084"]], [0.9, 1.3, 0.8, 0.65, 0.85, 0.7, 0.85, 0.7, 0.75, 0.95])
P("Mean over both species: validation mAP@50 0.360, mAP@50–95 0.209; test mAP@50 0.137, mAP@50–95 0.047. Confidence thresholds were chosen on validation (Rose 0.021, Tallow 0.115). At the usual threshold of 0.25 the model finds no Rose at all and only 4 of 50 Tallow on test. 20 of the Rose false alarms fall on Tallow.")
P("A scoring error that slightly raised mAP values was corrected after the morning interim version of this report, which showed 0.149 on test. The figures here replace it.")
import json
for k, n in enumerate(["00003", "00073", "00004", "00074"]):
    F_path = ROOT / "work/hires/outputs/viz" / f"AB_Oppenheimer_Flight_01_{n}_compare.jpg"
    doc.add_picture(str(F_path), width=Inches(9.5)); doc.paragraphs[-1].paragraph_format.keep_with_next = True
    r = doc.add_paragraph().add_run(f"Proof {8 + k}. Unseen test photo {n}. Left: original. Middle: ground truth. Right: prediction. Red = Rose, yellow = Tallow."); r.italic = True; r.font.size = Pt(9)
H("5.4 Check of the 34 photos annotated as empty", 2)
P("The model reported something on all 34, nearly all low-confidence Rose, so this check cannot separate missed annotations from false alarms. Some higher-scoring Tallow candidates look like tree crowns and others are clearly water plants. A specialist should look at them. No labels were changed.")
F("negative_audit.png", "Proof 12. Highest-scoring detections on photos annotated as empty (unverified).", 8.5)

''')
s = s.replace('"Test scores shown here are interim. The final model must be chosen on validation, not on these test scores.",\n   ', '')
block('H("7. Next steps")', 'out = OUT /', '''H("7. Next steps")
B(["Annotate more photos from other areas and flights, particularly with Chinese Tallow, and complete the image download.",
   "Have a specialist review the Rose labels (small, heavily overlapping boxes) and the candidates on empty photos.",
   "Retrain and re-test, then compare tiling again with more data.",
   "Until then, treat detections as candidates for human checking."])
H("Files")
B(["Notebook: training_phase_1/train_yolo11m_original_resolution.ipynb", "Detection script: scripts/detect.py", "Metrics and predictions: work/hires/", "Final model: work/hires/runs/A_full1280/weights/best.pt"])
''')
s = s.replace('ROOT = ', 'ROOT = ') 
s = s.replace('OUT = Path(__file__).resolve().parents[1] / "reports" / "progress_2026-12-04"', 'ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "reports" / "progress_2026-12-04"')
p.write_text(s, encoding="utf-8")
