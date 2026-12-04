from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "reports" / "progress_2026-12-04"; IMG = OUT / "img"; VIZ = ROOT / "work/hires/outputs/viz"
doc = Document()
s = doc.sections[0]
s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = Inches(11), Inches(8.5)
for a in ["left_margin", "right_margin", "top_margin", "bottom_margin"]: setattr(s, a, Inches(0.7))
doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(10.5)
fp = s.footer.paragraphs[0]; fp.alignment = 2
for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
    r = fp.add_run()._r
    if tag: e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
    else: e = OxmlElement("w:instrText"); e.text = txt
    r.append(e)

def H(t, l=1): doc.add_heading(t, level=l)
def P(t, bold=False): r = doc.add_paragraph().add_run(t); r.bold = bold
def B(items):
    for i in items: doc.add_paragraph(i, style="List Bullet")
def shade(cell, fill="D9E2F3"):
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), fill); cell._tc.get_or_add_tcPr().append(sh)
def T(rows, widths):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    for i, row in enumerate(rows):
        trp = t.rows[i]._tr.get_or_add_trPr(); trp.append(OxmlElement("w:cantSplit"))
        if i == 0: trp.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j]); c.text = str(v)
            for r in c.paragraphs[0].runs: r.font.size = Pt(9.5); r.bold = i == 0
            if i == 0: shade(c)
    doc.add_paragraph()
fig = [0]
def F(path, caption, width=9.4):
    fig[0] += 1
    doc.add_picture(str(path), width=Inches(width)); doc.paragraphs[-1].paragraph_format.keep_with_next = True
    r = doc.add_paragraph().add_run(f"Figure {fig[0]}. {caption}"); r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(80, 80, 80)

doc.add_heading("Texas IDRT Invasive Species Detection", 0)
P("Progress report: work since the 20 November 2026 Phase 1 summary", True)
P("McCartney (Macartney) Rose and Chinese Tallow detection with YOLO11m on drone imagery. Report date: 4 December 2026.")

H("1. Executive summary")
P("The 20 November report gave 98.93% mAP@50 and noted that it had no held-out test. We have now tested it properly and found that the figure does not measure plant detection: the training pictures had the annotation boxes drawn into them. We rebuilt the whole workflow on the original photos and measured it on ground the model never saw.")
T([["Question", "Answer"],
   ["Is the 98.93% result usable?", "No. A reproduction scores 0.980 with drawn boxes and 0.000 on the same photos without them."],
   ["Is there now a working pipeline for original 6000×4000 photos?", "Yes: data preparation, training, evaluation and detection run from one notebook and one script."],
   ["How well does it detect today?", "Poorly. Unseen test mAP@50: 0.137 (Chinese Tallow 0.234, McCartney Rose 0.040)."],
   ["Did tiling solve it?", "Not on this data. No approach was clearly better."],
   ["Is it ready for field use?", "No. Detections are candidates for a person to check."],
   ["What is needed most?", "More annotated photos from more places, and a specialist review of the labels."]], [3.4, 6.0])
F(IMG / "results_chart.png", "Final results of the selected model by species.", 6.6)

H("2. Work completed")
T([["#", "Work item", "Outcome", "Section"],
   [1, "Audited the earlier training notebook", "Found drawn boxes in training images and validation equal to training", "4"],
   [2, "Reproduced the earlier model and tested it on four versions of the photos", "Detection exists only with drawn boxes", "4"],
   [3, "Reconciled the box counts (747 against 1,167), open since 20 November", "Overlapping outlines were merged, mostly for Rose", "4"],
   [4, "Checked image orientation", "Originals are rotated 180° when loaded the usual way; now handled", "4"],
   [5, "Verified annotated images against originals", "Same framing; coordinates transfer unchanged", "5"],
   [6, "Rebuilt labels for all 97 originals from the Labelbox export", "1,167 boxes; 34 empty label files", "5"],
   [7, "Measured ground coverage per photo from GPS and image matching", "About 90 × 60 m; neighbouring photos overlap heavily", "5"],
   [8, "Built a split by ground zone", "No shared ground between train, validation and test", "5"],
   [9, "Analysed object size under resizing and tiling", "Basis for the three variants", "5"],
   [10, "Generated and checked tiles at two scales", "700 and 542 training tiles", "5"],
   [11, "Trained three YOLO11m variants on a 6 GB laptop GPU", "Whole photo, tiles 0.75, tiles 0.5", "6"],
   [12, "Built detection on original photos with merging of tile results", "Boxes returned in original pixel coordinates", "6"],
   [13, "Chose model and thresholds on validation, then tested", "Per-species precision, recall, mAP, errors", "7"],
   [14, "Found and fixed an error in the project's scoring code", "mAP values are now not inflated", "7"],
   [15, "Checked the 34 empty photos; ran the model on 117 unannotated photos", "Candidate list for review; 1,040 candidate boxes", "8"],
   [16, "Wrote a single-photo detection script and documented the work", "Reusable by the team", "11"]], [0.4, 4.2, 3.9, 0.8])

H("3. Project timeline")
P("Dates are from the project's commit history, run logs and the earlier summary.")
T([["Date (2026)", "Milestone"], ["16 September", "Initial detection pipeline"], ["3 November", "Pipeline upgrade for drone positioning data; documentation"],
   ["12–17 November", "Image orientation fix; first tile experiments and benchmark reports"], ["19–20 November", "Phase 1 YOLO11m training and executive summary"],
   ["3–4 December", "Root-cause analysis, rebuilt pipeline, three trainings, evaluation and this report"]], [2.0, 7.4])

H("4. What was wrong with the earlier result")
T([["Problem", "Evidence", "Effect"],
   ["Boxes drawn into the training images", "Labels were read from the coloured outlines; on 5 sample images this reproduces the training labels exactly", "Model detects outlines, not plants"],
   ["Validation set = training set", "Same 97 images in both", "Score says nothing about new photos"],
   ["Boxes lost when reading outlines", "Rose 612 against 1,026 true (505 matched); Tallow 135 against 141 (134 matched)", "Wrong labels, mainly Rose"],
   ["Originals rotated 180° at loading", "Files carry an EXIF rotation that the training library applies; boxes refer to unrotated pixels", "Input and boxes misaligned on originals"]], [2.4, 4.6, 2.4])
F(IMG / "root_cause.png", "Reproduced earlier model on one photo. It detects only when the boxes are drawn into the image (top left).", 8.0)
T([["Input to the reproduced model (97 photos)", "mAP@50", "Detections at confidence ≥ 0.25"],
   ["2000×1333 with drawn boxes", "0.980", "879"], ["Same photos, 2000×1333, no boxes", "0.000", "0"],
   ["6000×4000 original, rotated as usually loaded", "0.000", "0"], ["6000×4000 original, unrotated", "0.000", "0"]], [5.0, 1.4, 2.6])
P("The reproduction used the same images and labels, 40 epochs at 1024 px, with batch size 4 instead of 32. The 20 November model file itself was not available to test.")
F(IMG / "box_counts.jpg", "Box counts on the most affected photo: outline reading against the true annotations.")
F(IMG / "orientation.png", "Left: annotations on the unrotated pixels sit on the plants. Right: the same boxes on the rotated view.", 7.8)

doc.add_page_break()
H("5. Data preparation")
H("5.1 Data", 2)
T([["Item", "Value"], ["Annotated originals", "97 photos, 6000×4000, one flight (AB Oppenheimer Flight 01)"], ["Photos with neither species", "34"],
   ["Boxes", "1,167: McCartney Rose 1,026, Chinese Tallow 141"], ["Originals on the training computer", "214 of 707, of which 117 unannotated; 349 files of a download are incomplete"]], [3.2, 6.2])
H("5.2 Annotation transfer", 2)
P("Five annotated images were compared with their originals: scale 3.0 in both directions and shift under 0.02 px, so nothing was cropped or padded. Labels for all 97 originals were written from the Labelbox export.")
F(IMG / "pair.jpg", "Annotated image, clean original, and original with the transferred boxes.")
H("5.3 Split without shared ground", 2)
P("The flight strip was cut into separate zones at least 65 m apart. Zone limits were set from box counts before any model was scored.")
T([["Split", "Photos", "Empty", "Rose boxes", "Tallow boxes"], ["Train", 50, 24, 369, 50], ["Validation", 14, 6, 35, 16], ["Test", 11, 1, 153, 50], ["Unused gap between zones", 22, 3, 469, 25]], [2.8, 1.2, 1.2, 1.3, 1.3])
F(IMG / "split.png", "Camera positions by split.", 5.2)
H("5.4 Resizing", 2)
T([["Method", "Median box, shorter side (px)", "Small boxes, 5th percentile (px)"], ["Whole photo at 1024", "32.8", "11.9"], ["Whole photo at 1280", "41.0", "14.9"], ["Tile scale 0.5", "96.0", "35.0"], ["Tile scale 0.75", "144.0", "52.5"]], [3.0, 3.0, 3.0])
P("The 2000×1333 and 6000×4000 versions reach the network at the same size when resized whole, so resolution was not the cause of the earlier failure.")
H("5.5 Tiling", 2)
T([["Tile set (1024 px, 20% overlap)", "Training tiles", "Validation tiles", "Rose / Tallow boxes in training"], ["Scale 0.75", 700, 319, "956 / 263"], ["Scale 0.5", 542, 164, "1,257 / 308"]], [3.2, 1.7, 1.7, 2.8])
P("Boxes were converted to each tile's coordinates. Empty tiles were sampled one for one, and extra tiles were added around Tallow, the rarer species.")
F(IMG / "tile_grid.jpg", "Tile layout on one original photo.")
F(IMG / "tiles_boxes.png", "Generated tiles with their label files drawn on them.")

H("6. Training and detection")
F(IMG / "pipeline.png", "Rebuilt workflow.", 9.0)
T([["Setting", "A: whole photo", "B: tiles 0.75", "B: tiles 0.5"],
   ["Input size", "1280 px", "1024 px", "1024 px"], ["Batch size", 3, 4, 4], ["Epoch limit / early-stop patience", "80 / 30", "40 / 15", "50 / 18"],
   ["Epochs run", 64, 40, 38], ["Best epoch (training tool's score)", 41, 17, 18]], [3.4, 2.0, 2.0, 2.0])
P("Common settings: YOLO11m pretrained weights, AdamW with learning rate 0.0005, flips, colour and scale changes, mosaic switched off for the last 10 epochs. GPU: RTX 3050 6 GB.")
F(IMG / "curves.png", "Training curves. The old method reaches nearly 1.0 by reading the drawn boxes. B curves are scored on tiles, so compare models with section 7.")
P("Detection on an original photo keeps the unrotated pixels, applies the same resizing or tiling as training, maps boxes back to 6000×4000, removes duplicates and exports images and CSV.")

H("7. Results")
H("7.1 How to read the scores", 2)
B(["Precision: share of the model's boxes that are correct.", "Recall: share of the annotated plants that were found.",
   "mAP@50: combined score from 0 to 1; a box counts when it overlaps the annotation by at least half. mAP@50–95 demands tighter boxes."])
H("7.2 Comparison of the three variants", 2)
T([["Model", "Validation mAP@50", "Test mAP@50", "Test Rose", "Test Tallow"],
   ["A. Whole photo at 1280 (selected)", "0.360", "0.137", "0.040", "0.234"], ["B. Tiles, scale 0.75", "0.336", "0.166", "0.056", "0.277"], ["B. Tiles, scale 0.5", "0.342", "0.043", "0.027", "0.058"]], [3.4, 1.8, 1.4, 1.3, 1.3])
P("The model was chosen on validation only. Tiles at 0.75 scored a little higher on test, but validation scores are very close and the test set is small, so no variant is shown to be better.")
H("7.3 Selected model, per species", 2)
T([["Split", "Species", "True boxes", "Found", "False alarms", "Missed", "Precision", "Recall", "mAP@50", "mAP@50–95"],
   ["Validation", "McCartney Rose", 35, 7, 241, 28, "0.028", "0.200", "0.014", "0.004"], ["Validation", "Chinese Tallow", 16, 9, 2, 7, "0.818", "0.563", "0.707", "0.415"],
   ["Test", "McCartney Rose", 153, 36, 438, 117, "0.076", "0.235", "0.040", "0.010"], ["Test", "Chinese Tallow", 50, 12, 20, 38, "0.375", "0.240", "0.234", "0.084"]], [0.9, 1.3, 0.8, 0.65, 0.85, 0.7, 0.85, 0.7, 0.75, 0.95])
P("Mean of both: validation mAP@50 0.360 (mAP@50–95 0.209), test 0.137 (0.047). Confidence thresholds were set on validation: Rose 0.021, Tallow 0.115. At 0.25 the model finds no Rose and 4 of 50 Tallow on test. 20 Rose false alarms fall on Tallow.")
P("An error in the scoring code that raised some mAP values was fixed. Any earlier draft showing 0.149 on test is replaced by these figures.")
H("7.4 Visual comparison on unseen test photos", 2)
for n in ["00003", "00073", "00004", "00074"]:
    F(VIZ / f"AB_Oppenheimer_Flight_01_{n}_compare.jpg", f"Test photo {n}. Left: original. Middle: ground truth. Right: prediction. Red = Rose, yellow = Tallow.")

H("8. Checks on other photos")
H("8.1 The 34 photos annotated as empty", 2)
P("The model reported something on all 34, nearly all low-confidence Rose, so missed annotations cannot be separated from false alarms. Some higher-scoring Tallow candidates look like tree crowns; others are clearly water plants. A specialist should review them. No labels were changed.")
F(IMG / "negative_audit.png", "Highest-scoring detections on empty photos (unverified).", 7.8)
H("8.2 Unannotated photos", 2)
P("The model processed 117 originals that have no annotations and produced 1,040 candidate boxes. Their accuracy is unknown.")
F(IMG / "unannotated.jpg", "Two unannotated photos with candidate detections (unverified).")

H("9. Follow-up on the 20 November next steps")
T([["Item from 20 November", "Status now"],
   ["Reconcile annotation counts (747 against 1,167)", "Done"], ["Full-resolution sliced inference", "Done with our own tiling; results in section 7"],
   ["Cross-flight evaluation", "Not done: no annotations for other flights. Replaced for now by a separate ground zone of the same flight"],
   ["Georeferenced map export", "Not started for this model"]], [4.2, 5.2])

H("10. Limitations")
B(["One flight, one site, one day. Performance elsewhere is unknown.", "Few training examples, especially Tallow (50 boxes in 50 photos).",
   "Validation has only 35 Rose boxes, so choices based on it are uncertain for Rose.", "Test has 11 overlapping photos of a small area; its scores are very uncertain.",
   "Rose boxes are small and overlap heavily; label consistency has not been reviewed by a specialist."])

H("11. Proposed plan for the next two weeks")
T([["When", "Activity", "Expected output"],
   ["Week 1", "Complete the image download; choose photos from other zones and flights, favouring Tallow", "Annotation list"],
   ["Week 1", "Annotate, using model candidates as a starting point; specialist review of Rose labels and empty photos", "Larger, reviewed dataset"],
   ["Week 2", "Retrain, compare whole-photo and tiled variants again", "New test scores per species"],
   ["Week 2", "Test on a different flight if annotations are ready; plan map export", "First cross-flight result"]], [1.0, 5.8, 2.6])
H("Deliverables", 2)
T([["Deliverable", "Location in the project"], ["Rebuilt training notebook", "training_phase_1/train_yolo11m_original_resolution.ipynb"], ["Detection script", "scripts/detect.py"],
   ["Selected model", "work/hires/runs/A_full1280/weights/best.pt"], ["Metrics, predictions, comparison images", "work/hires/"], ["Report figures", "reports/progress_2026-12-04/"]], [3.4, 6.0])

out = OUT / "Invasive_Species_Progress_Report_2026-12-04.docx"; doc.save(out); print(out)
