"""Meeting summary in the same format as the 20-11-2026 Progress document (used as the style template)."""
import copy
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "reports/progress_2026-12-04"; IMG = OUT / "img"; VIZ = ROOT / "work/hires/outputs/viz"
doc = Document(r"C:\Users\varun\Downloads\20-11-2026 Progress.docx")
P_ = doc.paragraphs
title_p, sub_p = copy.deepcopy(P_[0]._p.pPr), copy.deepcopy(P_[1]._p.pPr)
bullet_pr, number_pr = copy.deepcopy(P_[6]._p.pPr), copy.deepcopy(P_[17]._p.pPr)
body = doc.element.body
for el in list(body):
    if el.tag != qn("w:sectPr"): body.remove(el)
for rid, rel in list(doc.part.rels.items()):
    if rel.reltype.endswith("/image"): doc.part.drop_rel(rid)

def run(p, text, size=11, bold=None, italic=None, color=None):
    r = p.add_run(text); r.font.name = "Arial"; r.font.size = Pt(size); r.bold = bold; r.italic = italic
    if color: r.font.color.rgb = RGBColor.from_string(color)
    return r
def with_pr(pr):
    p = doc.add_paragraph()
    if pr is not None:
        if p._p.pPr is not None: p._p.remove(p._p.pPr)
        p._p.insert(0, copy.deepcopy(pr))
    return p
def title(t, size, pr): run(with_pr(pr), t, size)
def H1(t): doc.add_paragraph(t, style="Heading 1")
def H2(t): doc.add_paragraph(t, style="Heading 2")
def H3(t): doc.add_paragraph(t, style="Heading 3")
def text(t, bold=None, italic=None): run(doc.add_paragraph(), t, bold=bold, italic=italic)
def bold(t): p = doc.add_paragraph(); run(p, t, bold=True); p.paragraph_format.keep_with_next = True
def items(lst, pr):
    for t in lst:
        p = with_pr(pr)
        if isinstance(t, tuple): run(p, t[0], bold=True); run(p, t[1])
        else: run(p, t)
def bullets(l): items(l, bullet_pr)
numbered_ids = []
def numbered(lst):
    # every numbered list restarts at 1
    num = doc.part.numbering_part.element
    base = number_pr.find(qn("w:numPr")).find(qn("w:numId")).get(qn("w:val"))
    abstract = next(n for n in num.findall(qn("w:num")) if n.get(qn("w:numId")) == base).find(qn("w:abstractNumId")).get(qn("w:val"))
    new = num.add_num(int(abstract)); new.add_lvlOverride(ilvl=0).add_startOverride(1)
    pr = copy.deepcopy(number_pr); pr.find(qn("w:numPr")).find(qn("w:numId")).set(qn("w:val"), str(new.numId))
    items(lst, pr)

def table(rows, widths):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    borders = OxmlElement("w:tblBorders")
    for side in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000"); borders.append(e)
    t._tbl.tblPr.append(borders)
    for i, row in enumerate(rows):
        trp = t.rows[i]._tr.get_or_add_trPr(); trp.append(OxmlElement("w:cantSplit"))
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j]); p = c.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = i < len(rows) - 1
            run(p, str(v), size=9.5, bold=(i == 0 or j == 0) or None)
    doc.add_paragraph()
fig = [0]
def figure(path, caption, width=6.4):
    fig[0] += 1
    doc.add_picture(str(path), width=Inches(width)); p = doc.paragraphs[-1]; p.alignment = 1; p.paragraph_format.keep_with_next = True
    c = doc.add_paragraph(); c.alignment = 1; run(c, f"Figure {fig[0]}. {caption}", size=10, italic=True)

title("Texas IDRT Invasive Species Detection — Progress Summary", 14, title_p)
title("Phase 2: Testing on Original 6000×4000 Drone Images for Macartney Rose and Chinese Tallow (4 December 2026)", 12, sub_p)

H1("Progress Since the Last Review")
H2("1. Summary")
table([["Area", "Status", "Key detail"],
       ["Original-image test", "Failed", "The Phase 1 model gave no detections on 6000×4000 images"],
       ["Cause", "Identified", "Annotation boxes were drawn into the training images; the model learned the boxes"],
       ["Phase 1 98.93% mAP@50", "Not valid", "It does not measure plant detection"],
       ["Corrected pipeline", "Built", "Clean originals, true Labelbox boxes, separate test zone, resizing and tiling"],
       ["Retraining", "Completed", "Three YOLO11m variants"],
       ["Detection accuracy", "Low, preliminary", "Unseen test mAP@50 0.137"],
       ["Blocker", "Annotations", "34 images without annotations contain target plants"]], [1.7, 1.2, 3.6])
H2("2. Work Completed")
numbered(["Tested the Phase 1 approach on the original 6000×4000 images.",
          "Reproduced the Phase 1 training and traced the cause of the failure.",
          "Reconciled the annotation counts (747 against 1,167).",
          "Transferred the Labelbox annotations to the 97 original images and checked alignment.",
          "Split the data by ground area so that test images are unseen.",
          "Resized the originals and generated 1024×1024 tiles with 20% overlap.",
          "Trained and compared three YOLO11m variants.",
          "Built detection on original images, with results mapped back to full-image coordinates.",
          "Evaluated each species separately and compared predictions with ground truth."])

H1("Findings: Why the Original Images Gave No Detections")
H2("3. Root Cause")
bullets([("Boxes in the images: ", "the notebook read labels from the red and yellow outlines and trained on those same outlined images."),
         ("No held-out data: ", "the same 97 images were used for training and validation."),
         ("Boxes lost: ", "overlapping outlines merged; Rose 612 of 1,026 and Tallow 135 of 141 boxes were extracted."),
         ("Orientation: ", "originals carry EXIF Orientation 3 and are rotated 180° when loaded, while the annotations are unrotated."),
         ("Resolution is not the cause: ", "the same images at 2000×1333 without drawn boxes also gave no detections.")])
text("Correction to the last report: the 98.93% result showed that the model had learned the drawn boxes, not the plants.", bold=True)
table([["Input to reproduced Phase 1 model (97 images)", "mAP@50", "Detections (conf ≥ 0.25)"],
       ["2000×1333 with drawn boxes", "0.980", "879"], ["2000×1333 without boxes", "0.000", "0"],
       ["6000×4000 original, rotated on loading", "0.000", "0"], ["6000×4000 original, unrotated", "0.000", "0"]], [3.5, 1.1, 1.9])
text("The reproduction used batch size 4 instead of 32 (smaller GPU). The Phase 1 model file itself was not part of this test.", italic=True)
figure(IMG / "root_cause.png", "Reproduced model: detections appear only when boxes are drawn into the image (top left)")
figure(IMG / "box_counts.jpg", "Boxes used in Phase 1 training against the true Labelbox boxes")

H1("Corrected Pipeline")
H2("4. Data Preparation")
bold("Annotation transfer")
bullets(["Annotated and original images have the same framing (scale 3×, shift under 0.02 px on 5 checked pairs).",
         "Labels for all 97 originals were written from the Labelbox export: 1,167 boxes (Rose 1,026, Tallow 141)."])
figure(IMG / "pair.jpg", "Annotated image, clean original, and original with transferred boxes")
bold("Split by ground area (neighbouring images show the same plants)")
table([["Split", "Images", "Without annotations", "Rose boxes", "Tallow boxes"], ["Train", 50, 24, 369, 50], ["Validation", 14, 6, 35, 16], ["Test", 11, 1, 153, 50], ["Unused gap", 22, 3, 469, 25]], [1.7, 0.9, 1.5, 1.1, 1.3])
bold("Resizing and tiling")
table([["Method", "Model input", "Training tiles", "Median object size seen (px)"], ["Whole image resized", "1280 px", "—", "41"], ["Tiles, scale 0.75", "1024×1024", "700", "144"], ["Tiles, scale 0.5", "1024×1024", "542", "96"]], [2.0, 1.3, 1.2, 2.0])
figure(IMG / "tile_grid.jpg", "Tile layout on one original image (20% overlap)")
figure(IMG / "tiles_boxes.png", "Generated tiles with their labels")
H2("5. Model Training")
table([["Setting", "A: whole image", "B: tiles 0.75", "B: tiles 0.5"], ["Model", "YOLO11m", "YOLO11m", "YOLO11m"], ["Input size", "1280", "1024", "1024"], ["Batch size", "3", "4", "4"], ["Epochs run", "64", "40", "38"]], [2.0, 1.5, 1.5, 1.5])
text("AdamW, lr0=0.0005, pretrained weights, early stopping. Hardware: NVIDIA RTX 3050 laptop GPU, 6 GB.")

H1("Metrics Comparison")
H2("6. Phase 1 Against Corrected Evaluation")
table([["Item", "Phase 1 (20 November)", "Now"], ["Training images", "2000×1333 with drawn boxes", "Clean originals"], ["Validation", "Same 97 images", "Separate ground zones"], ["mAP@50", "98.93% (not valid)", "36.0% validation, 13.7% test"]], [1.6, 2.4, 2.5])
H2("7. Variants Compared")
table([["Variant", "Validation mAP@50", "Test mAP@50", "Test Rose", "Test Tallow"], ["A. Whole image (selected)", "0.360", "0.137", "0.040", "0.234"], ["B. Tiles 0.75", "0.336", "0.166", "0.056", "0.277"], ["B. Tiles 0.5", "0.342", "0.043", "0.027", "0.058"]], [2.1, 1.3, 1.1, 1.0, 1.0])
text("The model was selected on validation. Tiling did not give a clear improvement.")
H2("8. Per-Class Results (selected model)")
table([["Split / class", "Boxes", "Found", "False alarms", "Missed", "Precision", "Recall", "mAP@50"],
       ["Validation Rose", 35, 7, 241, 28, "0.028", "0.200", "0.014"], ["Validation Tallow", 16, 9, 2, 7, "0.818", "0.563", "0.707"],
       ["Test Rose", 153, 36, 438, 117, "0.076", "0.235", "0.040"], ["Test Tallow", 50, 12, 20, 38, "0.375", "0.240", "0.234"]], [1.55, 0.6, 0.6, 0.8, 0.65, 0.8, 0.7, 0.75])
bold("Important Interpretation")
text("These figures are preliminary. The 34 images without annotations contain target plants but were treated as empty (24 of 50 training, 6 of 14 validation, 1 of 11 test images). The model was partly taught that real plants are background, and some false alarms may be correct detections.")
figure(IMG / "results_chart.png", "mAP@50 by species for the selected model", 5.6)
figure(IMG / "curves.png", "Training curves: Phase 1 method and the three corrected variants")
H2("9. Visual Verification: Predictions vs. Ground Truth")
for n in ["00003", "00074"]:
    figure(VIZ / f"AB_Oppenheimer_Flight_01_{n}_compare.jpg", f"Unseen test image {n}: original, ground truth, prediction (Red: Rose, Yellow: Tallow)")

H1("What Did Not Work and Current Blockers")
H2("10. Open Problems")
bullets([("Original-image detection is not reliable: ", "most plants in the test area are missed."),
         ("Macartney Rose is barely detected: ", "36 of 153 found on test, with 438 false alarms."),
         ("Annotations are incomplete: ", "34 of 97 images contain plants but have no boxes."),
         ("Little data: ", "one flight; only 50 Tallow boxes in the training images."),
         ("Cross-flight testing is not possible yet: ", "the other sites do not have these species, and new flights are not likely before February.")])

H1("Clarifications, Requests and Next Steps")
H2("11. Follow-up on Team Answers")
table([["Topic", "Answer received", "Our note"],
       ["2000×1333 images", "Not resized by the team; possibly a download issue", "They are previews made by our export script, which also draws the boxes. Not a download issue."],
       ["Original annotations", "Raw images from ADLS plus annotation JSON", "Agreed; this is the approach now used."],
       ["34 images", "They contain targets", "Need annotation."],
       ["Other sites", "No target species there", "Further data must come from AB Oppenheimer or new flights."]], [1.4, 2.2, 2.9])
H2("12. Status of the 20 November Next Steps")
table([["Item", "Status"], ["Annotation-count reconciliation", "Done"], ["Full-resolution tiled inference", "Done (own tiling); accuracy low"], ["Cross-flight evaluation", "Blocked: no suitable second site"], ["Georeferenced GIS export", "Not started"]], [3.0, 3.5])
H2("13. Requests to the Team")
numbered([("Load the 97 annotated original images (6000×4000) into ADLS, ", "matching the Labelbox export, so that training and testing use one agreed source. We could compare 24 of them with our downloaded flight folder (pixels identical); the other 73 are not yet checked."),
          ("Annotate the 34 remaining images, ", "or confirm that we annotate them and you review."),
          ("Share guidance for telling the two species apart ", "from the air."),
          ("Provide more annotated AB Oppenheimer images, ", "especially with Chinese Tallow.")])
H2("14. Next Steps")
bullets(["Verify the images from ADLS against the annotation file.", "Complete the missing annotations, then retrain and re-test.",
         "Until then, leave unannotated images out of training and scoring.", "Plan georeferenced export once detection is reliable."])
H2("15. Final Verdict")
table([["Decision area", "Conclusion"], ["Phase 1 result", "98.93% mAP@50 withdrawn"], ["Pipeline", "Corrected pipeline working end to end"], ["Current performance", "Preliminary: test mAP@50 13.7%"], ["Deployment status", "Not ready for field use"], ["Needed from the team", "97 originals in ADLS and complete annotations"]], [2.0, 4.5])
bold("Overall Conclusion")
text("Since the last review we found why the model failed on original images, corrected the data pipeline and evaluation, and produced a first measured result on unseen ground. Accuracy is not yet usable. Complete annotations and a shared set of original images are needed for the next round.")

out = OUT / "04-12-2026 Progress.docx"; doc.save(out); print(out)
