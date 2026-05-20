# Blue manuscript panel splitting findings

## Goal

Split Mr. Blue-style blue-pencil manuscript pages into individual comic panels before
running inking/coloring workflows.

## Existing open-source fit

- Kumiko: useful baseline for clean comic pages, but contour-based and not tuned for
  blue rough manuscripts with a production table.
- Manga Panel Extractor: stronger manga-focused extractor, but its own README warns
  it may not work well on manhwa-like formats.
- comfyui_panels: has a Detect Panels In Image node, but it is meant primarily for
  blank or clean panel layouts with dark shapes/borders.
- Generic YOLO/SAM nodes: viable if we train or provide prompts, but there is no
  ready-made blue manuscript panel detector.

## Additional candidate review

| Project | What it does | Applicability to blue manuscripts |
| --- | --- | --- |
| DeepPanel | U-Net-style supervised segmentation for comic panels. It labels background, borders, and panel content. | High as a training recipe. Low as a drop-in tool because the trained dataset is private and new masks are required. |
| ComicTint | React Native comic viewer with planned OpenCV-based panel detection, line extraction, and coloring. | Low as a backend dependency today. Useful only as product/UI reference; core CV features are roadmap-level. |
| MAGI | Manga understanding model: panels, text blocks, characters, OCR, reading order, associations. | Medium-high for printed manga analysis. Needs testing on blue manuscripts; likely useful for reading order and panel/text detection after line cleanup. |
| segment-anything-comic | SAM fork/training code for comic frame polygon segmentation. | High conceptually. Best candidate if we want polygon masks instead of boxes, but it needs adaptation/training on our blue manuscripts. |
| ComicPanelSplitter | C# console app for traditional comics on white backgrounds. | Low for this pipeline. Algorithm assumptions are too close to classical clean-page splitting. |
| Manga-Panel-Extractor | Python/OpenCV manga panel extractor with split-joint and fallback modes. | Medium as an immediate baseline to test. It may fail on manhwa/rough pages, but its CLI and fallback logic are worth comparing. |
| Manga109 API | Python API for reading Manga109 annotations: frame, body, face, and text bounding boxes. | High as a dataset converter/evaluation source. It is not a detector, but it can generate supervised training labels for `panel/frame` detection. |
| StackOverflow contour crop pattern | Basic threshold -> contours -> boundingRect -> crop recipe. | Already applied in the local prototype. Useful as a primitive, not a complete solution. |

## External model tests

### leoxs22/manga-panel-detector-yolo26n

Downloaded model:

```text
models/panel_detectors/leoxs22_manga_panel_detector_yolo26n/manga_panel_detector_fp32.pt
```

Runner:

```bash
.venv/bin/python scripts/run_yolo_panel_detector.py \
  '/Users/iwongyeong/Downloads/제작 과정/아데/MC-13.jpg' \
  --model models/panel_detectors/leoxs22_manga_panel_detector_yolo26n/manga_panel_detector_fp32.pt \
  --name MC-13_yolo26n \
  --conf 0.15 \
  --imgsz 1280
```

Results:

- MC-13: 5 detections
- MC-9: 6 detections
- MC-1: 5 detections

Output example:

- `output/panels/yolo_detector/MC-13_yolo26n/layout.json`
- `output/panels/yolo_detector/MC-13_yolo26n/overlay.png`

Assessment: useful as a strong candidate generator, but not final story-layout
truth. On MC-13 it returns 5 boxes, but the boxes do not perfectly match the
human story-panel definition.

### manga109/panel-order-estimator

Cloned to:

```text
/Users/iwongyeong/AI/third_party/panel-order-estimator
```

Wrapper:

```bash
.venv/bin/python scripts/order_panel_layout.py \
  output/panels/MC-13_story_5/layout.json \
  --initial-cut two-page \
  --out output/panels/MC-13_story_5/layout_ordered_panel_order_estimator.json
```

Assessment: useful for Japanese manga right-to-left ordering. For the current
Mr. Blue examples, where the desired narration was described left page first, keep
the original story layout order unless manga-style RTL ordering is explicitly needed.

### ragavsachdeva/magi

Runner:

```bash
.venv/bin/python scripts/run_magi_panel_detector.py \
  '/Users/iwongyeong/Downloads/제작 과정/아데/MC-13.jpg' \
  --name MC-13_magi_v1 \
  --max-side 1200
```

Current status:

- `shapely` dependency was installed.
- Model import then failed with the current `transformers` backbone handling:
  `Unrecognized configuration class ... for AutoBackbone`.

Assessment: do not downgrade the shared ComfyUI `transformers` package in-place.
MAGI should be tested in a separate venv with the model author's expected
dependency versions.

## Updated recommendation

The most promising path is not a single existing repo, but a hybrid:

1. Use the current blue-line CV preprocessing to isolate blue strokes and remove the
   production table.
2. Use Manga-Panel-Extractor as a quick comparative baseline, especially its
   split-joint/fallback logic.
3. Use DeepPanel or segment-anything-comic as the training architecture reference:
   panel region segmentation is a better fit than raw contour detection for these
   rough manuscripts.
4. Use Manga109 API to convert Manga109 `frame` annotations into YOLO/SAM training
   labels for a public baseline model, then fine-tune on Mr. Blue blue manuscripts.
5. Optionally evaluate MAGI after grayscale/blue cleanup. If it detects panels on
   rough pages, wrap only its detection output, not the full OCR/transcript pipeline.
6. For ComfyUI, expose the final detector as:
   - `Blue Panel Detect`: image -> overlay + polygon/bbox JSON.
   - `Blue Panel Crop`: image + JSON -> selected crop or panel batch.
   - `Blue Panel Order`: JSON -> reading-order-sorted JSON.

For production use, target polygon masks first and derive bounding crops from them.
Boxes alone are not enough for slanted gutters and overlapping hand-drawn layouts.

## Local prototype

Script:

```bash
.venv/bin/python scripts/detect_blue_panels.py '/Users/iwongyeong/Downloads/제작 과정/아데/MC-9.jpg' --name MC-9_production_v1
```

Outputs:

- `output/panels/<name>/overlay.png`
- `output/panels/<name>/line_mask.png`
- `output/panels/<name>/panels.json`
- `output/panels/<name>/crops/panel_*.png`

## Test result

The prototype filters the left production table and can now split some internal
regions with Hough-based long divider detection.

Current tuned results:

- MC-1: 4 crops
- MC-9: 4 crops
- MC-13: 6 crops

Manga-Panel-Extractor baseline produced only 2 crops on MC-1, MC-9, and MC-13,
which means it detects the two large manuscript/page regions but does not split
the internal rough panels on this dataset.

Main failure mode:

- Blue sketch strokes and panel borders share the same color.
- Long character/action strokes are often stronger than actual panel dividers.
- Outer page frames dominate contour detection.
- Slanted gutters and open panel borders need polygon detection, not only axis-aligned
  rectangles.
- Hough splitting can over-split when long character/action strokes look like panel
  dividers, so the current defaults intentionally favor conservative crops.

## Story-panel policy

For final workflow layouts, count panels by story units, not by every detected line.

Human/story criteria:

- A panel is an independent scene/action/camera unit.
- Speech bubbles, notes, production tables, and guide lines are not panels.
- Artwork protruding outside a border belongs to its original panel.
- A diagonal or long action line is ignored unless it is an actual panel boundary.

Automation policy:

1. Generate CV candidates from blue borders, gutters, and long separators.
2. Remove production sheet/table candidates.
3. Merge over-split candidates when a split does not create a new story beat.
4. Save the final story-unit boxes into `layout.json`.

Manual cleanup helper:

```bash
.venv/bin/python scripts/create_story_panel_layout.py \
  '/Users/iwongyeong/Downloads/제작 과정/아데/MC-13.jpg' \
  --out-dir output/panels/MC-13_story_5 \
  --box 719,13,1900,1556 \
  --box 719,1589,1900,1560 \
  --box 2784,349,1978,980 \
  --box 2784,1349,736,1793 \
  --box 3540,1349,1222,1793
```

This creates:

- `output/panels/MC-13_story_5/layout.json`
- `output/panels/MC-13_story_5/overlay.png`
- `output/panels/MC-13_story_5/panels/panel_001.png` through `panel_005.png`

## Recommended open-source direction

For production-quality splitting, build a small custom detector instead of relying
only on classical CV:

1. Use CV preprocessing to remove the production table and normalize blue lines.
2. Build a public baseline from Manga109 `frame` annotations via Manga109 API.
3. Annotate 100-200 Mr. Blue manuscript pages with panel polygons or boxes.
4. Fine-tune YOLO segmentation or RT-DETR/SAM-style detector on `panel` regions.
5. Wrap it as a ComfyUI custom node:
   - `Blue Panel Detect`: input IMAGE, output overlay IMAGE + bbox/polygon JSON.
   - `Blue Panel Crop`: input IMAGE + JSON, output crop batch or selected crop index.
   - Optional `Panel Debug Overlay`: visualize numbering and reading order.

This gives a reusable open-source project path while keeping the current CV script as
a fast fallback/debug baseline.

## Manga109 YOLO conversion

Converter script:

```bash
.venv/bin/python scripts/convert_manga109_frames_to_yolo.py \
  --root /path/to/Manga109_2017_09_28 \
  --out datasets/manga109_frames_yolo
```

The script converts Manga109 `frame` annotations into:

- `datasets/manga109_frames_yolo/images/train/*.jpg`
- `datasets/manga109_frames_yolo/images/val/*.jpg`
- `datasets/manga109_frames_yolo/labels/train/*.txt`
- `datasets/manga109_frames_yolo/labels/val/*.txt`
- `datasets/manga109_frames_yolo/data.yaml`

Smoke test passed with a synthetic Manga109-style XML:

```text
0 0.30000000 0.30000000 0.40000000 0.33333333
0 0.71000000 0.30000000 0.38000000 0.33333333
```

Training command once `ultralytics` is installed:

```bash
yolo detect train \
  model=yolo11n.pt \
  data=datasets/manga109_frames_yolo/data.yaml \
  epochs=80 \
  imgsz=1280 \
  batch=8
```

For Mr. Blue pages, use the Manga109-trained detector as a public baseline, then
fine-tune on blue-manuscript labels. The target class remains `panel`.
