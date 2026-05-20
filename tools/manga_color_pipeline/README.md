# Manga Color Pipeline

A Python CLI pipeline for consistent manga page coloring with ComfyUI. It splits a rough storyboard page into rectangular panels, colorizes each panel with the same prompt and control settings, then reassembles the colored panels into the original page layout.

This avoids the common one-pass problem where a full manga page gets inconsistent character colors, lighting, outfits, or story flow.

## Install

```bash
cd /Users/iwongyeong/AI/ComfyUI/tools/manga_color_pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start ComfyUI separately and make sure its API server is reachable, usually:

```bash
cd /Users/iwongyeong/AI/ComfyUI
source .venv/bin/activate
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 main.py --listen 127.0.0.1 --disable-dynamic-vram
```

## Commands

Split one page into panel crops and an editable layout file:

```bash
cd /Users/iwongyeong/AI/ComfyUI/tools/manga_color_pipeline
python3 -m manga_color_pipeline split path/to/page.png --output-dir outputs/page01/split
```

Color each detected panel through ComfyUI:

```bash
python3 -m manga_color_pipeline color \
  --layout outputs/page01/split/layout.json \
  --panel-dir outputs/page01/split/panels \
  --output-dir outputs/page01/colored_panels
```

Reassemble colored panels onto the untouched original page:

```bash
python3 -m manga_color_pipeline reassemble \
  --original path/to/page.png \
  --layout outputs/page01/split/layout.json \
  --colored-panels outputs/page01/colored_panels \
  --output outputs/page01/final_colored_page.png
```

Run the full pipeline:

```bash
python3 -m manga_color_pipeline all path/to/page.png --output-dir outputs/page01
```

## Layout Override

After `split`, edit `layout.json` manually if automatic panel detection needs correction:

```json
{
  "id": "panel_001",
  "bbox": [120, 80, 640, 360],
  "path": "panels/panel_001.png"
}
```

The `bbox` format is `[x, y, w, h]`. Reassembly uses these positions to paste colored panels back onto the original image. Margins, speech bubbles outside detected panels, the production sheet frame, and page structure remain from the original page.

## ComfyUI Workflow

The default config points at:

```text
/Users/iwongyeong/AI/ComfyUI/user/default/workflows/qwen_image_edit_page_inking_api.json
```

Update `configs/default_settings.yaml` for your actual coloring workflow. The client patches:

- `LoadImage.image`
- positive and negative prompt nodes
- latent `width` and `height`
- `KSampler` settings
- `SaveImage.filename_prefix`

For best results, export an API-format workflow from ComfyUI and set the node IDs under `comfy.nodes`.

## Prompt Presets

Edit `configs/prompt_presets.yaml` to lock character palettes, outfit colors, lighting direction, and page-level continuity notes. Use a preset with:

```bash
python3 -m manga_color_pipeline color \
  --layout outputs/page01/split/layout.json \
  --preset warm_action
```

## Notes

- Panel detection uses OpenCV contour detection for rectangular manga panels.
- The left-side production sheet area is protected by default and skipped if it looks like a narrow full-height sheet strip instead of an actual panel.
- The original page is never globally cropped. Reassembly only replaces the detected panel rectangles.
- Manual `layout.json` edits are expected for difficult thumbnails, rough borders, or unusual page designs.

## Local Bundle Contents

- `manga_color_pipeline/`: CLI package for split, color, and reassemble.
- `configs/`: Qwen, Anything img2img, and Anything ControlNet API workflow settings.
- `examples/`: minimal Python runner.
- `docs/`: blue-panel detection notes and open-source coloring research.
- `scripts/`: earlier prototype scripts used during exploration.
- `results/MC-13/`: local MC-13 split, reassembly, and model smoke-test outputs.
