# Open-source sketch-to-color pipeline

Goal: convert a blue rough manga/webtoon sketch into a clean line + colored image using local/open-source tools, without copainter.

## Current local state

- ComfyUI path: `/Users/iwongyeong/AI/ComfyUI`
- Installed custom nodes: `comfyui-easy-use`
- Empty model folders checked:
  - `models/checkpoints`
  - `models/controlnet`
  - `models/loras`
- Existing input: `input/example.png`

## Recommended test order

### Track A: fastest open-source baseline

Use Qwen-Image-Edit in ComfyUI as the first baseline.

Why:
- It is image-edit instruction based, so it can take the rough panel and follow a natural-language command like "clean this sketch into finished manhwa lineart and flat color."
- ComfyUI has a native workflow and official model placement guidance.
- It is more suitable than classic SDXL ControlNet when the input is a rough sketch rather than already clean line art.

Required files:

```text
models/diffusion_models/qwen_image_edit_fp8_e4m3fn.safetensors
models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors
models/vae/qwen_image_vae.safetensors
models/loras/Qwen-Image-Lightning-4steps-V1.0.safetensors   # optional speed LoRA
```

Initial prompt:

```text
Clean up this rough blue pencil sketch into a finished wuxia manhwa illustration.
Apply clean black lineart and flat webtoon coloring.
Keep the original composition, panel layout, character pose, clothing silhouette, and camera angle.
The character wears traditional Chinese martial arts robes, hanfu-inspired costume, belt accessories.
Remove blue sketch marks. Do not add extra characters.
```

Negative prompt ideas:

```text
rough sketch, blue pencil, unfinished, blurry, extra limbs, extra fingers,
bad anatomy, deformed face, changed composition, cropped character
```

Test strategy:
- Start with the center full-body panel cropped out.
- Scale input to around 1 megapixel.
- Run 3 to 5 seeds with the same prompt.
- Evaluate: composition retention, blue-line removal, face quality, robe/detail consistency.

### Track B: production-style controllable pipeline

Use explicit preprocessing + lineart ControlNet + anime/manhwa checkpoint.

Pipeline:

```text
blue rough scan
  -> OpenCV HSV blue-line extraction
  -> cleaned binary/gray line image
  -> SDXL or SD1.5 lineart ControlNet
  -> anime/webtoon checkpoint
  -> optional upscaler
```

This is more controllable and batchable, but it needs more local models and tuning than Qwen-Image-Edit.

Suggested first preprocessing:

```python
import cv2
import numpy as np

img = cv2.imread("input_panel.png")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, np.array([95, 35, 35]), np.array([140, 255, 255]))
line = np.full(img.shape[:2], 255, dtype=np.uint8)
line[mask > 0] = 0
line = cv2.medianBlur(line, 3)
cv2.imwrite("line_extracted.png", line)
```

Initial generation settings:

```text
ControlNet type: lineart / anime lineart
ControlNet strength: 0.75 to 0.9
Start/end: 0.0 / 0.8
Denoise: 0.65 to 0.85
Steps: 24 to 32
CFG: 5.0 to 7.0
Sampler: dpmpp_2m or dpmpp_2m_sde
Scheduler: karras
```

When to choose Track B:
- You need strong panel/pose preservation.
- You need batch processing across many panels.
- You have or can train a house-style LoRA.

### Track C: reference-guided colorization

Use MangaNinja or MagicColor after line extraction.

Why:
- These are closer to "line art colorization" than general image editing.
- They are useful once line art is reasonably clean and there is a reference image for costume/character colors.

MangaNinja:
- Best fit when there is a single character/reference or a small number of references.
- ComfyUI_MangaNinjia exists as a custom node.
- Expected model folders include `models/MangaNinjia` plus SD1.5, lineart ControlNet, and CLIP.

MagicColor:
- Better conceptual fit for multi-character or multi-instance color consistency.
- More research/implementation oriented; use after MangaNinja unless a ComfyUI node is available and stable.

## Recommendation for the current test

1. Do not start with whole manuscript page.
2. Crop the center full-body panel.
3. Run Qwen-Image-Edit baseline first.
4. In parallel, prepare Track B preprocessing so we can compare:
   - Qwen one-shot edit
   - extracted-line + ControlNet generation
5. If colors must match a known character sheet, add MangaNinja as the third comparison.

## Track B local test files

Added:

```text
scripts/extract_blue_lineart.py
scripts/queue_blue_lineart_controlnet.py
user/default/workflows/blue_lineart_controlnet_api.json
```

Preprocess command:

```bash
.venv/bin/python scripts/extract_blue_lineart.py input/MC-1.jpg \
  --name mc1_center \
  --crop 420,80,480,790
```

The crop format is `x,y,w,h`. Tune it after checking the manuscript image size.

Outputs:

```text
output/preprocess/mc1_center_crop.png
output/preprocess/mc1_center_blue_mask.png
output/preprocess/mc1_center_lineart.png
```

ComfyUI needs LoadImage inputs under `input/`, so copy the extracted line art before queueing:

```bash
cp output/preprocess/mc1_center_lineart.png input/mc1_center_lineart.png
```

Queue command once ComfyUI is running and models are installed:

```bash
.venv/bin/python scripts/queue_blue_lineart_controlnet.py \
  --lineart mc1_center_lineart.png \
  --checkpoint YOUR_CHECKPOINT.safetensors \
  --controlnet YOUR_LINEART_CONTROLNET.safetensors \
  --width 768 \
  --height 1024 \
  --seed 123456789 \
  --strength 0.85
```

Generation model gap right now:

```text
models/checkpoints is empty
models/controlnet is empty
```

Minimum required to run Track B:

```text
models/checkpoints/<anime_or_manhwa_sd15_or_sdxl_checkpoint>.safetensors
models/controlnet/<matching_lineart_controlnet>.safetensors
```

## Model/install checklist

Qwen baseline:
- Download Qwen-Image-Edit ComfyUI files into `models/diffusion_models`, `models/text_encoders`, and `models/vae`.
- Update ComfyUI to a build with Qwen-Image-Edit nodes/templates.

ControlNet baseline:
- Add an anime/manhwa checkpoint.
- Add SDXL or SD1.5 lineart/anime-lineart ControlNet.
- Optionally add a wuxia/manhwa LoRA.

Reference colorization:
- Install `smthemex/ComfyUI_MangaNinjia` into `custom_nodes`.
- Add MangaNinja model files under `models/MangaNinjia`.
- Add required SD1.5 and lineart ControlNet files.

## Success criteria

- Blue sketch marks are gone.
- Character pose and panel composition remain recognizable.
- Output has clean black contour lines, not painterly-only rendering.
- Flat/webtoon color blocks are usable for manual finishing.
- No major costume drift, extra limbs, or changed camera angle.

## MC-13 target quality reference

User-provided benchmark:

```text
original: /Users/iwongyeong/Downloads/제작 과정/아데/MC-13.jpg
clean line target: /Users/iwongyeong/Downloads/ChatGPT Image 2026년 5월 19일 오전 10_23_00.png
colored target: /Users/iwongyeong/Downloads/ChatGPT Image 2026년 5월 19일 오전 10_23_05.png
contact sheet: output/mc13_target_quality_contact.png
```

Important observation:

The target is not simple blue-line extraction. GPT Image interprets the rough page, reconstructs missing forms, keeps the manuscript/page layout, cleans the panel borders, redraws faces/hands/rocks/effects, and then colors under the cleaned ink.

Implication:

The current Track B baseline, `OpenCV blue extraction -> SD1.5 lineart ControlNet`, is useful only as a low-cost smoke test. It cannot reliably reach the target quality because it treats the noisy rough as hard structure and does not perform semantic inking.

Revised open-source direction:

```text
MC rough page
  -> Qwen-Image-Edit-2511 style edit: rough blue pencil -> clean manga ink page
  -> optional manual/automatic line cleanup pass
  -> MangaNinja/reference colorization or image-edit color pass
```

Why Qwen-Image-Edit-2511:

- It is an open-weight image editing model under Apache-2.0.
- ComfyUI documents a native workflow.
- The 2511 version is specifically described as improving image drift, character consistency, multi-person consistency, and geometric reasoning.
- Those properties match page-level manga cleanup better than SD1.5 ControlNet.

Why MangaNinja later:

- It targets line art colorization with precise reference following.
- It is better suited after a clean line-art page exists, not directly from blue roughs.
