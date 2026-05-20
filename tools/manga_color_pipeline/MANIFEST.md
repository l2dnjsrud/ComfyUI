# Manga Color Pipeline Bundle

This folder collects the current code, docs, configs, scripts, and MC-13 test outputs in one place.

## Contents

```text
tools/manga_color_pipeline/
  README.md
  MANIFEST.md
  requirements.txt
  manga_color_pipeline/       # Python CLI package
  configs/                    # ComfyUI API workflows and pipeline settings
  examples/                   # Example runner
  docs/                       # Research and splitter notes
  scripts/                    # Prototype and helper scripts
  results/MC-13/              # Local test artifacts
```

## Main Validated Artifacts

- `results/MC-13/split/layout.json`: final 5-panel story layout for MC-13.
- `results/MC-13/reassemble_smoke.png`: reassembly smoke test.
- `results/MC-13/anything_test/panel_001.png`: Anything img2img smoke output.
- `results/MC-13/controlnet_test_forcefp32/panel_001.png`: successful Anything + lineart ControlNet output with fp32 forced.
- `configs/anything_controlnet_api.json`: ComfyUI API workflow used for the successful non-Qwen coloring smoke test.
- `configs/anything_controlnet_settings.yaml`: matching CLI settings.

## Notes

- Generated `__pycache__`, `.pyc`, and `.DS_Store` files are intentionally excluded from this bundle.
- The original source image is not copied into this folder because it lives in Downloads and may be large/private.
- `results/MC-13/split_v2`, `split_v3`, and `split_v4` are intermediate detector experiments kept for comparison.
