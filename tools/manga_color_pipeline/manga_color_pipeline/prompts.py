from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


DEFAULT_POSITIVE = (
    "Colorize this manga panel with clean anime cel shading. Preserve the exact line art, "
    "panel composition, camera angle, character identity, outfit design, speech bubbles, "
    "text, speed lines, effects, and background details. Use consistent character colors, "
    "consistent lighting direction, natural skin tones, readable shadows, and polished manga colors."
)

DEFAULT_NEGATIVE = (
    "changed line art, changed pose, changed character, different outfit, extra fingers, "
    "missing hands, cropped panel, rewritten text, damaged speech bubbles, extra panels, "
    "photorealistic, blurry, muddy colors, inconsistent lighting, watermark"
)


def load_yaml(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def get_prompt_preset(path: str | Path | None, preset: str = "default") -> tuple[str, str]:
    data = load_yaml(path)
    presets = data.get("presets", data)
    selected = presets.get(preset, {}) if isinstance(presets, dict) else {}
    positive = selected.get("positive", DEFAULT_POSITIVE)
    negative = selected.get("negative", DEFAULT_NEGATIVE)
    return str(positive), str(negative)


def prompt_for_panel(base_prompt: str, panel_id: str, character_notes: str = "") -> str:
    notes = f"\nContinuity notes: {character_notes.strip()}" if character_notes.strip() else ""
    return f"{base_prompt}\nPanel id: {panel_id}.{notes}"
