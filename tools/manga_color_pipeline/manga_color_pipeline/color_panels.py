from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from tqdm import tqdm

from .comfy_client import ComfyClient, load_workflow, patch_workflow
from .layout import load_layout, resolve_panel_path
from .prompts import get_prompt_preset, prompt_for_panel


def load_settings(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    with Path(path).open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def color_panels(
    layout_path: str | Path,
    output_dir: str | Path,
    settings_path: str | Path = "configs/default_settings.yaml",
    prompt_presets_path: str | Path = "configs/prompt_presets.yaml",
    preset: str = "default",
    server: str | None = None,
    workflow_path: str | Path | None = None,
    panel_dir: str | Path | None = None,
) -> list[Path]:
    settings = load_settings(settings_path)
    comfy_settings: dict[str, Any] = settings.get("comfy", {})
    workflow_value = workflow_path or comfy_settings.get("workflow_path")
    if not workflow_value:
        raise ValueError("Set comfy.workflow_path in configs/default_settings.yaml or pass --workflow")
    workflow_file = Path(workflow_value)
    workflow = load_workflow(workflow_file)

    positive_base, negative_prompt = get_prompt_preset(prompt_presets_path, preset)
    character_notes = str(settings.get("continuity", {}).get("character_notes", ""))
    layout = load_layout(layout_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    client = ComfyClient(server or comfy_settings.get("server", "http://127.0.0.1:8188"))

    colored_paths: list[Path] = []
    for panel in tqdm(layout.panels, desc="Coloring panels"):
        panel_path = Path(panel_dir) / Path(panel.path).name if panel_dir else resolve_panel_path(layout_path, panel.path)
        with Image.open(panel_path) as image:
            width, height = image.size
        uploaded_name = client.upload_image(panel_path)
        positive_prompt = prompt_for_panel(positive_base, panel.id, character_notes)
        output_path = output / f"{panel.id}.png"
        patched = patch_workflow(
            workflow,
            uploaded_name,
            positive_prompt,
            negative_prompt,
            width,
            height,
            f"manga_color_pipeline/{panel.id}",
            comfy_settings,
        )
        client.run_workflow_image(
            patched,
            output_path,
            poll_interval=float(comfy_settings.get("poll_interval", 1.0)),
            timeout=int(comfy_settings.get("timeout", 600)),
        )
        colored_paths.append(output_path)
    return colored_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Color manga panel crops through ComfyUI.")
    parser.add_argument("--layout", required=True, help="layout.json from split command")
    parser.add_argument("--output-dir", default="outputs/colored_panels", help="Directory for colored panels")
    parser.add_argument("--settings", default="configs/default_settings.yaml", help="Pipeline settings YAML")
    parser.add_argument("--prompts", default="configs/prompt_presets.yaml", help="Prompt presets YAML")
    parser.add_argument("--preset", default="default", help="Prompt preset name")
    parser.add_argument("--server", default=None, help="ComfyUI server URL")
    parser.add_argument("--workflow", default=None, help="ComfyUI API workflow JSON")
    parser.add_argument("--panel-dir", default=None, help="Optional directory containing panel crop images")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    paths = color_panels(
        args.layout,
        args.output_dir,
        args.settings,
        args.prompts,
        args.preset,
        args.server,
        args.workflow,
        args.panel_dir,
    )
    print(f"Saved {len(paths)} colored panels")


if __name__ == "__main__":
    main()
