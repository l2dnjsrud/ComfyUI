from __future__ import annotations

import argparse
from pathlib import Path

from .color_panels import color_panels
from .reassemble import reassemble_page
from .split_panels import split_page


def run_all(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    split_dir = root / "split"
    colored_dir = root / "colored_panels"
    final_path = Path(args.final_output or root / "final_colored_page.png")

    layout = split_page(args.image, split_dir, None, args.settings)
    layout_path = split_dir / "layout.json"
    print(f"Split {len(layout.panels)} panels into {split_dir}")

    color_panels(
        layout_path,
        colored_dir,
        args.settings,
        args.prompts,
        args.preset,
        args.server,
        args.workflow,
        None,
    )
    print(f"Colored panels saved in {colored_dir}")

    reassemble_page(args.image, layout_path, colored_dir, final_path)
    print(f"Final page saved to {final_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manga-color-pipeline",
        description="Consistent panel-by-panel manga page coloring with ComfyUI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    split = subparsers.add_parser("split", help="Detect panels and save crops plus layout.json")
    split.add_argument("image", help="Original manga page image")
    split.add_argument("--output-dir", default="outputs/split")
    split.add_argument("--layout", default=None)
    split.add_argument("--settings", default="configs/default_settings.yaml")

    color = subparsers.add_parser("color", help="Send panel crops to ComfyUI")
    color.add_argument("--layout", required=True)
    color.add_argument("--output-dir", default="outputs/colored_panels")
    color.add_argument("--settings", default="configs/default_settings.yaml")
    color.add_argument("--prompts", default="configs/prompt_presets.yaml")
    color.add_argument("--preset", default="default")
    color.add_argument("--server", default=None)
    color.add_argument("--workflow", default=None)
    color.add_argument("--panel-dir", default=None)

    reassemble = subparsers.add_parser("reassemble", help="Paste colored panels into the original page")
    reassemble.add_argument("--original", required=True)
    reassemble.add_argument("--layout", required=True)
    reassemble.add_argument("--colored-panels", required=True)
    reassemble.add_argument("--output", default="outputs/final_colored_page.png")

    all_cmd = subparsers.add_parser("all", help="Run split, color, and reassemble")
    all_cmd.add_argument("image", help="Original manga page image")
    all_cmd.add_argument("--output-dir", default="outputs")
    all_cmd.add_argument("--final-output", default=None)
    all_cmd.add_argument("--settings", default="configs/default_settings.yaml")
    all_cmd.add_argument("--prompts", default="configs/prompt_presets.yaml")
    all_cmd.add_argument("--preset", default="default")
    all_cmd.add_argument("--server", default=None)
    all_cmd.add_argument("--workflow", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "split":
        layout = split_page(args.image, args.output_dir, args.layout, args.settings)
        print(f"Saved {len(layout.panels)} panels")
    elif args.command == "color":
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
    elif args.command == "reassemble":
        output = reassemble_page(args.original, args.layout, args.colored_panels, args.output)
        print(f"Saved {output}")
    elif args.command == "all":
        run_all(args)
    else:
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
