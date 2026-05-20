from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .layout import load_layout


def reassemble_page(
    original_image: str | Path,
    layout_path: str | Path,
    colored_panels_dir: str | Path,
    output_path: str | Path,
) -> Path:
    base = Image.open(original_image).convert("RGBA")
    layout = load_layout(layout_path)
    if base.size != layout.page_size:
        raise ValueError(f"Original image size {base.size} does not match layout page_size {layout.page_size}")

    colored_dir = Path(colored_panels_dir)
    for panel in layout.panels:
        x, y, w, h = panel.bbox
        colored_path = colored_dir / f"{panel.id}.png"
        if not colored_path.exists():
            raise FileNotFoundError(f"Missing colored panel: {colored_path}")
        panel_image = Image.open(colored_path).convert("RGBA")
        if panel_image.size != (w, h):
            panel_image = panel_image.resize((w, h), Image.Resampling.LANCZOS)
        base.alpha_composite(panel_image, dest=(x, y))

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reassemble colored panels onto the original manga page.")
    parser.add_argument("--original", required=True, help="Original page image")
    parser.add_argument("--layout", required=True, help="Editable layout JSON")
    parser.add_argument("--colored-panels", required=True, help="Directory containing panel_001.png outputs")
    parser.add_argument("--output", default="outputs/final_colored_page.png", help="Final colored page path")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output = reassemble_page(args.original, args.layout, args.colored_panels, args.output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
