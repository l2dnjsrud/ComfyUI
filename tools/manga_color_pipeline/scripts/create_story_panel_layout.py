#!/usr/bin/env python3
"""Create a story-unit panel layout from explicit bounding boxes.

This is for rough storyboard pages where CV candidates need human-story cleanup.
It writes the same layout shape used by the local manga_color_pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image


def parse_box(value: str) -> tuple[int, int, int, int]:
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--box must be x,y,w,h")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("--box width/height must be positive")
    return x, y, w, h


def draw_overlay(image_path: Path, boxes: list[tuple[int, int, int, int]], output: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    for index, (x, y, w, h) in enumerate(boxes, 1):
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 6)
        cv2.putText(
            image,
            str(index),
            (x + 16, y + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            (0, 0, 255),
            5,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(output), image)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--box", type=parse_box, action="append", required=True)
    parser.add_argument("--name-prefix", default="panel")
    args = parser.parse_args()

    out_dir = args.out_dir
    crops_dir = out_dir / "panels"
    crops_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image).convert("RGBA")
    panels = []
    for index, (x, y, w, h) in enumerate(args.box, 1):
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(image.width, x + w)
        y1 = min(image.height, y + h)
        panel_id = f"{args.name_prefix}_{index:03d}"
        relative = Path("panels") / f"{panel_id}.png"
        image.crop((x0, y0, x1, y1)).save(out_dir / relative)
        panels.append({"id": panel_id, "bbox": [x0, y0, x1 - x0, y1 - y0], "path": relative.as_posix()})

    layout = {
        "source_image": str(args.image),
        "page_size": [image.width, image.height],
        "panels": panels,
    }
    with (out_dir / "layout.json").open("w", encoding="utf-8") as file:
        json.dump(layout, file, ensure_ascii=False, indent=2)
        file.write("\n")
    draw_overlay(args.image, [tuple(panel["bbox"]) for panel in panels], out_dir / "overlay.png")
    print(f"panels={len(panels)}")
    print(f"layout={out_dir / 'layout.json'}")
    print(f"overlay={out_dir / 'overlay.png'}")


if __name__ == "__main__":
    main()
