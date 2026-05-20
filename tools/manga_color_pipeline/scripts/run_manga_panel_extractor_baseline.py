#!/usr/bin/env python3
"""Run Manga-Panel-Extractor's OpenCV backend without its PyQt GUI imports."""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import cv2


def install_dummy_ai_model_module() -> None:
    module = types.ModuleType("image_processing.model")

    class DummyModel:
        def __call__(self, *args, **kwargs):
            raise RuntimeError("AI model path is disabled in this baseline runner")

    module.model = DummyModel()
    sys.modules["image_processing.model"] = module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("output/panels/mpe_baseline"))
    parser.add_argument("--split-joint", action="store_true")
    parser.add_argument("--no-fallback", action="store_true")
    args = parser.parse_args()

    src_dir = args.repo / "src"
    sys.path.insert(0, str(src_dir))
    install_dummy_ai_model_module()

    from image_processing.panel import generate_panel_blocks

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    panels = generate_panel_blocks(
        image,
        split_joint_panels=args.split_joint,
        fallback=not args.no_fallback,
    )

    stem = args.image.stem
    out_dir = args.out_dir / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, panel in enumerate(panels, 1):
        cv2.imwrite(str(out_dir / f"panel_{index:02d}.png"), panel)

    print(f"panels={len(panels)}")
    print(f"out_dir={out_dir}")


if __name__ == "__main__":
    main()
