#!/usr/bin/env python3
"""Extract blue rough sketch lines into black-on-white line art.

This is intended for manga/webtoon roughs drawn with blue pencil. It can also
crop a panel before extraction so ComfyUI generation can be tested panel by
panel instead of on a full manuscript page.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_crop(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--crop must be x,y,w,h")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("crop width and height must be positive")
    return x, y, w, h


def odd_kernel(size: int) -> int:
    if size <= 1:
        return 1
    return size if size % 2 == 1 else size + 1


def extract_blue_lineart(
    image: np.ndarray,
    hue_min: int,
    hue_max: int,
    sat_min: int,
    val_min: int,
    median: int,
    close: int,
    dilate: int,
) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = np.array([hue_min, sat_min, val_min], dtype=np.uint8)
    upper = np.array([hue_max, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    if median > 1:
        mask = cv2.medianBlur(mask, odd_kernel(median))

    if close > 0:
        kernel = np.ones((close, close), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if dilate > 0:
        kernel = np.ones((dilate, dilate), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

    lineart = np.full(mask.shape, 255, dtype=np.uint8)
    lineart[mask > 0] = 0
    return mask, lineart


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("output/preprocess"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--crop", type=parse_crop, default=None, help="x,y,w,h")
    parser.add_argument("--hue-min", type=int, default=95)
    parser.add_argument("--hue-max", type=int, default=140)
    parser.add_argument("--sat-min", type=int, default=35)
    parser.add_argument("--val-min", type=int, default=35)
    parser.add_argument("--median", type=int, default=3)
    parser.add_argument("--close", type=int, default=2)
    parser.add_argument("--dilate", type=int, default=1)
    args = parser.parse_args()

    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.input}")

    if args.crop:
        x, y, w, h = args.crop
        image = image[y : y + h, x : x + w]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name or args.input.stem
    crop_path = args.out_dir / f"{stem}_crop.png"
    mask_path = args.out_dir / f"{stem}_blue_mask.png"
    lineart_path = args.out_dir / f"{stem}_lineart.png"

    mask, lineart = extract_blue_lineart(
        image=image,
        hue_min=args.hue_min,
        hue_max=args.hue_max,
        sat_min=args.sat_min,
        val_min=args.val_min,
        median=args.median,
        close=args.close,
        dilate=args.dilate,
    )

    cv2.imwrite(str(crop_path), image)
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(lineart_path), lineart)

    print(f"crop={crop_path}")
    print(f"mask={mask_path}")
    print(f"lineart={lineart_path}")


if __name__ == "__main__":
    main()
