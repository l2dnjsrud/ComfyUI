#!/usr/bin/env python3
"""Detect and crop comic panels from blue-pencil manuscript pages.

This prototype is tuned for Mr. Blue-style rough pages: blue panel borders on
white paper, with blue sketch lines and a production table on the left.
It uses classical CV only, so it is fast and easy to wrap as a ComfyUI node.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


@dataclass
class Divider:
    axis: str
    pos: int
    score: float


def blue_mask(bgr: np.ndarray, hue_min: int, hue_max: int, sat_min: int, val_min: int) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([hue_min, sat_min, val_min], dtype=np.uint8)
    upper = np.array([hue_max, 255, 255], dtype=np.uint8)
    return cv2.inRange(hsv, lower, upper)


def panel_line_mask(mask: np.ndarray, min_line_ratio: float, hough: bool) -> np.ndarray:
    height, width = mask.shape[:2]
    min_len = max(40, int(min(width, height) * min_line_ratio))

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len))
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vertical_kernel)
    lines = cv2.bitwise_or(horizontal, vertical)

    if hough:
        edges = cv2.Canny(mask, 50, 150)
        found = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=max(40, min_len // 2),
            minLineLength=min_len,
            maxLineGap=max(20, min_len // 4),
        )
        if found is not None:
            for [[x1, y1, x2, y2]] in found:
                length = float(np.hypot(x2 - x1, y2 - y1))
                if length < min_len:
                    continue
                cv2.line(lines, (x1, y1), (x2, y2), 255, 5)

    lines = cv2.dilate(lines, np.ones((5, 5), np.uint8), iterations=1)
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    return lines


def axis_line_mask(mask: np.ndarray, min_line_ratio: float) -> np.ndarray:
    height, width = mask.shape[:2]
    min_len = max(40, int(min(width, height) * min_line_ratio))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_len, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_len))
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vertical_kernel)
    lines = cv2.bitwise_or(horizontal, vertical)
    lines = cv2.dilate(lines, np.ones((5, 5), np.uint8), iterations=1)
    return lines


def strongest_band(scores: np.ndarray, threshold: float, margin: int) -> tuple[int, float] | None:
    active = scores >= threshold
    bands: list[tuple[int, int, float]] = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            end = i
            if end - start > 1:
                center = (start + end - 1) // 2
                if margin <= center < len(scores) - margin:
                    bands.append((start, end, float(scores[start:end].max())))
            start = None
    if start is not None:
        end = len(scores)
        center = (start + end - 1) // 2
        if margin <= center < len(scores) - margin:
            bands.append((start, end, float(scores[start:end].max())))
    if not bands:
        return None
    start, end, score = max(bands, key=lambda item: item[2])
    return (start + end - 1) // 2, score


def split_box_once(box: Box, lines: np.ndarray, min_side: int, threshold_ratio: float) -> list[Box] | None:
    crop = lines[box.y : box.y2, box.x : box.x2]
    if crop.size == 0:
        return None

    height, width = crop.shape[:2]
    if width < min_side * 2 and height < min_side * 2:
        return None

    row_scores = (crop > 0).sum(axis=1)
    col_scores = (crop > 0).sum(axis=0)
    h_candidate = strongest_band(row_scores, width * threshold_ratio, margin=max(20, int(height * 0.12)))
    v_candidate = strongest_band(col_scores, height * threshold_ratio, margin=max(20, int(width * 0.12)))

    candidates: list[tuple[str, int, float]] = []
    if h_candidate and h_candidate[0] >= min_side and height - h_candidate[0] >= min_side:
        candidates.append(("h", h_candidate[0], h_candidate[1] / max(1, width)))
    if v_candidate and v_candidate[0] >= min_side and width - v_candidate[0] >= min_side:
        candidates.append(("v", v_candidate[0], v_candidate[1] / max(1, height)))
    if not candidates:
        return None

    axis, pos, _ = max(candidates, key=lambda item: item[2])
    gutter = 8
    if axis == "h":
        return [
            Box(box.x, box.y, box.w, max(1, pos - gutter)),
            Box(box.x, box.y + pos + gutter, box.w, max(1, box.h - pos - gutter)),
        ]
    return [
        Box(box.x, box.y, max(1, pos - gutter), box.h),
        Box(box.x + pos + gutter, box.y, max(1, box.w - pos - gutter), box.h),
    ]


def recursive_split(
    boxes: list[Box],
    lines: np.ndarray,
    min_area: int,
    min_side: int,
    threshold_ratio: float,
    max_depth: int,
) -> list[Box]:
    result: list[Box] = []

    def visit(box: Box, depth: int) -> None:
        if depth >= max_depth or box.area < min_area * 1.6:
            result.append(box)
            return
        split = split_box_once(box, lines, min_side=min_side, threshold_ratio=threshold_ratio)
        if not split:
            result.append(box)
            return
        for child in split:
            if child.area >= min_area:
                visit(child, depth + 1)

    for box in boxes:
        visit(box, 0)
    result.sort(key=lambda b: (round(b.y / max(1, lines.shape[0] * 0.08)), b.x))
    return result


def cluster_dividers(dividers: list[Divider], tolerance: int) -> list[Divider]:
    clustered: list[Divider] = []
    for axis in ("h", "v"):
        axis_dividers = sorted([d for d in dividers if d.axis == axis], key=lambda d: d.pos)
        current: list[Divider] = []
        for divider in axis_dividers:
            if not current or abs(current[-1].pos - divider.pos) <= tolerance:
                current.append(divider)
            else:
                clustered.append(max(current, key=lambda d: d.score))
                current = [divider]
        if current:
            clustered.append(max(current, key=lambda d: d.score))
    return clustered


def hough_dividers(mask: np.ndarray, box: Box) -> list[Divider]:
    crop = mask[box.y : box.y2, box.x : box.x2]
    if crop.size == 0:
        return []

    height, width = crop.shape[:2]
    edges = cv2.Canny(crop, 50, 150)
    min_len = max(80, int(min(width, height) * 0.28))
    found = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(50, min_len // 3),
        minLineLength=min_len,
        maxLineGap=max(30, min_len // 3),
    )
    if found is None:
        return []

    margin_x = max(32, int(width * 0.08))
    margin_y = max(32, int(height * 0.08))
    dividers: list[Divider] = []
    for [[x1, y1, x2, y2]] in found:
        dx = x2 - x1
        dy = y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue

        abs_dx = abs(dx)
        abs_dy = abs(dy)
        if abs_dx > abs_dy * 2.2 and abs_dx > width * 0.42:
            pos = int(round((y1 + y2) / 2))
            if margin_y <= pos <= height - margin_y:
                score = (abs_dx / max(1, width)) * (length / max(1, width))
                dividers.append(Divider("h", pos, score))
        elif abs_dy > abs_dx * 2.2 and abs_dy > height * 0.35:
            pos = int(round((x1 + x2) / 2))
            if margin_x <= pos <= width - margin_x:
                score = (abs_dy / max(1, height)) * (length / max(1, height))
                dividers.append(Divider("v", pos, score))

    return cluster_dividers(dividers, tolerance=max(18, int(min(width, height) * 0.025)))


def split_by_hough_dividers(
    boxes: list[Box],
    mask: np.ndarray,
    min_area: int,
    max_depth: int,
) -> list[Box]:
    result: list[Box] = []

    def visit(box: Box, depth: int) -> None:
        if depth >= max_depth or box.area < min_area * 1.5:
            result.append(box)
            return

        candidates = hough_dividers(mask, box)
        valid: list[Divider] = []
        min_side = max(64, int(min(mask.shape[:2]) * 0.04))
        for divider in candidates:
            if divider.axis == "h":
                if divider.pos >= min_side and box.h - divider.pos >= min_side:
                    valid.append(divider)
            else:
                if divider.pos >= min_side and box.w - divider.pos >= min_side:
                    valid.append(divider)
        if not valid:
            result.append(box)
            return

        divider = max(valid, key=lambda d: d.score)
        gutter = 10
        if divider.axis == "h":
            children = [
                Box(box.x, box.y, box.w, max(1, divider.pos - gutter)),
                Box(box.x, box.y + divider.pos + gutter, box.w, max(1, box.h - divider.pos - gutter)),
            ]
        else:
            children = [
                Box(box.x, box.y, max(1, divider.pos - gutter), box.h),
                Box(box.x + divider.pos + gutter, box.y, max(1, box.w - divider.pos - gutter), box.h),
            ]

        kept = [child for child in children if child.area >= min_area]
        if len(kept) < 2:
            result.append(box)
            return
        for child in kept:
            visit(child, depth + 1)

    for box in boxes:
        visit(box, 0)
    return result


def remove_left_table_boxes(boxes: list[Box], width: int, left_ignore_ratio: float) -> list[Box]:
    """Drop Mr. Blue production-table fragments after recursive splitting."""
    filtered: list[Box] = []
    left_limit = int(width * left_ignore_ratio)
    narrow_limit = int(width * 0.18)
    for box in boxes:
        if box.x < left_limit and box.w < narrow_limit:
            continue
        filtered.append(box)
    return filtered


def merge_boxes(boxes: list[Box], overlap_threshold: float) -> list[Box]:
    merged: list[Box] = []
    for box in sorted(boxes, key=lambda b: b.area, reverse=True):
        absorbed = False
        for i, existing in enumerate(merged):
            ix1 = max(box.x, existing.x)
            iy1 = max(box.y, existing.y)
            ix2 = min(box.x2, existing.x2)
            iy2 = min(box.y2, existing.y2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / max(1, min(box.area, existing.area)) > overlap_threshold:
                nx1 = min(box.x, existing.x)
                ny1 = min(box.y, existing.y)
                nx2 = max(box.x2, existing.x2)
                ny2 = max(box.y2, existing.y2)
                merged[i] = Box(nx1, ny1, nx2 - nx1, ny2 - ny1)
                absorbed = True
                break
        if not absorbed:
            merged.append(box)
    return merged


def detect_panels(
    image: np.ndarray,
    hue_min: int,
    hue_max: int,
    sat_min: int,
    val_min: int,
    min_area_ratio: float,
    min_width_ratio: float,
    min_height_ratio: float,
    left_ignore_ratio: float,
    min_line_ratio: float,
    use_hough: bool,
    split_internal: bool,
    split_threshold: float,
    max_split_depth: int,
    padding: int,
) -> tuple[list[Box], np.ndarray]:
    mask = blue_mask(image, hue_min, hue_max, sat_min, val_min)
    lines = panel_line_mask(mask, min_line_ratio, use_hough)
    axis_lines = axis_line_mask(mask, min_line_ratio)

    height, width = image.shape[:2]
    contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[Box] = []
    page_area = width * height
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x < width * left_ignore_ratio and w < width * 0.2:
            continue
        if w * h < page_area * min_area_ratio:
            continue
        if w < width * min_width_ratio or h < height * min_height_ratio:
            continue
        if padding:
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(width, x + w + padding)
            y2 = min(height, y + h + padding)
            x, y, w, h = x1, y1, x2 - x1, y2 - y1
        boxes.append(Box(x, y, w, h))

    boxes = merge_boxes(boxes, overlap_threshold=0.82)
    if split_internal:
        boxes = recursive_split(
            boxes,
            axis_lines,
            min_area=int(page_area * min_area_ratio),
            min_side=int(min(width, height) * 0.08),
            threshold_ratio=split_threshold,
            max_depth=max_split_depth,
        )
        boxes = split_by_hough_dividers(
            boxes,
            mask,
            min_area=int(page_area * min_area_ratio),
            max_depth=max_split_depth,
        )
        boxes = remove_left_table_boxes(boxes, width=width, left_ignore_ratio=left_ignore_ratio)
    # Reading order: top-to-bottom, then left-to-right within a row.
    boxes.sort(key=lambda b: (round(b.y / max(1, height * 0.08)), b.x))
    return boxes, cv2.bitwise_or(lines, axis_lines)


def draw_overlay(image: np.ndarray, boxes: list[Box]) -> np.ndarray:
    overlay = image.copy()
    for i, box in enumerate(boxes, 1):
        cv2.rectangle(overlay, (box.x, box.y), (box.x2, box.y2), (0, 0, 255), 6)
        cv2.putText(
            overlay,
            str(i),
            (box.x + 16, box.y + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            (0, 0, 255),
            5,
            cv2.LINE_AA,
        )
    return overlay


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("output/panels"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--hue-min", type=int, default=95)
    parser.add_argument("--hue-max", type=int, default=140)
    parser.add_argument("--sat-min", type=int, default=25)
    parser.add_argument("--val-min", type=int, default=25)
    parser.add_argument("--min-area-ratio", type=float, default=0.055)
    parser.add_argument("--min-width-ratio", type=float, default=0.10)
    parser.add_argument("--min-height-ratio", type=float, default=0.12)
    parser.add_argument("--left-ignore-ratio", type=float, default=0.12)
    parser.add_argument("--min-line-ratio", type=float, default=0.09)
    parser.add_argument("--no-hough", action="store_true")
    parser.add_argument("--no-split", action="store_true")
    parser.add_argument("--split-threshold", type=float, default=0.45)
    parser.add_argument("--max-split-depth", type=int, default=2)
    parser.add_argument("--padding", type=int, default=8)
    args = parser.parse_args()

    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.input}")

    stem = args.name or args.input.stem
    out_dir = args.out_dir / stem
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    boxes, lines = detect_panels(
        image=image,
        hue_min=args.hue_min,
        hue_max=args.hue_max,
        sat_min=args.sat_min,
        val_min=args.val_min,
        min_area_ratio=args.min_area_ratio,
        min_width_ratio=args.min_width_ratio,
        min_height_ratio=args.min_height_ratio,
        left_ignore_ratio=args.left_ignore_ratio,
        min_line_ratio=args.min_line_ratio,
        use_hough=not args.no_hough,
        split_internal=not args.no_split,
        split_threshold=args.split_threshold,
        max_split_depth=args.max_split_depth,
        padding=args.padding,
    )

    overlay = draw_overlay(image, boxes)
    cv2.imwrite(str(out_dir / "line_mask.png"), lines)
    cv2.imwrite(str(out_dir / "overlay.png"), overlay)

    payload = []
    for i, box in enumerate(boxes, 1):
        crop = image[box.y : box.y2, box.x : box.x2]
        crop_path = crops_dir / f"panel_{i:02d}.png"
        cv2.imwrite(str(crop_path), crop)
        payload.append({"index": i, "box": box.as_list(), "file": str(crop_path)})

    with (out_dir / "panels.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)

    print(f"panels={len(boxes)}")
    print(f"overlay={out_dir / 'overlay.png'}")
    print(f"json={out_dir / 'panels.json'}")


if __name__ == "__main__":
    main()
