from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from .layout import PageLayout, Panel, save_layout


def load_settings(path: str | Path | None) -> dict[str, Any]:
    defaults = {
        "split": {
            "threshold": 215,
            "min_area_ratio": 0.015,
            "max_area_ratio": 0.82,
            "min_width_ratio": 0.08,
            "min_height_ratio": 0.08,
            "border_padding": 0,
            "left_sheet_protection": True,
            "left_sheet_max_width_ratio": 0.18,
            "left_sheet_full_height_ratio": 0.72,
        }
    }
    if not path:
        return defaults
    with Path(path).open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    merged = defaults.copy()
    merged["split"] = {**defaults["split"], **loaded.get("split", {})}
    return merged


def _sort_reading_order(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    heights = [h for _, _, _, h in boxes]
    row_tolerance = max(24, int(np.median(heights) * 0.35))
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(boxes, key=lambda item: item[1]):
        placed = False
        for row in rows:
            if abs(row[0][1] - box[1]) <= row_tolerance:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])
    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda item: item[0]))
    return ordered


def _is_production_sheet_like(
    box: tuple[int, int, int, int],
    page_w: int,
    page_h: int,
    settings: dict[str, Any],
) -> bool:
    x, _, w, h = box
    if not settings.get("left_sheet_protection", True):
        return False
    left_limit = int(page_w * float(settings["left_sheet_max_width_ratio"]))
    full_height = h >= page_h * float(settings["left_sheet_full_height_ratio"])
    narrow_left_strip = x <= left_limit and w <= left_limit
    return bool(narrow_left_strip and full_height)


def _blue_line_mask(image: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(image)
    mask = ((b > 90) & (b > g * 0.85) & (b > r * 1.15)).astype("uint8") * 255
    return cv2.medianBlur(mask, 3)


def _hough_lines(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    import math

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (80, 3))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 80))
    ruled_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horizontal_kernel, iterations=1)
    ruled_lines |= cv2.morphologyEx(mask, cv2.MORPH_OPEN, vertical_kernel, iterations=1)
    lines = cv2.HoughLinesP(ruled_lines, 1, math.pi / 180, threshold=130, minLineLength=420, maxLineGap=120)
    if lines is None:
        return []
    return [tuple(int(value) for value in line[0]) for line in lines]


def _trim_attached_left_sheet(
    box: tuple[int, int, int, int],
    lines: list[tuple[int, int, int, int]],
    page_w: int,
    settings: dict[str, Any],
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    if not settings.get("left_sheet_protection", True):
        return box
    if x > page_w * float(settings["left_sheet_max_width_ratio"]):
        return box

    candidates: list[int] = []
    for x1, y1, x2, y2 in lines:
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dy < h * 0.45 or dx > max(32, dy * 0.12):
            continue
        line_x = int(round((x1 + x2) / 2))
        rel_x = (line_x - x) / float(w)
        if not 0.10 <= rel_x <= 0.28:
            continue
        overlap = max(0, min(max(y1, y2), y + h) - max(min(y1, y2), y))
        if overlap >= h * 0.45:
            candidates.append(line_x)

    if not candidates:
        return box
    trim_x = int(np.median(candidates))
    if trim_x <= x or trim_x >= x + w:
        return box
    return trim_x, y, x + w - trim_x, h


def _best_split_line(
    box: tuple[int, int, int, int],
    lines: list[tuple[int, int, int, int]],
    orientation: str,
) -> int | None:
    x, y, w, h = box
    scored: list[tuple[float, int]] = []
    for x1, y1, x2, y2 in lines:
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if orientation == "horizontal":
            if dx < w * 0.55 or dy > max(90, dx * 0.12):
                continue
            line_y = int(round((y1 + y2) / 2))
            rel = (line_y - y) / float(h)
            if not 0.16 <= rel <= 0.84:
                continue
            start = max(min(x1, x2), x)
            end = min(max(x1, x2), x + w)
            overlap = max(0, end - start)
            touches_both_sides = start <= x + w * 0.22 and end >= x + w * 0.78
            if overlap < w * 0.68 or not touches_both_sides:
                continue
            scored.append((overlap - abs(rel - 0.5) * w * 0.25, line_y))
        else:
            if dy < h * 0.55 or dx > max(90, dy * 0.12):
                continue
            line_x = int(round((x1 + x2) / 2))
            rel = (line_x - x) / float(w)
            if not 0.16 <= rel <= 0.84:
                continue
            start = max(min(y1, y2), y)
            end = min(max(y1, y2), y + h)
            overlap = max(0, end - start)
            touches_both_sides = start <= y + h * 0.22 and end >= y + h * 0.78
            if overlap < h * 0.68 or not touches_both_sides:
                continue
            scored.append((overlap - abs(rel - 0.5) * h * 0.25, line_x))

    if not scored:
        return None
    values = [value for _, value in sorted(scored, reverse=True)[:8]]
    return int(np.median(values))


def _split_large_box(
    box: tuple[int, int, int, int],
    lines: list[tuple[int, int, int, int]],
    page_area: int,
    min_area_ratio: float,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    x, y, w, h = box
    if depth >= 4 or (w * h) < page_area * min_area_ratio * 1.6:
        return [box]

    split_y = _best_split_line(box, lines, "horizontal")
    if split_y is not None:
        top_h = split_y - y
        bottom_h = y + h - split_y
        if top_h > h * 0.22 and bottom_h > h * 0.22:
            return (
                _split_large_box((x, y, w, top_h), lines, page_area, min_area_ratio, depth + 1)
                + _split_large_box((x, split_y, w, bottom_h), lines, page_area, min_area_ratio, depth + 1)
            )

    split_x = _best_split_line(box, lines, "vertical")
    if split_x is not None:
        left_w = split_x - x
        right_w = x + w - split_x
        if left_w > w * 0.22 and right_w > w * 0.22:
            return (
                _split_large_box((x, y, left_w, h), lines, page_area, min_area_ratio, depth + 1)
                + _split_large_box((split_x, y, right_w, h), lines, page_area, min_area_ratio, depth + 1)
            )
    return [box]


def detect_panel_boxes(image_path: str | Path, settings_path: str | Path | None = None) -> list[tuple[int, int, int, int]]:
    settings = load_settings(settings_path)["split"]
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    page_h, page_w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, int(settings["threshold"]), 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blue_lines = _hough_lines(_blue_line_mask(image))

    page_area = page_w * page_h
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < page_area * float(settings["min_area_ratio"]):
            continue
        if area > page_area * float(settings["max_area_ratio"]):
            continue
        if w < page_w * float(settings["min_width_ratio"]):
            continue
        if h < page_h * float(settings["min_height_ratio"]):
            continue
        if _is_production_sheet_like((x, y, w, h), page_w, page_h, settings):
            continue
        boxes.append(_trim_attached_left_sheet((x, y, w, h), blue_lines, page_w, settings))

    # Remove boxes that mostly contain another larger detection duplicate.
    deduped: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda item: item[2] * item[3], reverse=True):
        x, y, w, h = box
        duplicate = False
        for kept in deduped:
            kx, ky, kw, kh = kept
            ix1, iy1 = max(x, kx), max(y, ky)
            ix2, iy2 = min(x + w, kx + kw), min(y + h, ky + kh)
            overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if overlap / float(w * h) > 0.88:
                duplicate = True
                break
        if not duplicate:
            deduped.append(box)
    refined: list[tuple[int, int, int, int]] = []
    for box in deduped:
        refined.extend(
            _split_large_box(
                box,
                blue_lines,
                page_area,
                float(settings["min_area_ratio"]),
            )
        )
    return _sort_reading_order(refined)


def split_page(
    image_path: str | Path,
    output_dir: str | Path,
    layout_path: str | Path | None = None,
    settings_path: str | Path | None = None,
) -> PageLayout:
    source = Path(image_path)
    out_dir = Path(output_dir)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    layout_file = Path(layout_path) if layout_path else out_dir / "layout.json"

    boxes = detect_panel_boxes(source, settings_path)
    image = Image.open(source).convert("RGBA")
    panels: list[Panel] = []
    padding = int(load_settings(settings_path)["split"].get("border_padding", 0))
    for index, (x, y, w, h) in enumerate(boxes, start=1):
        x0 = max(0, x - padding)
        y0 = max(0, y - padding)
        x1 = min(image.width, x + w + padding)
        y1 = min(image.height, y + h + padding)
        panel_id = f"panel_{index:03d}"
        relative_path = Path("panels") / f"{panel_id}.png"
        image.crop((x0, y0, x1, y1)).save(out_dir / relative_path)
        panels.append(Panel(panel_id, (x0, y0, x1 - x0, y1 - y0), relative_path.as_posix()))

    layout = PageLayout(source_image=str(source), page_size=(image.width, image.height), panels=panels)
    save_layout(layout, layout_file)
    return layout


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split a manga page into rectangular panel crops.")
    parser.add_argument("image", help="Original manga page image")
    parser.add_argument("--output-dir", default="outputs/split", help="Directory for panels and layout.json")
    parser.add_argument("--layout", default=None, help="Optional layout JSON output path")
    parser.add_argument("--settings", default="configs/default_settings.yaml", help="Panel detection settings YAML")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    layout = split_page(args.image, args.output_dir, args.layout, args.settings)
    print(f"Saved {len(layout.panels)} panels")


if __name__ == "__main__":
    main()
