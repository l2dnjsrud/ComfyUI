#!/usr/bin/env python3
"""Run a YOLO panel detector and export overlay/crops/layout candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image
from ultralytics import YOLO


def clamp_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    return x1, y1, x2 - x1, y2 - y1


def reading_order(boxes: list[dict], page_height: int) -> list[dict]:
    def key(item: dict) -> tuple[int, int]:
        x, y, _, _ = item["bbox"]
        return (round(y / max(1, page_height * 0.08)), x)

    return sorted(boxes, key=key)


def draw_overlay(image_path: Path, boxes: list[dict], out_path: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    for index, item in enumerate(boxes, 1):
        x, y, w, h = item["bbox"]
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 6)
        label = f"{index}:{item['confidence']:.2f}"
        cv2.putText(image, label, (x + 16, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4, cv2.LINE_AA)
    cv2.imwrite(str(out_path), image)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("output/panels/yolo_detector"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    model = YOLO(str(args.model))
    results = model.predict(str(args.image), conf=args.conf, iou=args.iou, imgsz=args.imgsz, verbose=False)
    result = results[0]

    pil_image = Image.open(args.image).convert("RGBA")
    width, height = pil_image.size
    candidates: list[dict] = []
    if result.boxes is not None:
        for box in result.boxes:
            xyxy = [int(round(v)) for v in box.xyxy[0].tolist()]
            x, y, w, h = clamp_box(xyxy[0], xyxy[1], xyxy[2], xyxy[3], width, height)
            candidates.append(
                {
                    "bbox": [x, y, w, h],
                    "confidence": float(box.conf[0].item()),
                    "class": int(box.cls[0].item()),
                }
            )

    candidates = reading_order(candidates, height)
    stem = args.name or args.image.stem
    out_dir = args.out_dir / stem
    crops_dir = out_dir / "panels"
    crops_dir.mkdir(parents=True, exist_ok=True)

    panels = []
    for index, item in enumerate(candidates, 1):
        x, y, w, h = item["bbox"]
        panel_id = f"panel_{index:03d}"
        relative = Path("panels") / f"{panel_id}.png"
        pil_image.crop((x, y, x + w, y + h)).save(out_dir / relative)
        panels.append(
            {
                "id": panel_id,
                "bbox": item["bbox"],
                "path": relative.as_posix(),
                "confidence": item["confidence"],
                "class": item["class"],
            }
        )

    payload = {"source_image": str(args.image), "page_size": [width, height], "panels": panels}
    with (out_dir / "layout.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    draw_overlay(args.image, panels, out_dir / "overlay.png")
    print(f"panels={len(panels)}")
    print(f"layout={out_dir / 'layout.json'}")
    print(f"overlay={out_dir / 'overlay.png'}")


if __name__ == "__main__":
    main()
