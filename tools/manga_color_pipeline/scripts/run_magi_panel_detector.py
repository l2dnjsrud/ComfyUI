#!/usr/bin/env python3
"""Run MAGI detections and export panel/frame-like boxes when available."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_image(path: Path, max_side: int | None) -> np.ndarray:
    image = Image.open(path).convert("L").convert("RGB")
    if max_side:
        scale = min(1.0, max_side / max(image.size))
        if scale < 1:
            image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    return np.array(image)


def as_boxes(value) -> list[list[float]]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.size == 0:
        return []
    arr = arr.reshape((-1, arr.shape[-1]))
    boxes = []
    for row in arr:
        if len(row) >= 4:
            boxes.append([float(row[0]), float(row[1]), float(row[2]), float(row[3])])
    return boxes


def draw_overlay(image_path: Path, boxes: list[list[int]], output: Path) -> None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    for index, (x, y, w, h) in enumerate(boxes, 1):
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 6)
        cv2.putText(image, str(index), (x + 16, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 5, cv2.LINE_AA)
    cv2.imwrite(str(output), image)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", default="ragavsachdeva/magi")
    parser.add_argument("--out-dir", type=Path, default=Path("output/panels/magi_detector"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-side", type=int, default=1600)
    args = parser.parse_args()

    original = Image.open(args.image)
    image_np = read_image(args.image, args.max_side)
    scale_x = original.width / image_np.shape[1]
    scale_y = original.height / image_np.shape[0]

    device = choose_device(args.device)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True).to(device).eval()
    with torch.no_grad():
        results = model.predict_detections_and_associations([image_np])
    result = results[0]

    frame_key = "panels" if "panels" in result else "frames" if "frames" in result else None
    raw_boxes = as_boxes(result.get(frame_key)) if frame_key else []
    boxes: list[list[int]] = []
    for x1, y1, x2, y2 in raw_boxes:
        x = max(0, int(round(x1 * scale_x)))
        y = max(0, int(round(y1 * scale_y)))
        x_end = min(original.width, int(round(x2 * scale_x)))
        y_end = min(original.height, int(round(y2 * scale_y)))
        if x_end > x and y_end > y:
            boxes.append([x, y, x_end - x, y_end - y])

    out_dir = args.out_dir / (args.name or args.image.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_image": str(args.image),
        "page_size": [original.width, original.height],
        "device": device,
        "result_keys": sorted(result.keys()),
        "frame_key": frame_key,
        "panels": [{"id": f"panel_{i:03d}", "bbox": box} for i, box in enumerate(boxes, 1)],
    }
    (out_dir / "layout.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw_overlay(args.image, boxes, out_dir / "overlay.png")
    print(f"device={device}")
    print(f"keys={payload['result_keys']}")
    print(f"frame_key={frame_key}")
    print(f"panels={len(boxes)}")
    print(f"layout={out_dir / 'layout.json'}")
    print(f"overlay={out_dir / 'overlay.png'}")


if __name__ == "__main__":
    main()
