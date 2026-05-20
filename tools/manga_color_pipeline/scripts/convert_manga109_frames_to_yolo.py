#!/usr/bin/env python3
"""Convert Manga109 frame annotations into a YOLO detection dataset.

The Manga109 dataset itself is not bundled here. Point --root at a downloaded
Manga109_2017_09_28 directory containing images/ and annotations/.
"""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrameBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def to_yolo(self, width: int, height: int) -> str:
        cx = ((self.xmin + self.xmax) / 2) / width
        cy = ((self.ymin + self.ymax) / 2) / height
        w = (self.xmax - self.xmin) / width
        h = (self.ymax - self.ymin) / height
        return f"0 {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}"


@dataclass(frozen=True)
class PageRecord:
    book: str
    index: int
    width: int
    height: int
    frames: list[FrameBox]


def int_attr(node: ET.Element, name: str) -> int:
    value = node.attrib.get(name)
    if value is None:
        raise ValueError(f"Missing @{name} in {node.tag}")
    return int(value)


def parse_annotation(path: Path) -> list[PageRecord]:
    root = ET.parse(path).getroot()
    book = root.attrib.get("title") or path.stem
    records: list[PageRecord] = []
    for page in root.findall(".//page"):
        width = int_attr(page, "width")
        height = int_attr(page, "height")
        index = int_attr(page, "index")
        frames: list[FrameBox] = []
        for frame in page.findall("frame"):
            xmin = max(0, int_attr(frame, "xmin"))
            ymin = max(0, int_attr(frame, "ymin"))
            xmax = min(width, int_attr(frame, "xmax"))
            ymax = min(height, int_attr(frame, "ymax"))
            if xmax > xmin and ymax > ymin:
                frames.append(FrameBox(xmin, ymin, xmax, ymax))
        records.append(PageRecord(book, index, width, height, frames))
    return records


def image_path(root: Path, book: str, index: int) -> Path:
    return root / "images" / book / f"{index:03d}.jpg"


def copy_split(records: list[PageRecord], root: Path, out: Path, split: str) -> int:
    image_dir = out / "images" / split
    label_dir = out / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for record in records:
        src = image_path(root, record.book, record.index)
        if not src.exists():
            continue
        stem = f"{record.book}_{record.index:03d}"
        dst = image_dir / f"{stem}.jpg"
        label_path = label_dir / f"{stem}.txt"
        shutil.copy2(src, dst)
        label_path.write_text(
            "\n".join(frame.to_yolo(record.width, record.height) for frame in record.frames) + "\n",
            encoding="utf-8",
        )
        written += 1
    return written


def write_data_yaml(out: Path) -> None:
    (out / "data.yaml").write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: panel\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="Manga109_2017_09_28 root directory")
    parser.add_argument("--out", type=Path, default=Path("datasets/manga109_frames_yolo"))
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-empty", action="store_true", help="Keep pages without frame labels")
    args = parser.parse_args()

    annotation_dir = args.root / "annotations"
    records: list[PageRecord] = []
    for xml_path in sorted(annotation_dir.glob("*.xml")):
        for record in parse_annotation(xml_path):
            if record.frames or args.include_empty:
                records.append(record)

    rng = random.Random(args.seed)
    rng.shuffle(records)
    val_count = max(1, int(len(records) * args.val_ratio)) if records else 0
    val_records = records[:val_count]
    train_records = records[val_count:]

    train_written = copy_split(train_records, args.root, args.out, "train")
    val_written = copy_split(val_records, args.root, args.out, "val")
    write_data_yaml(args.out)

    print(f"records={len(records)}")
    print(f"train={train_written}")
    print(f"val={val_written}")
    print(f"data={args.out / 'data.yaml'}")


if __name__ == "__main__":
    main()
