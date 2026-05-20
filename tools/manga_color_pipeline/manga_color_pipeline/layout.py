from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Panel:
    id: str
    bbox: tuple[int, int, int, int]
    path: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Panel":
        bbox = data["bbox"]
        if len(bbox) != 4:
            raise ValueError(f"Panel {data.get('id', '<unknown>')} bbox must be [x, y, w, h]")
        return cls(
            id=str(data["id"]),
            bbox=tuple(int(v) for v in bbox),
            path=str(data["path"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "bbox": list(self.bbox), "path": self.path}


@dataclass
class PageLayout:
    source_image: str
    page_size: tuple[int, int]
    panels: list[Panel]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageLayout":
        size = data["page_size"]
        if len(size) != 2:
            raise ValueError("page_size must be [width, height]")
        return cls(
            source_image=str(data.get("source_image", "")),
            page_size=(int(size[0]), int(size[1])),
            panels=[Panel.from_dict(panel) for panel in data.get("panels", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_image": self.source_image,
            "page_size": list(self.page_size),
            "panels": [panel.to_dict() for panel in self.panels],
        }


def load_layout(path: str | Path) -> PageLayout:
    with Path(path).open("r", encoding="utf-8") as file:
        return PageLayout.from_dict(json.load(file))


def save_layout(layout: PageLayout, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(layout.to_dict(), file, indent=2, ensure_ascii=False)
        file.write("\n")


def resolve_panel_path(layout_path: str | Path, panel_path: str | Path) -> Path:
    path = Path(panel_path)
    if path.is_absolute():
        return path
    return Path(layout_path).parent / path
