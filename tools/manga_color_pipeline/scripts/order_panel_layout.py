#!/usr/bin/env python3
"""Reorder a layout.json using manga109/panel-order-estimator logic."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path


def load_order_modules(repo: Path):
    manga_utils_path = repo / "manga109utils.py"
    order_path = repo / "order_estimator.py"

    manga_mod = types.ModuleType("manga109utils")
    code = manga_utils_path.read_text(encoding="utf-8")
    # Avoid requiring manga109api just to use the BoundingBox class.
    code = code.replace("import manga109api\n", "")
    exec(compile(code, str(manga_utils_path), "exec"), manga_mod.__dict__)
    sys.modules["manga109utils"] = manga_mod

    spec = importlib.util.spec_from_file_location("order_estimator", order_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {order_path}")
    order_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(order_mod)
    return manga_mod.BoundingBox, order_mod.BoxOrderEstimator


def panel_to_bb(BoundingBox, panel: dict):
    x, y, w, h = panel["bbox"]
    return BoundingBox(xmin=x, ymin=y, xmax=x + w, ymax=y + h, id_=panel["id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("layout", type=Path)
    parser.add_argument("--repo", type=Path, default=Path("/Users/iwongyeong/AI/third_party/panel-order-estimator"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--initial-cut", choices=["one-page", "two-page", "two-page-four-panel"], default="two-page")
    args = parser.parse_args()

    BoundingBox, BoxOrderEstimator = load_order_modules(args.repo)
    data = json.loads(args.layout.read_text(encoding="utf-8"))
    panels_by_id = {panel["id"]: panel for panel in data["panels"]}
    bbs = [panel_to_bb(BoundingBox, panel) for panel in data["panels"]]
    initial_cut = None if args.initial_cut == "one-page" else args.initial_cut
    estimator = BoxOrderEstimator(bbs, pagewidth=data["page_size"][0], initial_cut_option=initial_cut)

    ordered_panels = []
    seen: set[str] = set()
    for ordered in estimator.ordered_bbs:
        for bb in ordered.panels:
            panel = panels_by_id.get(bb.id)
            if panel and panel["id"] not in seen:
                ordered_panels.append(panel)
                seen.add(panel["id"])
    for panel in data["panels"]:
        if panel["id"] not in seen:
            ordered_panels.append(panel)
    data["panels"] = [
        {**panel, "id": f"panel_{index:03d}"}
        for index, panel in enumerate(ordered_panels, 1)
    ]

    out = args.out or args.layout.with_name("layout_ordered.json")
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"panels={len(data['panels'])}")
    print(f"ordered={out}")


if __name__ == "__main__":
    main()
