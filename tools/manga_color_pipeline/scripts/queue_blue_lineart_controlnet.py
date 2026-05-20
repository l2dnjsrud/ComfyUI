#!/usr/bin/env python3
"""Queue the blue-lineart ControlNet workflow through the ComfyUI API."""

from __future__ import annotations

import argparse
import json
import urllib.request
import uuid
from pathlib import Path


def load_workflow(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--workflow", type=Path, default=Path("user/default/workflows/blue_lineart_controlnet_api.json"))
    parser.add_argument("--lineart", required=True, help="Image filename already available to ComfyUI input, or relative path if accepted by your setup.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--controlnet", required=True)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=123456789)
    parser.add_argument("--strength", type=float, default=0.85)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--prefix", default="blue_lineart_controlnet")
    parser.add_argument("--positive", default=None)
    parser.add_argument("--negative", default=None)
    args = parser.parse_args()

    workflow = load_workflow(args.workflow)
    workflow["1"]["inputs"]["ckpt_name"] = args.checkpoint
    workflow["2"]["inputs"]["control_net_name"] = args.controlnet
    workflow["3"]["inputs"]["image"] = args.lineart
    workflow["6"]["inputs"]["strength"] = args.strength
    workflow["7"]["inputs"]["width"] = args.width
    workflow["7"]["inputs"]["height"] = args.height
    workflow["8"]["inputs"]["seed"] = args.seed
    workflow["8"]["inputs"]["steps"] = args.steps
    workflow["8"]["inputs"]["cfg"] = args.cfg
    workflow["10"]["inputs"]["filename_prefix"] = args.prefix
    if args.positive:
        workflow["4"]["inputs"]["text"] = args.positive
    if args.negative:
        workflow["5"]["inputs"]["text"] = args.negative

    client_id = str(uuid.uuid4())
    result = post_json(f"{args.server.rstrip('/')}/prompt", {"prompt": workflow, "client_id": client_id})
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
