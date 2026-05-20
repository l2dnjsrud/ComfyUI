#!/usr/bin/env python3
"""Queue a Qwen-Image-Edit page inking workflow through the ComfyUI API."""

from __future__ import annotations

import argparse
import json
import urllib.request
import uuid
from pathlib import Path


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
    parser.add_argument("--workflow", type=Path, default=Path("user/default/workflows/qwen_image_edit_page_inking_api.json"))
    parser.add_argument("--image", default="mc13_qwen_page_1492x1054.png")
    parser.add_argument("--diffusion-model", default="qwen_image_edit_2511_fp8mixed.safetensors")
    parser.add_argument("--text-encoder", default="qwen_2.5_vl_7b_fp8_scaled.safetensors")
    parser.add_argument("--vae", default="qwen_image_vae.safetensors")
    parser.add_argument("--lora", default="Qwen-Image-Edit-Lightning-4steps-V1.0-bf16.safetensors")
    parser.add_argument("--lora-strength", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=1492)
    parser.add_argument("--height", type=int, default=1054)
    parser.add_argument("--seed", type=int, default=2026051913)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cfg", type=float, default=3.0)
    parser.add_argument("--sampler", default="euler")
    parser.add_argument("--scheduler", default="simple")
    parser.add_argument("--prefix", default="mc13_qwen_ink")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--negative", default=None)
    args = parser.parse_args()

    workflow = json.loads(args.workflow.read_text(encoding="utf-8"))
    workflow["1"]["inputs"]["unet_name"] = args.diffusion_model
    workflow["2"]["inputs"]["clip_name"] = args.text_encoder
    workflow["3"]["inputs"]["vae_name"] = args.vae
    workflow["11"]["inputs"]["lora_name"] = args.lora
    workflow["11"]["inputs"]["strength_model"] = args.lora_strength
    workflow["4"]["inputs"]["image"] = args.image
    workflow["7"]["inputs"]["width"] = args.width
    workflow["7"]["inputs"]["height"] = args.height
    workflow["8"]["inputs"]["seed"] = args.seed
    workflow["8"]["inputs"]["steps"] = args.steps
    workflow["8"]["inputs"]["cfg"] = args.cfg
    workflow["8"]["inputs"]["sampler_name"] = args.sampler
    workflow["8"]["inputs"]["scheduler"] = args.scheduler
    workflow["10"]["inputs"]["filename_prefix"] = args.prefix
    if args.prompt:
        workflow["5"]["inputs"]["prompt"] = args.prompt
    if args.negative:
        workflow["6"]["inputs"]["prompt"] = args.negative

    result = post_json(
        f"{args.server.rstrip('/')}/prompt",
        {"prompt": workflow, "client_id": str(uuid.uuid4())},
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
