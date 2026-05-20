from __future__ import annotations

import copy
import json
import time
import uuid
from pathlib import Path
from typing import Any

import requests


class ComfyUIError(RuntimeError):
    pass


class ComfyClient:
    def __init__(self, server: str = "http://127.0.0.1:8188", timeout: int = 30) -> None:
        self.server = server.rstrip("/")
        self.timeout = timeout
        self.client_id = str(uuid.uuid4())

    def upload_image(self, image_path: str | Path, subfolder: str = "manga_color_pipeline") -> str:
        path = Path(image_path)
        with path.open("rb") as file:
            response = requests.post(
                f"{self.server}/upload/image",
                files={"image": (path.name, file, "image/png")},
                data={"type": "input", "subfolder": subfolder, "overwrite": "true"},
                timeout=self.timeout,
            )
        response.raise_for_status()
        data = response.json()
        name = data.get("name", path.name)
        returned_subfolder = data.get("subfolder", subfolder)
        return f"{returned_subfolder}/{name}" if returned_subfolder else name

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        response = requests.post(
            f"{self.server}/prompt",
            json={"prompt": workflow, "client_id": self.client_id},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise ComfyUIError(json.dumps(data["error"], indent=2))
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError(f"ComfyUI did not return prompt_id: {data}")
        return str(prompt_id)

    def wait_for_history(self, prompt_id: str, poll_interval: float = 1.0, timeout: int = 600) -> dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            response = requests.get(f"{self.server}/history/{prompt_id}", timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if prompt_id in data:
                return data[prompt_id]
            time.sleep(poll_interval)
        raise TimeoutError(f"Timed out waiting for ComfyUI prompt {prompt_id}")

    def download_image(self, image_info: dict[str, Any], output_path: str | Path) -> Path:
        params = {
            "filename": image_info["filename"],
            "subfolder": image_info.get("subfolder", ""),
            "type": image_info.get("type", "output"),
        }
        response = requests.get(f"{self.server}/view", params=params, timeout=self.timeout)
        response.raise_for_status()
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(response.content)
        return output

    def run_workflow_image(
        self,
        workflow: dict[str, Any],
        output_path: str | Path,
        poll_interval: float = 1.0,
        timeout: int = 600,
    ) -> Path:
        prompt_id = self.queue_prompt(workflow)
        history = self.wait_for_history(prompt_id, poll_interval, timeout)
        images = extract_output_images(history)
        if not images:
            raise ComfyUIError(f"Prompt {prompt_id} finished without output images")
        return self.download_image(images[-1], output_path)


def load_workflow(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("ComfyUI API workflow must be a JSON object")
    return data


def extract_output_images(history: dict[str, Any]) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    for output in history.get("outputs", {}).values():
        for image in output.get("images", []):
            images.append(image)
    return images


def _set_node_input(workflow: dict[str, Any], node_id: str | int | None, key: str, value: Any) -> bool:
    if node_id is None:
        return False
    node = workflow.get(str(node_id))
    if not isinstance(node, dict):
        return False
    inputs = node.setdefault("inputs", {})
    if not isinstance(inputs, dict):
        return False
    inputs[key] = value
    return True


def _set_prompt_input(workflow: dict[str, Any], node_id: str | int | None, value: str) -> bool:
    if node_id is None:
        return False
    node = workflow.get(str(node_id))
    if not isinstance(node, dict):
        return False
    inputs = node.setdefault("inputs", {})
    if not isinstance(inputs, dict):
        return False
    key = "prompt" if "prompt" in inputs else "text" if "text" in inputs else None
    if key is None:
        return False
    inputs[key] = value
    return True


def _patch_first_by_class(workflow: dict[str, Any], class_type: str, key: str, value: Any) -> bool:
    for node in workflow.values():
        if isinstance(node, dict) and node.get("class_type") == class_type:
            inputs = node.setdefault("inputs", {})
            if isinstance(inputs, dict) and key in inputs:
                inputs[key] = value
                return True
    return False


def patch_workflow(
    base_workflow: dict[str, Any],
    image_name: str,
    positive_prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    filename_prefix: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    workflow = copy.deepcopy(base_workflow)
    nodes = settings.get("nodes", {})
    sampler = settings.get("sampler", {})

    if not _set_node_input(workflow, nodes.get("load_image"), "image", image_name):
        _patch_first_by_class(workflow, "LoadImage", "image", image_name)

    if not _set_prompt_input(workflow, nodes.get("positive_prompt"), positive_prompt):
        _patch_prompt_by_heuristic(workflow, positive_prompt, positive=True)
    if not _set_prompt_input(workflow, nodes.get("negative_prompt"), negative_prompt):
        _patch_prompt_by_heuristic(workflow, negative_prompt, positive=False)

    _set_node_input(workflow, nodes.get("save_image"), "filename_prefix", filename_prefix)
    if not nodes.get("save_image"):
        _patch_first_by_class(workflow, "SaveImage", "filename_prefix", filename_prefix)

    latent_node = nodes.get("latent")
    if latent_node is not None:
        _set_node_input(workflow, latent_node, "width", width)
        _set_node_input(workflow, latent_node, "height", height)
    else:
        for class_type in ("EmptyLatentImage", "EmptyHunyuanLatentVideo", "EmptySD3LatentImage"):
            _patch_first_by_class(workflow, class_type, "width", width)
            _patch_first_by_class(workflow, class_type, "height", height)

    sampler_node = nodes.get("sampler")
    for key in ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"):
        if key in sampler:
            if sampler_node is not None:
                _set_node_input(workflow, sampler_node, key, sampler[key])
            else:
                _patch_first_by_class(workflow, "KSampler", key, sampler[key])
    return workflow


def _patch_prompt_by_heuristic(workflow: dict[str, Any], prompt: str, positive: bool) -> None:
    prompt_nodes: list[dict[str, Any]] = []
    for node in workflow.values():
        inputs = node.get("inputs", {}) if isinstance(node, dict) else {}
        if isinstance(inputs, dict) and ("prompt" in inputs or "text" in inputs):
            prompt_nodes.append(node)
    if not prompt_nodes:
        return
    index = 0 if positive else min(1, len(prompt_nodes) - 1)
    inputs = prompt_nodes[index]["inputs"]
    inputs["prompt" if "prompt" in inputs else "text"] = prompt
