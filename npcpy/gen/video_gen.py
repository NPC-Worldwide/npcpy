from __future__ import annotations

import os
from typing import Dict, List, Optional

def _default_video_path(prompt: str, suffix: str) -> str:
    """Build a unique, filesystem-safe path for a video in the videos directory."""
    import os
    import uuid

    from npcpy.npc_sysenv import get_videos_dir

    videos_dir = get_videos_dir()
    os.makedirs(videos_dir, exist_ok=True)
    safe_prompt = "".join(c for c in prompt[:20] if c.isalnum() or c in (' ', '-', '_')).rstrip()
    filename = f"{safe_prompt.replace(' ', '_')}_{uuid.uuid4().hex[:8]}_{suffix}.mp4"
    return os.path.join(videos_dir, filename)


def generate_video_minimax(
    prompt: str,
    model: str = "MiniMax-H3",
    output_path: str = "",
    api_key: str = "",
    base_url: str = "https://api.minimax.io",
    resolution: str = "2K",
    duration: int = 6,
    ratio: str = "16:9",
    poll_interval: float = 5.0,
    timeout: float = 900.0,
):
    """Generate a MiniMax H3 video and wait for its asynchronous result."""
    import os
    import time
    import requests

    token = api_key or os.environ.get("MINIMAX_API_KEY") or os.environ.get("MINIMAX_API_TOKEN")
    if not token:
        raise ValueError("A MiniMax API key is required")
    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")
    if not 4 <= int(duration) <= 15:
        raise ValueError("duration must be between 4 and 15 seconds")

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "content": [{"type": "text", "text": prompt}],
        "resolution": resolution,
        "duration": int(duration),
        "ratio": ratio,
    }
    response = requests.post(
        f"{base_url.rstrip('/')}/v2/video_generation",
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    task_id = response.json().get("task_id")
    if not task_id:
        raise RuntimeError("MiniMax video generation response did not include task_id")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status_response = requests.get(
            f"{base_url.rstrip('/')}/v2/query/video_generation/{task_id}",
            headers={"Authorization": f"Bearer {token}"},
            timeout=60,
        )
        status_response.raise_for_status()
        task = status_response.json().get("task", status_response.json())
        status = str(task.get("status", "")).lower()
        if status in {"success", "succeeded", "completed", "finished"}:
            content = task.get("content") or {}
            video_url = content.get("url") or task.get("video_url")
            if not video_url:
                raise RuntimeError("MiniMax completed task did not include a video URL")
            if not output_path:
                output_path = _default_video_path(prompt, "minimax")
            video_response = requests.get(video_url, timeout=120)
            video_response.raise_for_status()
            with open(output_path, "wb") as output_file:
                output_file.write(video_response.content)
            return output_path
        if status in {"failed", "failure", "error", "cancelled", "canceled"}:
            raise RuntimeError(task.get("error") or f"MiniMax video generation failed with status {status}")
        time.sleep(poll_interval)
    raise TimeoutError("Timed out waiting for MiniMax video generation")


def generate_video_diffusers(
    prompt,
    model,
    npc=None,
    device="cpu",
    output_path="",
    num_inference_steps=5,
    num_frames=25,
    height=256,
    width=256,
):
    if not model:
        raise ValueError("No diffusers video model specified. Pass a Hugging Face model ID as model.")

    import torch
    from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
    import numpy as np
    import os 
    import cv2

    pipe = DiffusionPipeline.from_pretrained(
        model, torch_dtype=torch.float32
    ).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    output = pipe(
        prompt,
        num_inference_steps=num_inference_steps,
        num_frames=num_frames,
        height=height,
        width=width,
    )

    def save_frames_to_video(frames, output_path, fps=8):
        """Handle the specific 5D array format (1, num_frames, H, W, 3) with proper type conversion"""
        
        if not (
            isinstance(frames, np.ndarray)
            and frames.ndim == 5
            and frames.shape[-1] == 3
        ):
            raise ValueError(
                f"Unexpected frame format. Expected 5D RGB array, got {frames.shape}"
            )

        
        frames = (frames[0] * 255).astype(np.uint8)  

        
        height, width = frames.shape[1:3]

        
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        if not video_writer.isOpened():
            raise IOError(f"Could not open video writer for {output_path}")

        
        for frame in frames:
            video_writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        video_writer.release()
        print(f"Successfully saved {frames.shape[0]} frames to {output_path}")

    if output_path == "":
        output_path = _default_video_path(prompt, "diffusers")
    save_frames_to_video(output.frames, output_path)
    return output_path

def generate_video_gemini(
    prompt: str,
    model: str = "gemini-omni-1.2-flash",
    output_path: str = "",
    api_key: str = None,
):
    """
    Generate video using Google's Gemini Interactions API.
    """
    import base64
    import os
    from google import genai

    if api_key is None:
        api_key = os.environ.get("GEMINI_API_KEY")

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(
        model=model,
        input=prompt,
    )

    output_video = getattr(interaction, "output_video", None)
    video_data = getattr(output_video, "data", None)
    if not video_data:
        raise RuntimeError("Gemini returned no video data")

    if isinstance(video_data, bytes):
        video_bytes = video_data
    else:
        video_bytes = base64.b64decode(video_data)

    from npcpy.npc_sysenv import get_videos_dir
    videos_dir = get_videos_dir()
    os.makedirs(videos_dir, exist_ok=True)
    if output_path == "":
        output_path = _default_video_path(prompt, "gemini")

    with open(output_path, "wb") as f:
        f.write(video_bytes)

    return output_path


def generate_video_loopling(
    prompt: str,
    model: str = "seedance-2.6-flash",
    output_path: str = "",
    api_key: str = "",
    resolution: str = "720p",
    duration: int = 5,
    aspect_ratio: str = "16:9",
    idempotency_key: str = "",
    poll_interval: float = 5.0,
):
    """Generate a loopling video and wait for its asynchronous result.

    An error that names an idempotency_key means the clip may exist: call again with
    that key and the same settings to collect it. The same key never starts a second clip.
    """
    import os
    import time
    import uuid
    from datetime import datetime
    import requests

    token = (api_key or os.environ.get("LOOPLING_API_KEY") or "").strip()
    if not token:
        raise ValueError("A loopling API key is required")
    if not prompt or not prompt.strip():
        raise ValueError("prompt must not be empty")

    url = "https://loopling.ai/v1/video/generations"
    headers = {"Authorization": f"Bearer {token}"}
    key = idempotency_key or str(uuid.uuid4())
    collect = f"To collect it, call generate_video_loopling with the same settings and idempotency_key={key!r}."
    payload = {
        "model": model,
        "prompt": prompt,
        "resolution": resolution,
        "duration": int(duration),
        "aspect_ratio": aspect_ratio,
        "metadata": {"client": "npcpy"},
    }

    def call(send, *args, **kwargs):
        """Return the HTTP status, the JSON answer and loopling's error message, if any."""
        try:
            response = send(*args, timeout=60, **kwargs)
            answer = response.json()
            error = answer.get("error") or {}
            return response.status_code, answer, str(error.get("message") or "")[:500]
        except (requests.RequestException, ValueError, AttributeError):
            return 0, {}, ""  # connection lost, or a page that is not loopling's

    print(f"Requesting a loopling video, idempotency_key={key}")
    for attempt in range(4):
        if attempt:
            time.sleep(poll_interval * 2 ** (attempt - 1))
        code, task, message = call(
            requests.post, url, headers={**headers, "Idempotency-Key": key}, json=payload
        )
        if task.get("id"):
            break
        # A refusal is final and free. After a lost answer it says nothing about the first request.
        if message and code not in (409, 500) and attempt == 0:
            raise RuntimeError(f"loopling refused the video: {message}")
    else:
        raise RuntimeError(
            f"No clear answer from loopling, the clip may exist. {collect} Last answer: {message or 'none'}"
        )

    task_url, started, limit = f"{url}/{task['id']}", time.monotonic(), 3600
    while task["status"] != "succeeded":
        if task["status"] in {"failed", "cancelled"}:
            raise RuntimeError(f"loopling video {task['status']}: {message}")
        if task.get("deadline_at"):
            created, deadline = (
                datetime.fromisoformat(task[name].replace("Z", "+00:00"))
                for name in ("created_at", "deadline_at")
            )
            limit = (deadline - created).total_seconds() + 60
        if time.monotonic() - started > limit:
            raise TimeoutError(f"Timed out waiting for loopling video {task['id']}. {collect}")
        time.sleep(max(poll_interval, task.get("estimated_seconds", 0) / 10))
        code, answer, message = call(requests.get, task_url, headers=headers)
        if code in (401, 403, 404):
            raise RuntimeError(f"Lost track of loopling video {task['id']}: {message} {collect}")
        if answer.get("status"):
            task = answer

    if not output_path:
        output_path = _default_video_path(prompt, "loopling")
    try:
        video_response = requests.get(task["video"]["url"], timeout=120)
        video_response.raise_for_status()
        with open(output_path, "wb") as output_file:
            output_file.write(video_response.content)
    except (OSError, KeyError) as error:
        raise RuntimeError(
            f"loopling video {task['id']} is ready but was not saved ({type(error).__name__}). {collect}"
        ) from error
    return output_path


# ---------------------------------------------------------------------------
# Video model discovery
# ---------------------------------------------------------------------------

VIDEO_PROVIDER_API_KEYS: Dict[str, str | None] = {
    "gemini": "GEMINI_API_KEY",
    "minimax": "MINIMAX_API_KEY",
    "loopling": "LOOPLING_API_KEY",
    "diffusers": None,
}


def _provider_available(provider: str) -> bool:
    if provider == "gemini":
        return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    env_key = VIDEO_PROVIDER_API_KEYS.get(provider)
    if env_key is None:
        return provider == "diffusers"
    return bool(os.environ.get(env_key))


def _gemini_video_models() -> List[dict]:
    """Enumerate video-capable models from the live Gemini Developer API."""
    models: List[dict] = []
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return models
    try:
        from google import genai
    except Exception:
        return models
    try:
        client = genai.Client(api_key=key)
        for m in client.models.list():
            dump = m.model_dump()
            actions = dump.get("supported_actions") or []
            if not any("video" in str(a).lower() for a in actions):
                continue
            name = str(dump.get("name") or "").split("/")[-1]
            if not name:
                continue
            models.append({
                "value": name,
                "provider": "gemini",
                "display_name": f"{dump.get('display_name') or name} | gemini",
            })
    except Exception as e:
        print(f"[video_gen] gemini discovery failed: {e}")
    return models


def discover_video_models() -> List[dict]:
    """All video models from live provider APIs + configured providers."""
    models: List[dict] = []
    seen = set()

    def _add(entry: dict):
        key = (entry["provider"], entry["value"])
        if key in seen:
            return
        seen.add(key)
        models.append(entry)

    # Google video-capable models from the live Gemini Developer API.
    for entry in _gemini_video_models():
        _add(entry)

    # Providers with a documented fixed model id, gated on their API key.
    provider_defaults = [
        ("gemini", "gemini-omni-1.2-flash", "Gemini Omni 1.2 Flash"),
        ("minimax", "MiniMax-H3", "MiniMax H3"),
        ("loopling", "seedance-2.6-flash", "Seedance 2.6 Flash"),
    ]
    for provider, model_id, display in provider_defaults:
        if not _provider_available(provider):
            continue
        _add({
            "value": model_id,
            "provider": provider,
            "display_name": f"{display} | {provider}",
        })

    # Local diffusers video model (no key needed).
    _add({
        "value": "damo-vilab/text-to-video-ms-1.7b",
        "provider": "diffusers",
        "display_name": "ModelScope 1.7B (Local) | diffusers",
    })

    return models


def discover_video_providers() -> List[str]:
    """Sorted list of providers that currently have usable configuration."""
    providers = {m["provider"] for m in discover_video_models()}
    providers.add("diffusers")
    return sorted(providers)
