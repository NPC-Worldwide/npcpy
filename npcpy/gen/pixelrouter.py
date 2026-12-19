"""Pixel Router text-to-image support for generate_image."""

import io
import math
import os
import re
import time
import uuid

import requests
from PIL import Image

API = "https://pixelrouter.ai/v1"


def _download(url):
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS image")
    # Signed result URLs must never receive the generation credentials.
    with requests.get(url, timeout=60, stream=True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise ValueError("Image download failed")
        data = io.BytesIO()
        for chunk in response.iter_content(65536):
            if data.tell() + len(chunk) > 32 * 1024**2:
                raise ValueError("Image exceeds 32 MiB")
            data.write(chunk)
        with Image.open(data, formats=["PNG", "JPEG", "WEBP"]) as image:
            return image.copy()


def render_image(prompt, model, width, height, api_key):
    key = api_key or os.getenv("PIXELROUTER_API_KEY", "")
    if not key.startswith("pr_live_"):
        raise ValueError("Set PIXELROUTER_API_KEY to a live key")
    cap = float(os.getenv("PIXELROUTER_MAX_USD", "0.10"))
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("PIXELROUTER_MAX_USD must be positive")
    body = {"type": "image", "model": model, "prompt": prompt, "max_cost": cap}
    if width is not None or height is not None:
        if not width or not height or min(width, height) <= 0:
            raise ValueError("Provide both width and height as positive integers")
        divisor = math.gcd(width, height)
        body["aspect_ratio"] = f"{width // divisor}:{height // divisor}"

    headers = {"Authorization": "Bearer " + key}
    token = str(uuid.uuid4())
    job_id = None
    deadline = time.monotonic() + 900
    try:
        response = requests.post(
            API + "/generations",
            headers={**headers, "Idempotency-Key": token},
            json=body,
            timeout=60,
            allow_redirects=False,
        )
        while True:
            response.raise_for_status()
            job = response.json()
            if not job_id and re.fullmatch(r"live_[a-f0-9-]{36}", job["id"]):
                job_id = job["id"]
            if not job_id or job["id"] != job_id or job["sandbox"] is not False:
                raise ValueError()
            if job["status"] == "completed":
                if (
                    job["type"] != "image"
                    or model not in ("auto", job["model"])
                    or not 0 <= job["cost_usd"] <= cap
                ):
                    raise ValueError()
                return _download(job["output"])
            if job["status"] not in ("pending", "unknown"):
                raise ValueError()
            delay = max(
                1,
                int(
                    response.headers.get("Retry-After")
                    or job.get("retry_after_seconds")
                    or 5
                ),
            )
            if time.monotonic() + delay >= deadline:
                raise TimeoutError()
            time.sleep(delay)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
            response = requests.get(
                API + "/generations/" + job_id,
                headers=headers,
                timeout=min(60, remaining),
                allow_redirects=False,
            )
    except Exception:
        raise RuntimeError(
            f"Check Pixel Router job {job_id}, request {token} before retrying"
        ) from None
