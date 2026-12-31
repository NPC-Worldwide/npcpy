"""Live discovery of available video generation models/providers.

Nothing here is a hardcoded model list. Models are enumerated from each
provider's own live API:

- Gemini Developer API: ``client.models.list()`` filtered to models whose
  ``supported_actions`` include a video-generation action. (At time of
  writing this returns none — Veo is not exposed on the Developer API, so we
  surface no Gemini video models rather than inventing stale ids.)
- Vertex AI: only when application default credentials are present/valid;
  lists the live model catalog the same way.
- Other providers (minimax, loopling) are listed only when their API key is
  configured, using the model id their own API documents.
- diffusers is local and always available.
"""
from __future__ import annotations

import os
from typing import Dict, List

VIDEO_PROVIDER_API_KEYS: Dict[str, str | None] = {
    "gemini": "GEMINI_API_KEY",
    "vertex": None,  # uses application default credentials, not a simple key
    "minimax": "MINIMAX_API_KEY",
    "loopling": "LOOPLING_API_KEY",
    "diffusers": None,
}


def _provider_available(provider: str) -> bool:
    env_key = VIDEO_PROVIDER_API_KEYS.get(provider)
    if env_key is None:
        return provider == "diffusers" or provider == "vertex"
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
        print(f"[video_providers] gemini discovery failed: {e}")
    return models


def _vertex_video_models() -> List[dict]:
    """Enumerate video-capable models from live Vertex AI (needs ADC)."""
    models: List[dict] = []
    try:
        import google.auth
        from google import genai
    except Exception:
        return models
    try:
        creds, project = google.auth.default()
        client = genai.Client(
            vertexai=True,
            project=project,
            location=os.environ.get("VERTEX_LOCATION", "us-central1"),
            credentials=creds,
        )
        for m in client.models.list():
            dump = m.model_dump()
            name = str(dump.get("name") or "")
            actions = dump.get("supported_actions") or []
            if not (any("video" in str(a).lower() for a in actions) or "veo" in name.lower()):
                continue
            short = name.split("/")[-1]
            models.append({
                "value": short,
                "provider": "vertex",
                "display_name": f"{dump.get('display_name') or short} | vertex",
            })
    except Exception as e:
        print(f"[video_providers] vertex discovery failed: {e}")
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

    # Google video-capable models (gemini dev API + vertex when creds work).
    for entry in _gemini_video_models():
        _add(entry)
    for entry in _vertex_video_models():
        _add(entry)

    # Providers with a documented fixed model id, gated on their API key.
    provider_defaults = [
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
