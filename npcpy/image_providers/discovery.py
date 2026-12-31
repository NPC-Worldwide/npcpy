"""Image generation provider / model discovery.

This module replaces the hardcoded ``_IMAGE_MODELS_FALLBACK`` dict that used to
live in ``npcpy.serve``.  It provides:

* ``ProviderRegistry`` — a registry of provider-specific discovery callables.
* ``register_provider`` — a public decorator/API so users can add new providers
  at runtime by dropping a module or calling the register function.
* Built-in discovery helpers for litellm-backed providers, local diffusers cache,
  Ollama, and the static fallback lists that used to live in ``serve.py``.
"""

from __future__ import annotations

import os
import json
import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# Public data shape
# ---------------------------------------------------------------------------

ImageModel = Dict[str, str]
DiscoverFn = Callable[[], List[ImageModel]]


class ProviderRegistry:
    """Registry of provider discovery functions.

    Examples
    --------
    >>> from npcpy.image_providers import register_provider
    >>> @register_provider("my_provider")
    ... def discover_my_provider():
    ...     return [{"value": "my-model", "provider": "my_provider",
    ...              "display_name": "My Model | my_provider"}]
    """

    def __init__(self):
        self._providers: Dict[str, DiscoverFn] = {}

    def register(self, provider: str, fn: DiscoverFn) -> DiscoverFn:
        self._providers[provider] = fn
        return fn

    def discover(self, provider: Optional[str] = None) -> List[ImageModel]:
        if provider:
            fn = self._providers.get(provider)
            return fn() if fn else []
        results: List[ImageModel] = []
        for name in sorted(self._providers):
            try:
                results.extend(self._providers[name]())
            except Exception as e:
                print(f"[image_providers] discovery failed for {name}: {e}")
        return results

    @property
    def providers(self) -> List[str]:
        return sorted(self._providers)


DEFAULT_REGISTRY = ProviderRegistry()
register_provider = DEFAULT_REGISTRY.register


# ---------------------------------------------------------------------------
# Discovery primitives
# ---------------------------------------------------------------------------

def _scan_hf_diffusers_cache(cache_dir: Optional[Path] = None) -> List[ImageModel]:
    """Scan the local HuggingFace cache for downloaded diffusers models.

    Detects both ``model_index.json`` (pipeline root) and ``unet/config.json``
    styles of layout so common diffusers checkpoints are surfaced.
    """
    cache_dir = cache_dir or (Path.home() / ".cache" / "huggingface" / "hub")
    if not cache_dir.exists():
        return []
    models: List[ImageModel] = []
    seen_ids = set()
    for entry in cache_dir.iterdir():
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        model_id = entry.name.replace("models--", "").replace("--", "/")
        if model_id in seen_ids:
            continue
        found = False
        snaps = entry / "snapshots"
        if snaps.exists():
            for snap in snaps.iterdir():
                if not snap.is_dir():
                    continue
                # classic diffusers pipeline
                if (snap / "model_index.json").exists():
                    found = True
                    break
                # checkpoint-style layout with a UNet
                if (snap / "unet" / "config.json").exists():
                    found = True
                    break
        if found:
            seen_ids.add(model_id)
            models.append({
                "value": model_id,
                "provider": "diffusers",
                "display_name": f"{model_id} | diffusers (HF cache)",
            })
    return models


# Static fallbacks moved out of serve.py so they are easy to extend.
_STATIC_FALLBACKS: Dict[str, List[Dict[str, str]]] = {
    "openai": [
        {"value": "gpt-image-2.5-sunburst", "display_name": "GPT-Image 2.5 Sunburst"},
        {"value": "gpt-image-2.5-flare", "display_name": "GPT-Image 2.5 Flare"},
        {"value": "gpt-image-1.5", "display_name": "GPT-Image 1.5"},
        {"value": "gpt-image-1-mini", "display_name": "GPT-Image 1 mini"},
    ],
    "gemini": [
        {"value": "gemini-3.1-flash-image", "display_name": "Gemini 3.1 Flash Image (Nano Banana 2)"},
        {"value": "gemini-3.1-flash-lite-image", "display_name": "Gemini 3.1 Flash Lite Image"},
        {"value": "gemini-3-pro-image", "display_name": "Gemini 3 Pro Image"},
        {"value": "gemini-nano-banana-2.1", "display_name": "Gemini Nano Banana 2.1"},
        {"value": "gemini-2.5-flash-image", "display_name": "Gemini 2.5 Flash Image"},
    ],
    "stability": [
        {"value": "sd3.5-large", "display_name": "Stable Diffusion 3.5 Large"},
        {"value": "sd3.5-large-turbo", "display_name": "Stable Diffusion 3.5 Large Turbo"},
        {"value": "sd3.5-medium", "display_name": "Stable Diffusion 3.5 Medium"},
        {"value": "stable-image-ultra", "display_name": "Stable Image Ultra"},
        {"value": "stable-image-core", "display_name": "Stable Image Core"},
    ],
    "fal": [
        {"value": "fal-ai/flux-pro/v1.1-ultra", "display_name": "FLUX 1.1 Pro Ultra"},
        {"value": "fal-ai/flux-pro/v1.1", "display_name": "FLUX 1.1 Pro"},
        {"value": "fal-ai/bytedance/seedream/v3/text-to-image", "display_name": "Seedream v3"},
        {"value": "fal-ai/imagen4/preview", "display_name": "Imagen 4 (preview)"},
        {"value": "fal-ai/gemini-25-flash-image", "display_name": "Gemini 2.5 Flash Image"},
    ],
    "bfl": [
        {"value": "flux-pro-1.1-ultra", "display_name": "FLUX 1.1 Pro Ultra"},
        {"value": "flux-pro-1.1", "display_name": "FLUX Pro 1.1"},
        {"value": "flux-pro", "display_name": "FLUX Pro"},
        {"value": "flux-dev", "display_name": "FLUX Dev"},
    ],
    "replicate": [
        {"value": "black-forest-labs/flux-1.1-pro", "display_name": "FLUX 1.1 Pro"},
        {"value": "black-forest-labs/flux-schnell", "display_name": "FLUX Schnell"},
        {"value": "stability-ai/stable-diffusion-3.5-large", "display_name": "SD 3.5 Large"},
    ],
    "together": [
        {"value": "black-forest-labs/FLUX.1-schnell-Free", "display_name": "FLUX.1 Schnell (free)"},
        {"value": "black-forest-labs/FLUX.1-pro", "display_name": "FLUX.1 Pro"},
    ],
    "fireworks": [
        {"value": "accounts/fireworks/models/flux-1-1-pro", "display_name": "FLUX 1.1 Pro"},
        {"value": "accounts/fireworks/models/flux-1-schnell", "display_name": "FLUX.1 Schnell"},
    ],
    "deepinfra": [
        {"value": "black-forest-labs/FLUX-1.1-pro", "display_name": "FLUX 1.1 Pro"},
        {"value": "black-forest-labs/FLUX-1-schnell", "display_name": "FLUX.1 Schnell"},
    ],
    "ollama": [
        {"value": "x/z-image-turbo", "display_name": "Z-Image Turbo (6B)"},
        {"value": "x/flux2-klein", "display_name": "FLUX.2 Klein (4B)"},
    ],
    "bagel": [
        {"value": "bagel-image-v1", "display_name": "Bagel Image v1"},
    ],
    "leonardo": [
        {"value": "leonardo-diffusion-xl", "display_name": "Leonardo Diffusion XL"},
        {"value": "leonardo-vision-xl", "display_name": "Leonardo Vision XL"},
    ],
    "ideogram": [
        {"value": "ideogram-v2", "display_name": "Ideogram v2"},
        {"value": "ideogram-v2-turbo", "display_name": "Ideogram v2 Turbo"},
    ],
    "diffusers": [
        {"value": "runwayml/stable-diffusion-v1-5", "display_name": "Stable Diffusion 1.5"},
        {"value": "stabilityai/stable-diffusion-xl-base-1.0", "display_name": "Stable Diffusion XL Base 1.0"},
        {"value": "stabilityai/sd-turbo", "display_name": "SD Turbo"},
        {"value": "stabilityai/sdxl-turbo", "display_name": "SDXL Turbo"},
        {"value": "segmind/SSD-1B", "display_name": "Segmind SSD-1B"},
        {"value": "CompVis/stable-diffusion-v1-4", "display_name": "Stable Diffusion 1.4"},
        {"value": "digiplay/majicMIX_realistic_v6", "display_name": "majicMIX realistic v6"},
        {"value": "xinsir/controlnet-union-sdxl-1.0", "display_name": "ControlNet Union SDXL 1.0"},
        {"value": "playgroundai/playground-v2.5-1024px-aesthetic", "display_name": "Playground v2.5 1024px"},
        {"value": "black-forest-labs/FLUX.1-schnell", "display_name": "FLUX.1 Schnell"},
        {"value": "black-forest-labs/FLUX.1-dev", "display_name": "FLUX.1 Dev"},
        {"value": "huggingtfaces/sdxl-unstable-diffusers-y", "display_name": "SDXL Unstable Diffusers Y"},
        {"value": "kandinsky-community/kandinsky-2", "display_name": "Kandinsky 2"},
        {"value": "deep-floyd/if-lite", "display_name": "DeepFloyd IF-lite"},
        {"value": "__local_diffusers__", "display_name": "Custom / paste HF repo ID"},
    ],
}

# Providers that may be dynamically enumerated via litellm.
_LITELLM_IMAGE_PROVIDER_ATTRS = {
    "gemini": ("gemini_models", lambda m: any(k in m.lower() for k in ["image", "nano-banana"]) and "veo" not in m.lower() and "imagen-3.0" not in m.lower()),
    "openai": ("openai_image_generation_models", lambda m: "gpt-image" in m.lower()),
    "fal": ("fal_ai_models", lambda m: "image" in m.lower() and "video" not in m.lower()),
}

# Provider API keys. A ``None`` value means the provider is local/keyless and is
# always surfaced in discovery (e.g. ollama, diffusers).
IMAGE_PROVIDER_API_KEYS = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "stability": "STABILITY_API_KEY",
    "replicate": "REPLICATE_API_TOKEN",
    "fal": "FAL_KEY",
    "together": "TOGETHER_API_KEY",
    "fireworks": "FIREWORKS_API_KEY",
    "deepinfra": "DEEPINFRA_API_KEY",
    "bfl": "BFL_API_KEY",
    "bagel": "BAGEL_API_KEY",
    "leonardo": "LEONARDO_API_KEY",
    "ideogram": "IDEOGRAM_API_KEY",
    "ollama": None,
    "diffusers": None,
}


def _provider_is_available(provider: str) -> bool:
    env_key = IMAGE_PROVIDER_API_KEYS.get(provider)
    if env_key is None:
        return True
    return bool(os.environ.get(env_key))


def _format_fallback(provider: str, model: Dict[str, str]) -> ImageModel:
    return {**model, "provider": provider, "display_name": f"{model['display_name']} | {provider}"}


def discover_litellm_provider(provider: str) -> List[ImageModel]:
    """Try litellm dynamic model discovery for providers that support it."""
    try:
        import litellm
    except Exception:
        return []
    attr_name, filter_fn = _LITELLM_IMAGE_PROVIDER_ATTRS.get(provider, (None, None))
    if not attr_name:
        return []
    models: List[ImageModel] = []
    try:
        model_set = getattr(litellm, attr_name, None) or set()
        for model_id in sorted(model_set):
            if filter_fn and not filter_fn(model_id):
                continue
            clean_id = model_id
            for prefix in (f"{provider}/", "fal_ai/"):
                if clean_id.startswith(prefix):
                    clean_id = clean_id[len(prefix):]
            models.append({
                "value": clean_id,
                "provider": provider,
                "display_name": f"{clean_id} | {provider}",
            })
    except Exception as e:
        print(f"[image_providers] litellm lookup failed for {provider}: {e}")
    return models


def discover_provider_with_fallbacks(provider: str) -> List[ImageModel]:
    """Return discovered + fallback models for one provider, plus a __custom__ slot.

    Static fallbacks are always surfaced so the UI can show every provider.
    The actual generation endpoint is responsible for reporting missing keys.
    """
    seen: set = set()
    models: List[ImageModel] = []

    # 1. litellm dynamic models (only when an API key / local server is present)
    if _provider_is_available(provider):
        for m in discover_litellm_provider(provider):
            key = (m["value"], m["provider"])
            if key not in seen:
                seen.add(key)
                models.append(m)

    # 2. static fallbacks (always shown so users can select any provider)
    for m in _STATIC_FALLBACKS.get(provider, []):
        fm = _format_fallback(provider, m)
        key = (fm["value"], fm["provider"])
        if key not in seen:
            seen.add(key)
            models.append(fm)

    # 3. custom model slot so users can type any model id
    models.append({
        "value": "__custom__",
        "provider": provider,
        "display_name": f"Custom {provider} model",
    })
    return models


def discover_ollama(base_url: str = "http://localhost:11434") -> List[ImageModel]:
    """Discover image-capable models from a local Ollama server."""
    try:
        import urllib.request
        import urllib.error
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[image_providers] ollama discovery failed: {e}")
        return []

    models: List[ImageModel] = []
    for m in data.get("models", []):
        name = m.get("name", m.get("model"))
        if not name:
            continue
        # Heuristic: many image models include "vision", "image", "llava",
        # "bakllava", "moondream", etc. in their name.  We surface them all and
        # let the UI / generation endpoint decide if they really work.
        models.append({
            "value": name,
            "provider": "ollama",
            "display_name": f"{name} | ollama",
        })
    return models


def discover_diffusers() -> List[ImageModel]:
    """Local HuggingFace diffusers cache + curated presets + custom slot."""
    seen: set = set()
    models: List[ImageModel] = []

    # Cached models
    for m in _scan_hf_diffusers_cache():
        key = (m["value"], m["provider"])
        if key not in seen:
            seen.add(key)
            models.append(m)

    # Curated presets
    for m in _STATIC_FALLBACKS.get("diffusers", []):
        fm = _format_fallback("diffusers", m)
        key = (fm["value"], fm["provider"])
        if key not in seen:
            seen.add(key)
            models.append(fm)

    return models


# ---------------------------------------------------------------------------
# Default registration
# ---------------------------------------------------------------------------

for _provider_name in IMAGE_PROVIDER_API_KEYS:
    if _provider_name == "ollama":
        DEFAULT_REGISTRY.register(_provider_name, discover_ollama)
    elif _provider_name == "diffusers":
        DEFAULT_REGISTRY.register(_provider_name, discover_diffusers)
    else:
        # Use a closure so the provider name is captured correctly.
        DEFAULT_REGISTRY.register(
            _provider_name,
            (lambda p: lambda: discover_provider_with_fallbacks(p))(_provider_name),
        )


def discover_all() -> List[ImageModel]:
    """Run all registered discovery functions and deduplicate."""
    seen: set = set()
    unique: List[ImageModel] = []
    for m in DEFAULT_REGISTRY.discover():
        key = (m.get("value"), m.get("provider"))
        if key not in seen:
            seen.add(key)
            unique.append(m)
    return unique
