import os
import base64
import io
import math
import re
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import PIL
from PIL import Image

from litellm import image_generation
import requests
from urllib.request import urlopen


def _pixelrouter_download(url):
    """Download a result image from a signed HTTPS URL without credentials."""
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS image")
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


def _generate_image_pixelrouter(prompt, model, width, height, api_key):
    """Render a single text-to-image result through Pixel Router."""
    api = "https://pixelrouter.ai/v1"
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
            api + "/generations",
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
                raise ValueError("Unexpected Pixel Router job response")
            if job["status"] == "completed":
                if (
                    job["type"] != "image"
                    or model not in ("auto", job["model"])
                    or not 0 <= job["cost_usd"] <= cap
                ):
                    raise ValueError("Unexpected completed Pixel Router job")
                return _pixelrouter_download(job["output"])
            if job["status"] not in ("pending", "unknown"):
                raise ValueError(f"Pixel Router job failed with status {job['status']}")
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
                api + "/generations/" + job_id,
                headers=headers,
                timeout=min(60, remaining),
                allow_redirects=False,
            )
    except Exception:
        raise RuntimeError(
            f"Check Pixel Router job {job_id}, request {token} before retrying"
        ) from None


def generate_image_diffusers(
    prompt: str,
    model: str = "runwayml/stable-diffusion-v1-5",
    device: str = "cpu",
    height: int = 512,
    width: int = 512,
):
    """Generate an image using the Stable Diffusion API with memory optimization."""
    import torch
    import gc
    import os
    from diffusers import DiffusionPipeline, StableDiffusionPipeline

    try:
        torch_dtype = torch.float16 if device != "cpu" and torch.cuda.is_available() else torch.float32
        
        if os.path.isdir(model):
            print(f"🌋 Loading fine-tuned Diffusers model from local path: {model}", flush=True)
            
            checkpoint_path = os.path.join(model, 'model_final.pt')
            if os.path.exists(checkpoint_path):
                print(f"🌋 Found model_final.pt at {checkpoint_path}.")
                
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

                cfg = checkpoint.get('config')
                has_image_size = (isinstance(cfg, dict) and 'image_size' in cfg) or hasattr(cfg, 'image_size')
                if 'config' in checkpoint and has_image_size:
                    print(f"🌋 Detected custom SimpleUNet model, using custom generation")
                    from npcpy.ft.diff import generate_image as custom_generate_image
                    
                    image = custom_generate_image(
                        model_path=checkpoint_path,
                        prompt=prompt,
                        num_samples=1,
                        image_size=height
                    )
                    return image
                
                else:
                    print(f"🌋 Detected Stable Diffusion UNet checkpoint")
                    base_model_id = "runwayml/stable-diffusion-v1-5"
                    print(f"🌋 Loading base pipeline: {base_model_id}")
                    pipe = StableDiffusionPipeline.from_pretrained(
                        base_model_id,
                        torch_dtype=torch_dtype,
                        use_safetensors=True,
                        variant="fp16" if torch_dtype == torch.float16 else None,
                    )
                    
                    print(f"🌋 Loading custom UNet weights from {checkpoint_path}")
                    
                    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                        unet_state_dict = checkpoint['model_state_dict']
                        print(f"🌋 Extracted model_state_dict from checkpoint")
                    else:
                        unet_state_dict = checkpoint
                        print(f"🌋 Using checkpoint directly as state_dict")
                    
                    pipe.unet.load_state_dict(unet_state_dict)
                    pipe = pipe.to(device)
                    print(f"🌋 Successfully loaded fine-tuned UNet weights")
                    
            else:
                raise OSError(f"Error: Fine-tuned model directory {model} does not contain 'model_final.pt'")

        else:
            print(f"🌋 Loading standard Diffusers model: {model}", flush=True)
            if 'Qwen' in model:
                pipe = DiffusionPipeline.from_pretrained(
                    model,
                    torch_dtype=torch_dtype,
                    use_safetensors=True,
                    variant="fp16" if torch_dtype == torch.float16 else None,
                )
            else:
                pipe = DiffusionPipeline.from_pretrained(
                    model,
                    torch_dtype=torch_dtype,
                    use_safetensors=True,
                    variant="fp16" if torch_dtype == torch.float16 else None,
                )
        
        if hasattr(pipe, 'enable_attention_slicing'):
            pipe.enable_attention_slicing()
        
        if hasattr(pipe, 'enable_model_cpu_offload') and device != "cpu":
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(device)
        
        if hasattr(pipe, 'enable_xformers_memory_efficient_attention'):
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        
        print(f"🌋 Running diffusion inference (20 steps, {width}x{height}, device={device})...", flush=True)
        with torch.inference_mode():
            result = pipe(prompt, height=height, width=width, num_inference_steps=20)
            image = result.images[0]
        
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return image
        
    except Exception as e:
        if 'pipe' in locals():
            del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        if "out of memory" in str(e).lower() or "killed" in str(e).lower():
            print(f"Memory error during image generation: {e}")
            print("Suggestions:")
            print("1. Try using a smaller model like 'CompVis/stable-diffusion-v1-4'")
            print("2. Reduce image dimensions (e.g., height=256, width=256)")
            print("3. Use a cloud service for image generation")
            raise MemoryError(f"Insufficient memory for image generation with model {model}. Try a smaller model or reduce image size.")
        else:
            raise e

def openai_image_gen(
    prompt: str,
    model: str = "gpt-image-2.5-sunburst",
    attachments: Union[List[Union[str, bytes, Image.Image]], None] = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    n_images: int = 1,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
):
    """Generate or edit an image using the OpenAI API.

    Dimensions are optional. When neither ``height`` nor ``width`` is given we
    send ``size="auto"`` and let OpenAI pick. Do NOT default to 1024x1024:
    some models (e.g. ``gpt-image-2.5-flare``) reject that exact size with a
    misleading HTTP 403 "does not have access to model" error.
    """
    from openai import OpenAI

    client_kwargs = {}
    if api_key:
        client_kwargs["api_key"] = api_key
    if api_url:
        client_kwargs["base_url"] = api_url
    client = OpenAI(**client_kwargs)

    if height is None and width is None:
        size_str = "auto"
    else:
        size_str = f"{width or 1024}x{height or 1024}"

    if attachments:
        processed_images = []
        files_to_close = []
        for attachment in attachments:
            if isinstance(attachment, str):
                file_handle = open(attachment, "rb")
                processed_images.append(file_handle)
                files_to_close.append(file_handle)
            elif isinstance(attachment, bytes):
                img_byte_arr = io.BytesIO(attachment)
                img_byte_arr.name = 'image.png'
                processed_images.append(img_byte_arr)
            elif isinstance(attachment, Image.Image):
                img_byte_arr = io.BytesIO()
                attachment.save(img_byte_arr, format='PNG')
                img_byte_arr.seek(0)
                img_byte_arr.name = 'image.png'
                processed_images.append(img_byte_arr)
        
        try:
            # One file stays a single upload. Two or more are the array images.edit accepts.
            image = processed_images if len(processed_images) > 1 else processed_images[0]
            result = client.images.edit(
                model=model,
                image=image,
                prompt=prompt,
                n=n_images,
                size=size_str,
            )
        finally:
            for f in files_to_close:
                f.close()
    else:
        result = client.images.generate(
            model=model,
            prompt=prompt,
            n=n_images,
            size=size_str,
        )

    collected_images = []
    for item_data in result.data:
        b64 = getattr(item_data, 'b64_json', None)
        url = getattr(item_data, 'url', None)
        if b64:
            image_bytes = base64.b64decode(b64)
            image = Image.open(io.BytesIO(image_bytes))
        elif url:
            response = requests.get(url)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content))
        else:
            raise ValueError(
                f"OpenAI image response had neither b64_json nor url for model={model}: {item_data!r}"
            )
        collected_images.append(image)

    return collected_images

def gemini_image_gen(
    prompt: str,
    model: str = "gemini-2.5-flash",
    attachments: Union[List[Union[str, bytes, Image.Image]], None] = None,
    n_images: int = 1,
    api_key: Optional[str] = None,
):
    """Generate or edit images using Google's Gemini API."""
    from google import genai
    from google.genai import types
    from io import BytesIO
    import requests

    if api_key is None:
        api_key = os.environ.get('GEMINI_API_KEY')
    
    client = genai.Client(api_key=api_key)
    collected_images = []

    # An empty list is "no reference images", same as None. Only a non-empty
    # list is an edit. Imagen models cannot take the generate_content path.
    if attachments:
        processed_contents = [prompt]
        
        for attachment in attachments:
            if isinstance(attachment, str):
                if attachment.startswith(('http://', 'https://')):
                    image_bytes = requests.get(attachment).content
                    mime_type = 'image/jpeg'
                    processed_contents.append(
                        types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=mime_type
                        )
                    )
                else:
                    with open(attachment, 'rb') as f:
                        image_bytes = f.read()
                    
                    if attachment.lower().endswith('.png'):
                        mime_type = 'image/png'
                    elif attachment.lower().endswith('.jpg') or attachment.lower().endswith('.jpeg'):
                        mime_type = 'image/jpeg'
                    elif attachment.lower().endswith('.webp'):
                        mime_type = 'image/webp'
                    else:
                        mime_type = 'image/jpeg'
                    
                    processed_contents.append(
                        types.Part.from_bytes(
                            data=image_bytes,
                            mime_type=mime_type
                        )
                    )
            elif isinstance(attachment, bytes):
                processed_contents.append(
                    types.Part.from_bytes(
                        data=attachment,
                        mime_type='image/jpeg'
                    )
                )
            elif isinstance(attachment, Image.Image):
                img_byte_arr = BytesIO()
                attachment.save(img_byte_arr, format='PNG')
                img_byte_arr.seek(0)
                processed_contents.append(
                    types.Part.from_bytes(
                        data=img_byte_arr.getvalue(),
                        mime_type='image/png'
                    )
                )
        
        for _ in range(n_images):
            response = client.models.generate_content(
                model=model,
                contents=processed_contents,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE", "TEXT"],
                ),
            )

            if hasattr(response, 'candidates') and response.candidates:
                for candidate in response.candidates:
                    if candidate.content and candidate.content.parts:
                        for part in candidate.content.parts:
                            if hasattr(part, 'inline_data') and part.inline_data:
                                image_data = part.inline_data.data
                                collected_images.append(Image.open(BytesIO(image_data)))

            if not collected_images and hasattr(response, 'text'):
                print(f"Gemini response text: {response.text}")

        return collected_images
    else:
        if 'imagen' in model:
            response = client.models.generate_images(
                model=model,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=n_images,
                )
            )
            for generated_image in response.generated_images:
                collected_images.append(Image.open(BytesIO(generated_image.image.image_bytes)))
            return collected_images

        elif (
            'flash-image' in model
            or 'image-preview' in model
            or '2.5-flash' in model
            or 'nano-banana' in model
            or 'pro-image' in model
            or 'image-generation' in model
        ):
            for _ in range(n_images):
                response = client.models.generate_content(
                    model=model,
                    contents=[prompt],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE", "TEXT"],
                    ),
                )

                if hasattr(response, 'candidates') and response.candidates:
                    for candidate in response.candidates:
                        if candidate.content and candidate.content.parts:
                            for part in candidate.content.parts:
                                if hasattr(part, 'inline_data') and part.inline_data:
                                    image_data = part.inline_data.data
                                    collected_images.append(Image.open(BytesIO(image_data)))
            
                if not collected_images and hasattr(response, 'text'):
                    print(f"Gemini response text: {response.text}")
            
            return collected_images
        
        else:
            raise ValueError(f"Unsupported Gemini image model or API usage for new generation: '{model}'")

def generate_image(
    prompt: str,
    model: str ,
    provider: str ,
    height: Optional[int] = None,
    width: Optional[int] = None,
    n_images: int = 1,
    api_key: Optional[str] = None,
    api_url: Optional[str] = None,
    attachments: Union[List[Union[str, bytes, Image.Image]], None] = None,
    save_path: Optional[str] = None,
    custom_model_path: Optional[str] = None,
    
):
    """
    Unified function to generate or edit images using various providers.
    
    Args:
        prompt (str): The prompt for generating/editing the image.
        model (str): The model to use.
        provider (str): The provider to use ('openai', 'diffusers', 'gemini', 'pixelrouter', 'haryai').
        height (int): The height of the output image. None lets the provider pick.
        width (int): The width of the output image. None lets the provider pick.
        n_images (int): Number of images to generate.
        api_key (str): API key for the provider.
        api_url (str): API URL for the provider.
        attachments (list): List of images for editing. Can be file paths, bytes, or PIL Images.
        save_path (str): Path to save the generated image.
        custom_model_path (str): Path to a locally fine-tuned Diffusers model.
        
    Returns:
        List[PIL.Image.Image]: A list of generated PIL Image objects.
    """
    from urllib.request import urlopen
    import os

    if model is None and custom_model_path is None:
        if provider == "openai":
            model = "gpt-image-2.5-sunburst"
        elif provider == "diffusers":
            model = "runwayml/stable-diffusion-v1-5"
        elif provider == "gemini":
            model = "gemini-3.1-flash-image"
        elif provider == "haryai":
            model = "gpt-image-2.6-flare"

    if provider == "haryai":
        api_url = api_url or os.environ.get("HARYAI_API_URL") or "https://api.haryai.com/v1"
        api_key = api_key or os.environ.get("HARYAI_API_KEY")
        if not api_key:
            raise ValueError("HaryAI requires HARYAI_API_KEY or an explicit api_key.")
        provider = "openai"
    
    all_generated_pil_images = []

    if provider == "pixelrouter":
        if attachments or n_images != 1 or api_url or custom_model_path:
            raise ValueError("Pixel Router supports a single text-to-image request at its hosted endpoint")
        all_generated_pil_images.append(_generate_image_pixelrouter(prompt, model or "auto", width, height, api_key))
    elif provider == "diffusers":
        if attachments:
            raise ValueError("Image editing not supported with diffusers provider")

        if custom_model_path and os.path.isdir(custom_model_path):
            print(f"🌋 Using custom Diffusers model from path: {custom_model_path}", flush=True)
            model_to_use = custom_model_path
        else:
            model_to_use = model
            print(f"🌋 Using standard Diffusers model: {model_to_use}", flush=True)

        for _ in range(n_images):
            try:
                image = generate_image_diffusers(
                    prompt=prompt, 
                    model=model_to_use,
                    height=height or 1024,
                    width=width or 1024,
                )
                all_generated_pil_images.append(image)
            except MemoryError as e:
                raise e
            except Exception as e:
                raise e

    elif provider == "openai":
        images = openai_image_gen(
            prompt=prompt,
            model=model,
            attachments=attachments,
            height=height,
            width=width,
            n_images=n_images,
            api_key=api_key,
            api_url=api_url,
        )
        all_generated_pil_images.extend(images)

    elif provider == "gemini":
        images = gemini_image_gen(
            prompt=prompt,
            model=model,
            attachments=attachments,
            n_images=n_images,
            api_key=api_key
        )
        all_generated_pil_images.extend(images)

    else:
        valid_sizes = ["256x256", "512x512", "1024x1024", "1024x1792", "1792x1024"]
        size = f"{width or 1024}x{height or 1024}"
        
        # [] is not an edit. LiteLLM image generation has no attachment argument,
        # and treating an empty list as an edit rejects a plain generation call.
        if attachments:
            raise ValueError("Image editing not supported with litellm provider")
        
        litellm_model_string = f"{provider}/{model}" if provider and model else model
        
        image_response = image_generation(
            prompt=prompt,
            model=litellm_model_string,
            n=n_images,
            size=size,
            api_key=api_key,
            api_base=api_url,
        )
        for item_data in image_response.data:
            if hasattr(item_data, 'url') and item_data.url:
                with urlopen(item_data.url) as response:
                    all_generated_pil_images.append(Image.open(response))
            elif hasattr(item_data, 'b64_json') and item_data.b64_json:
                image_bytes = base64.b64decode(item_data.b64_json)
                all_generated_pil_images.append(Image.open(io.BytesIO(image_bytes)))
            else:
                print(f"Warning: litellm ImageResponse item has no URL or b64_json: {item_data}")

    if save_path:
        for i, img_item in enumerate(all_generated_pil_images):
            temp_save_path = f"{os.path.splitext(save_path)[0]}_{i}{os.path.splitext(save_path)[1]}"
            if isinstance(img_item, Image.Image):
                img_item.save(temp_save_path)
            else:
                print(f"Warning: Attempting to save non-PIL image item: {type(img_item)}. Skipping save for this item.")

    return all_generated_pil_images

def edit_image(
    prompt: str,
    image_path: str,
    provider: str = "openai",
    model: str = None,
    height: Optional[int] = None,
    width: Optional[int] = None,
    save_path: Optional[str] = None,
    api_key: Optional[str] = None,
):
    """
    Convenience function to edit an existing image.
    
    Args:
        prompt (str): The editing instructions.
        image_path (str): Path to the image to edit.
        provider (str): The provider to use for editing.
        model (str): The model to use.
        height (int): The height of the output image.
        width (int): The width of the output image.
        save_path (str): Path to save the edited image.
        api_key (str): API key for the provider.
        
    Returns:
        PIL.Image: The edited image.
    """
    if model is None:
        if provider == "openai":
            model = "gpt-image-2.5-sunburst"
        elif provider == "gemini":
            model = "gemini-3.1-flash-image"
    
    image = generate_image(
        prompt=prompt,
        provider=provider,
        model=model,
        attachments=[image_path],
        height=height,
        width=width,
        save_path=save_path,
        api_key=api_key
    )
    
    return image


# ---------------------------------------------------------------------------
# Public data shape
# ---------------------------------------------------------------------------

ImageModel = Dict[str, str]
DiscoverFn = Callable[[], List[ImageModel]]


class ProviderRegistry:
    """Registry of provider discovery functions.

    Examples
    --------
    >>> from npcpy.gen.image_gen import register_provider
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
                print(f"[image_gen] discovery failed for {name}: {e}")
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
# always surfaced in discovery (e.g. diffusers).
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
        print(f"[image_gen] litellm lookup failed for {provider}: {e}")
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
    if _provider_name == "diffusers":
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


discover_image_models = discover_all
