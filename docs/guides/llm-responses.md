# Working with LLM Responses

The `get_llm_response` function is the primary interface for calling language models in npcpy. It supports multiple providers, streaming, structured output, conversation history, and image attachments. This guide covers the function's capabilities and the shape of the data it returns.

## Basic Usage

At minimum, provide a prompt, model, and provider.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response(
    "Who was the Celtic messenger god?",
    model='qwen3:4b',
    provider='ollama'
)
print(response['response'])
```

```
The Celtic messenger god is often associated with the figure of Lugh,
a deity of many skills who served as a messenger and champion among
the Tuatha De Danann in Irish mythology.
```

## The Response Dict

Every call to `get_llm_response` returns a dict with a consistent structure:

```python
{
    'response': str | None,       # The text reply, or None if tools were called
    'raw_response': object,       # The unprocessed provider response
    'messages': list,             # Full conversation history with the new exchange appended
    'tool_calls': list,           # Tool calls the LLM made (empty if none)
    'tool_results': list,         # Results from executing tools (empty if none)
}
```

The `messages` list is particularly useful for multi-turn conversations, as it includes the system message, all user prompts, and all assistant replies.

## Streaming Responses

Set `stream=True` to get a generator instead of a complete string in `response['response']`. Use `print_and_process_stream` to consume it.

```python
from npcpy.npc_sysenv import print_and_process_stream
from npcpy.llm_funcs import get_llm_response

response = get_llm_response(
    "When did the United States government begin sending advisors to Vietnam?",
    model='qwen3:latest',
    provider='ollama',
    stream=True
)

# response['response'] is a generator here -- print_and_process_stream
# iterates it, prints tokens as they arrive, and returns the full text
full_response = print_and_process_stream(
    response['response'], 'qwen3:latest', 'ollama'
)
```

When streaming, the `messages` list in the response does not include the assistant reply automatically. You must append the completed text yourself if you want to continue the conversation.

## Structured Output with format='json'

Request JSON output by setting `format='json'`. npcpy parses the string into a Python dict for you.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response(
    "What is the sentiment of the American people towards the repeal of "
    "Roe v Wade? Return a JSON object with `sentiment` as the key and "
    "a float value from -1 to 1 as the value.",
    model='deepseek-chat',
    provider='deepseek',
    format='json'
)
print(response['response'])
```

```
{'sentiment': -0.7}
```

This works with local models too:

```python
response = get_llm_response(
    "List the three largest cities in Colombia as a JSON array of objects "
    "with 'name' and 'population' keys.",
    model='llama3.2',
    provider='ollama',
    format='json'
)
print(response['response'])
```

```
[
    {"name": "Bogota", "population": 7181469},
    {"name": "Medellin", "population": 2569007},
    {"name": "Cali", "population": 2227642}
]
```

## Message History

Pass a `messages` list to continue a conversation. The function appends the new user prompt and assistant reply, then returns the updated list in the response.

```python
from npcpy.llm_funcs import get_llm_response

messages = [{'role': 'system', 'content': 'You are a terse historian.'}]

# First turn
response = get_llm_response(
    "When was the Battle of Boyaca?",
    model='llama3.2',
    provider='ollama',
    messages=messages
)
print(response['response'])
# "August 7, 1819."

# Continue the conversation using the returned messages
messages = response['messages']

response = get_llm_response(
    "Who commanded the republican forces?",
    model='llama3.2',
    provider='ollama',
    messages=messages
)
print(response['response'])
# "Simon Bolivar."
```

Each call builds on the prior context. The `messages` list follows the standard format with `role` and `content` keys.

## Attachments and Images

Pass image paths via the `images` parameter. Models with vision capabilities (like `llava:7b`) will process them.

```python
from npcpy.llm_funcs import get_llm_response

messages = [{'role': 'system', 'content': 'You are an annoyed assistant.'}]

response = get_llm_response(
    "What is in this image?",
    model='llava:7b',
    provider='ollama',
    images=['./screenshot.png'],
    messages=messages
)
print(response['response'])
```

The `attachments` parameter handles mixed file types -- images, PDFs, and CSVs. npcpy automatically detects the file type and processes it appropriately:

```python
response = get_llm_response(
    "Summarize this document and describe the chart.",
    model='gemini-2.0-flash',
    provider='gemini',
    attachments=['./report.pdf', './chart.png']
)
```

## AirLLM Provider

npcpy supports AirLLM for running large models with limited memory through layer-by-layer inference.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response(
    "Explain quantum entanglement in simple terms.",
    model='Qwen/Qwen2.5-7B-Instruct',
    provider='airllm'
)
print(response['response'])
```

AirLLM loads and processes model layers sequentially, allowing you to run models that would not fit entirely in memory. The trade-off is slower inference compared to fully-loaded models.

## Provider Summary

`get_llm_response` routes to the appropriate backend based on the `provider` parameter:

| Provider | Example Model | Notes |
|----------|--------------|-------|
| `aiapi-network` | `deepseek-v4.1-flash` | [AI API (aiapi.network)](https://docs.aiapi.network/quickstart) prepaid OpenAI-compatible API for models from several labs under plain IDs (`GET https://api.aiapi.network/v1/models` with your key lists them); requires `AI_API_KEY`, optional `AIAPI_NETWORK_API_URL` override |
| `aigrow` | `claude-haiku-5.5` | [AIGROW](https://aigrow.gg/ai-api) prepaid OpenAI-compatible API for Claude, GPT, Gemini, Grok, Qwen and Kimi models under plain IDs (`GET https://aigrow.gg/v1/models`); requires `AIGROW_API_KEY`, optional `AIGROW_API_URL` override |
| `airllm` | `Qwen/Qwen2.5-7B-Instruct` | Layer-by-layer local inference |
| `airub` | `claude-sonnet-5-5` | [airub](https://airub.ru) OpenAI-compatible API gateway for GPT, Claude, Gemini, Grok and other models under plain IDs (`GET https://api.airub.ru/v1/models` with your key); requires `AIRUB_API_KEY`, optional `AIRUB_API_URL` override |
| `anthropic` | `claude-sonnet-4` | Requires `ANTHROPIC_API_KEY` |
| `anubisrouter` | `deepseek/deepseek-v4.1-flash` | [Anubis Router](https://anubisrouter.com/docs) OpenAI-compatible gateway for Claude, GPT, Gemini, Grok, DeepSeek and other models under `vendor/model` IDs, including uncensored open-weight variants (`GET https://api.anubisrouter.com/v1/models` lists them, with your key); requires `ANUBIS_ROUTER_API_KEY`, optional `ANUBIS_ROUTER_API_URL` override |
| `api-route` (alias `api_route`) | `gpt-6.1-sol` | [API Route](https://api-route.com) OpenAI-compatible gateway; requires `API_ROUTE_API_KEY`, optional `API_ROUTE_API_URL` override |
| `atlara` | `DeepSeek-V4.1-Flash` | [Atlara](https://atlara.ai) local-first, OpenAI-compatible API for open and proprietary models (`GET https://api.atlara.ai/v1/models` lists them, with your key); requires `ATLARA_API_KEY`, optional `ATLARA_API_URL` override |
| `atlascloud` | `deepseek-ai/deepseek-v4-flash` | [Atlas Cloud](https://www.atlascloud.ai) OpenAI-compatible gateway; requires `ATLASCLOUD_API_KEY` |
| `bf16` | `bf16/auto` | [bf16.ai](https://bf16.ai/docs) OpenAI-compatible chat completions API with smart routing (`bf16/auto`, `bf16/auto:fast`, `bf16/auto:coding`, `bf16/auto:reasoning`) and open-weight models (`GET https://api.bf16.ai/v1/models`, no key needed), with Zero Data Retention on inference prompts and completions; requires `BF16_API_KEY`, optional `BF16_API_URL` override |
| `cheapaimodel` | `deepseek-v4-1-flash` | [cheapaimodel](https://cheapaimodel.ai/?utm_source=npcpy) OpenAI-compatible API for open-weight models (DeepSeek, GLM, Kimi) and Grok, billed per token from a prepaid USD balance; requires `CHEAPAIMODEL_API_KEY`, optional `CHEAPAIMODEL_API_URL` override |
| `cheaperinference` | `gpt-5.4-mini` | [Cheaper Inference](https://cheaperinference.com) OpenAI-compatible gateway; requires `CHEAPER_INFERENCE_API_KEY` |
| `cloudgpu` | `deepseek-v4.1-flash` | [CloudGPU](https://cloudgpu.app/api/docs?utm_source=github&utm_medium=referral&utm_campaign=202611_seg06_indiedev&utm_content=github_npcpy_provider) OpenAI-compatible API for open models; requires `CLOUDGPU_API_KEY`, optional `CLOUDGPU_API_URL` override |
| `flatkey` | `deepseek-v4-1-flash-1214` | [Flatkey](https://flatkey.ai/?utm_source=github&utm_medium=link&utm_campaign=own_npcpy) OpenAI-compatible API with one key for DeepSeek, GLM, Qwen, Kimi, Gemini and other models under plain IDs (`GET https://router.flatkey.ai/v1/models` with your key lists them), billed per token from prepaid credit; requires `FLATKEY_API_KEY`, optional `FLATKEY_API_URL` override |
| `fluence` | `openai/gpt-oss-120b` | [Fluence Inference](https://inference.fluence.cloud) OpenAI-compatible API for open-weight and frontier models; requires `FLUENCE_API_KEY`, optional `FLUENCE_API_URL` override |
| `deepseek` | `deepseek-chat`, `deepseek-reasoner` | Requires `DEEPSEEK_API_KEY` |
| `droprouter` | `deepseek-v4.1-flash` | [DropRouter](https://droprouter.com) prepaid OpenAI-compatible API for models from several labs, using plain IDs from the public list (`GET https://droprouter.com/v1/models`); requires `DROPROUTER_API_KEY`, optional `DROPROUTER_API_URL` override |
| `gemini` | `gemini-2.0-flash` | Requires `GEMINI_API_KEY` |
| `haryai` | `deepseek-flash` | [HaryAI](https://haryai.com/en/docs/api) prepaid OpenAI-compatible gateway for DeepSeek, Claude, GPT, Kimi and MiniMax models under plain IDs (`GET https://api.haryai.com/v1/models` with your key); also a `gen_image` provider; requires `HARYAI_API_KEY`, optional `HARYAI_API_URL` override |
| `hopscotch` | `z-ai/glm-5.3` | [Hopscotch](https://docs.hopscotchlabs.ai/integrations/overview) OpenAI-compatible LLM router for 500+ models under pinned `provider/model` IDs (`GET https://api.hopscotchlabs.ai/v1/models` with your key); chat models, embeddings not wired up here; requires `HOPSCOTCH_API_KEY`, optional `HOPSCOTCH_API_URL` override |
| `impactrelay` | `gpt-6.1-sol` | [Impact Relay](https://impact-relay.com) prepaid OpenAI-compatible gateway for GPT, Claude, Gemini and Grok models under plain model IDs such as `claude-sonnet-5-5` or `gemini-3.8-flash`; requires `IMPACTRELAY_API_KEY`, optional `IMPACTRELAY_API_URL` override |
| `infer` | `infer/gpt-6.2-sol:low-cost` | [Infer](https://infer.flow7.org) prepaid OpenAI-compatible API for GPT, Claude, Gemini and Grok models; the model ID suffix picks a discounted route (`:low-cost`, `:balanced`, `:stable`) or the lab's own API (`:official`), for example `infer/claude-opus-5-5:low-cost`; requires `INFER_API_KEY`, optional `INFER_API_URL` override |
| `kunavo` | `claude-haiku-4-5` | [Kunavo](https://kunavo.com/docs) chat completions use `KUNAVO_API_KEY` and an optional `KUNAVO_API_URL` override. Select a full chat model ID from `GET /v1/models`. |
| `llamacpp` | path to GGUF file | Direct llama.cpp binding |
| `lmstudio` | local model name | OpenAI-compatible on port 1234 |
| `lora` | path to adapter | LoRA fine-tuned adapters |
| `llmtr` | `qwen/qwen3.8-flash` | [LLMTR](https://llmtr.com) prepaid OpenAI-compatible gateway using `vendor/model` IDs (`GET https://llmtr.com/v1/models`); requires `LLMTR_API_KEY`, optional `LLMTR_API_URL` override |
| `morse` | `deepseek/deepseek-v4.1-flash` | [Morse](https://trymorse.ai/inference) private OpenAI-compatible API for open-weight models (DeepSeek, GLM, Qwen, Kimi, Gemma) with zero data retention, using `vendor/model` IDs (`GET https://inference.trymorse.ai/v1/models`, no key needed); requires `MORSE_API_KEY`, optional `MORSE_API_URL` override |
| `nodecode` | `nodecode-cyber-v1` | [Nodecode](https://nodecode.ai/docs/cyber) OpenAI-compatible API for Cyber v1 (1M context, tools, vision, reasoning, memory-only zero data retention; `GET https://api.nodecode.ai/v1/models`, no key needed); requires `NODECODE_API_KEY` (`sk-nc-` prefix), optional `NODECODE_API_URL` override |
| `obscurify` | `deepseek/deepseek-v4-flash` | [Obscurify.ai](https://obscurify.ai/?utm_source=npcpy) privacy-focused OpenAI-compatible API, 200+ models; requires `OBSCURIFY_API_KEY`, optional `OBSCURIFY_API_URL` override |
| `ollama` | `llama3.2`, `gemma3:4b` | Local models, default provider |
| `onomeo` | `deepseek-v4.1-flash` | [onomeo](https://onomeo.com) OpenAI-compatible API for Claude, GPT, DeepSeek and free models under plain IDs (`GET https://onomeo.com/v1/models` with a key); requires `ONOMEO_API_KEY`, optional `ONOMEO_API_URL` override |
| `openai` | `gpt-4o`, `gpt-4o-mini` | Requires `OPENAI_API_KEY` |
| `openai` | `orcarouter/auto` | [OrcaRouter](https://www.orcarouter.ai) gateway: set `api_url` to `https://api.orcarouter.ai/v1` with a `sk-orca-` key |
| `opendesign` | `deepseek-v4.1-flash` | [OpenDesign Router](https://router.open-design.ai/?utm_source=affiliate&utm_medium=creator&utm_campaign=affiliate_evergreen&utm_content=aff_146&ref=4b178953a6524b95ac151ccc205414e8) (partner link) unified OpenAI-compatible gateway for 100+ text, coding, and multimodal models (`deepseek-v4.1-flash`, `claude-sonnet-5.5`, `gpt-6.2`, `gemini-3.8-flash`); requires `OPENDESIGN_API_KEY`, optional `OPENDESIGN_API_URL` override |
| `opper` | `claude-sonnet-4-6` | [Opper](https://opper.ai) EU-hosted OpenAI-compatible gateway; requires `OPPER_API_KEY`, optional `OPPER_API_URL` override |
| `quicksilverpro` | `deepseek-v4.1-flash-1214` | [QuickSilver Pro](https://quicksilverpro.io/docs/?utm_source=npcpy) prepaid OpenAI-compatible API for DeepSeek, Qwen, Kimi, GLM, GPT, Gemini and other models under plain IDs (`GET https://api.quicksilverpro.io/v1/models` lists them, with your key); requires `QUICKSILVERPRO_API_KEY`, optional `QUICKSILVERPRO_API_URL` override |
| `rapid-mlx` | `mlx-community/Qwen3.5-4B-MLX-4bit` | [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX) local server on Apple Silicon, OpenAI-compatible on port 8000 (`rapid-mlx serve <model> --port 8000`); its models are detected from `/v1/models` |
| `requesty` | `openai/gpt-4o-mini` | [Requesty](https://www.requesty.ai/models) OpenAI-compatible router in front of first-party providers, using `vendor/model` IDs; requires `REQUESTY_API_KEY`, optional `REQUESTY_API_URL` override (for example `https://router.eu.requesty.ai/v1` for the EU endpoint) |
| `runcrate` | `deepseek-ai/DeepSeek-V4.1-Flash` | [Runcrate](https://www.runcrate.ai/?utm_source=npcpy&utm_medium=directory&utm_campaign=gpu_pricing) OpenAI-compatible API for open models; requires `RUNCRATE_API_KEY`, optional `RUNCRATE_API_URL` override |
| `scrokroad` | `deepseek-v4.1-flash-uncensored` | [Scrokroad](https://scrokroad.com/docs) OpenAI-compatible API for open-weight models, including uncensored variants (`GET https://api.scrokroad.com/v1/models` lists them, with your key), billed per token from prepaid USD credits; requires `SCROKROAD_API_KEY`, optional `SCROKROAD_API_URL` override |
| `sidehop` | `glm-5.3` | [Sidehop](https://sidehop.com/) OpenAI-compatible API for open and uncensored models under plain IDs (`GET https://api.sidehop.com/v1/models`, no key needed), such as `glm-5.3` or `deepseek-v4.1-flash-1214-uncensored`; requires `SIDEHOP_API_KEY`, optional `SIDEHOP_API_URL` override |
| `standardcompute` | `StandardCompute` | [Standard Compute](https://standardcompute.com/?utm_source=npcpy) OpenAI-compatible gateway; the `StandardCompute` model routes each request to the cheapest enabled model that can handle it, with automatic fallback, or pin an ID from `GET https://api.stdcmpt.com/v1/models`; requires `STANDARDCOMPUTE_API_KEY`, optional `STANDARDCOMPUTE_API_URL` override |
| `straitly` | `deepseek/deepseek-v4-1-flash-1017` | [Straitly](https://straitly.ai) OpenAI-compatible gateway for Claude, GPT, Gemini, Grok, DeepSeek, Qwen, GLM and Kimi models under their vendor IDs (`GET https://api.straitly.ai/v1/models` lists them); requires `STRAITLY_API_KEY`, optional `STRAITLY_API_URL` override |
| `teamorouter` | `glm-5.3` | [TeamoRouter](https://teamorouter.com) OpenAI-compatible gateway for GLM, Kimi, DeepSeek, Qwen, Claude, GPT and Gemini, using plain model IDs such as `glm-5.3` or `claude-sonnet-5-5`; requires `TEAMOROUTER_API_KEY`, optional `TEAMOROUTER_API_URL` override |
| `transformers` | HuggingFace model ID | Full HuggingFace transformers |
| `trustedrouter` | `deepseek/deepseek-v4-flash`, `trustedrouter/zdr` | [TrustedRouter](https://trustedrouter.com) privacy-focused OpenAI-compatible gateway running in hardware-attested Confidential Space TEEs with live `/v1/models` discovery, `trustedrouter/*` privacy presets, and optional `extra_body={"min_privacy": ...}` floors; requires `TRUSTEDROUTER_API_KEY`, optional `TRUSTEDROUTER_API_URL` override |
| `uberllm` | `deepseek/deepseek-v4.1-flash` | [MartLLM](https://martllm.com/models) OpenAI-compatible gateway for text models under `vendor/model` IDs; requires `UBERLLM_API_KEY`, optional `UBERLLM_API_URL` override |
| `voight` | `qwen/qwen3.8-27b` | [Voight](https://docs.voight.xyz/gateway/quickstart) prepaid OpenAI-compatible API for Qwen, GLM, Gemini, gpt-oss and other models under `vendor/model` IDs (`GET https://gateway.voight.xyz/v1/models`); requires `VOIGHT_API_KEY`, optional `VOIGHT_API_URL` override |
| `worldrouter` | `claude-opus-5-5:value-lite` | [WorldRouter](https://router.worldclaw.ai) prepaid OpenAI-compatible gateway for Claude, GPT, Gemini, DeepSeek, GLM and Kimi, using plain model IDs such as `deepseek-v4-flash`, plus route suffixes such as `claude-opus-5-5:value-lite` or `glm-5.3`; requires `WORLDROUTER_API_KEY`, optional `WORLDROUTER_API_URL` override |
| `xindu` | `gpt-6.3-astra` | Xindu OpenAI-compatible chat with authenticated `/v1/models` discovery. [Get API key](https://xindu.xyz) and set `XINDU_API_KEY`. Override the base URL with `XINDU_API_URL`. |

If no provider is specified and no NPC is given, npcpy defaults to `ollama` with `llama3.2` (or `llava:7b` if images are present).
