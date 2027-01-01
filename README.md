<p align="center">
  <a href="https://npcpy.readthedocs.io/">
  <img src="https://raw.githubusercontent.com/cagostino/npcpy/main/npcpy/npc-python.png" alt="npc-python logo" width=250></a>
</p>

# npcpy

<p align="center">
  <a href="https://github.com/NPC-Worldwide/npcpy/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
  <a href="https://pypi.org/project/npcpy/"><img src="https://img.shields.io/pypi/v/npcpy.svg" alt="PyPI"></a>
  <a href="https://npcpy.readthedocs.io/"><img src="https://img.shields.io/badge/docs-readthedocs-brightgreen.svg" alt="Docs"></a>
</p>

`npcpy` is a library that provides key primitives for research and development with multimodal language models, agentic AI, and knowledge graphs. Its flexible framework makes it easy to engineer powerful AI applications with support for local (`llama.cpp`, `LM Studio`, `ollama`, `omlx`) and cloud providers. Build multi-agent teams and simplify context engineering through the NPC Context-Agent-Tool data layer which ensures compliance through software rather than prompts.
```bash
pip install npcpy
```


## Quick Examples

### Create and use personas

```python
from npcpy import NPC

simon = NPC(
    name='Simon Bolivar',
    primary_directive='''
                      Liberate South America
                      from the Spanish Royalists.
                      ''',
    model='qwen3.5:9b',
    provider='ollama'
)
response = simon.get_llm_response("What is the most important territory to retain in the Andes?")
print(response['response'])
```
```
My friend, you speak of the highlands where our liberty is carved in stone. If we must speak of the most critical territory to hold within these mountains, it is the **Viceroyalty of Peru** and the heart of the **Republic of Gran Colombia** united. 
To lose the passes of the Andes or the cities of Lima and Quito would be to hand the crown its final stronghold in the south. The Spanish crown built its power upon the wealth and control of these highlands. If the Andes are to be truly ours, the people of the **Peruvian** and **New Grancolombian** highlands must stand as one, free from the Bourbons. 
The mountain peaks themselves are the fortress we guard. Without the full liberation of the southern Andes, our revolution is incomplete. We fight not for land's sake, but for the soul of the continent. Every square mile of the Andes that bears the name of the Republic is a step forward in our quest for eternal freedom.
*Long live the liberty of the Andes!*
```

### Direct LLM call

```python
from npcpy import get_llm_response

response = get_llm_response("Who was the celtic god that helped cuchulainn in his time of need as the forces of medb descended upon the men of ulster?", model='gemma4:31b', provider='ollama')
print(response['response'])
```
```
Cú Chulainn was primarily aided by his divine father, the god Lugh, and his foster-father, the warrior-god Fergus mac Róich, as well as the magical support of his teacher Scáthach.
```

Try out almost 200 different models from 15 different providers with OrcaRouter using our [referral link](https://www.orcarouter.ai/ref/ref_900cb60d234853be6842)!

```python
alicanto_test = get_llm_response('what does alicanto the bird show travelers in the night?', model='google/gemini-3.8-flash', provider='orcarouter')

print(alicanto_test['response'])
```
```
The legend of the **Alicanto** says that at night the bird’s feathers glow like lanterns. 
When a traveler sees that soft, phosphorescent light, it isn’t just a pretty sight – it’s a sign‑post. 
The bird **shows the way to hidden water (and sometimes to buried silver or gold)** in the Atacama Desert.
```

### Typed decisions instead of generated text

Sometimes you do not want prose back from a model. You want a label, a yes/no
probability, or a value on a rubric, fast, with a confidence your code can
threshold on. That is what the npcpy Decision Module is for. It exposes a single
flat function, get_decision_response, that works with any supported provider
and returns a typed answer with probabilities.

The local Ollama backend needs no API key and no training, so it is the quickest
way to try this:

```python
from npcpy.llm_funcs import get_decision_response

result = get_decision_response(
    prompt='Customer wrote: I was charged twice for order #4411 and want one refunded today.',
    model='tev1:0.8b',
    provider='ollama',
    question_type='choice',
    instructions='What should happen to this ticket next?',
    criteria={
        'refund': 'the customer is owed money back',
        'escalate': 'a human agent needs to take over',
        'close': 'nothing further is needed',
    },
)

print(result['response']['choice'])        # 'refund'
print(result['response']['confidence'])    # 0.82
print(result['response']['probabilities']) # {'refund': 0.82, 'escalate': 0.14, 'close': 0.04}
```

`question_type` selects the answer shape: `'choice'` picks one label from
`criteria`, `'noul'` returns a yes/no probability, and `'score'` returns a
value on an ordered scale.

```python
# yes/no: does this message contain a refund request?
result = get_decision_response(
    prompt='Customer wrote: I was charged twice, please refund the duplicate.',
    model='tev1:0.8b', provider='ollama',
    question_type='noul',
    instructions='Is the customer asking for a refund?',
)
print(result['response']['noul'])  # 0.99

# rubric: how urgent is this?
result = get_decision_response(
    prompt='Customer wrote: this is the third time I have asked. Fix it now.',
    model='tev1:0.8b', provider='ollama',
    question_type='score',
    instructions='How urgent is this request?',
    criteria=['can wait a week', 'needs attention today', 'breach of SLA'],
)
print(result['response']['score'])  # 2.1
```

You can also call the lower-level helpers in npcpy.gen.decision directly:

```python
from npcpy.gen.decision import decision_choice, decision_noul, decision_score

label = decision_choice(
    state='Customer wrote: I was charged twice, please refund the duplicate.',
    instructions='What should happen to this ticket next?',
    criteria={'refund': 'money back', 'escalate': 'needs a human', 'close': 'no action'},
    model='tev1:0.8b', provider='ollama',
)

probability = decision_noul(
    state='Customer wrote: I was charged twice.',
    instructions='Is the customer asking for a refund?',
    model='tev1:0.8b', provider='ollama',
)

score = decision_score(
    state='Customer wrote: this is the third time I have asked.',
    instructions='How urgent is this?',
    criteria=['low', 'medium', 'high'],
    model='tev1:0.8b', provider='ollama',
)
```

Hosted decision models take the same model / provider / api_key arguments:

```python
from npcpy.llm_funcs import get_decision_response

result = get_decision_response(
    prompt='Customer wrote: I was charged twice for order #4411.',
    model='gemini-decision-1',
    provider='gemini',
    api_key='...',
    question_type='choice',
    instructions='Which team should handle this?',
    criteria={'billing': 'payments and refunds', 'support': 'product questions'},
)
print(result['response']['choice'])
```

| provider | example model |
| --- | --- |
| `openai` | `gpt-6-luna` |
| `gemini` | `gemini-decision-1` |
| `perplexity` | `pplx-decider-v1-27b` |
| `typesafe` | `jev-1.14.0` |
| `cloudflare` | `clef`, `clef-flash`, `clef-omni` |
| `openrouter` | `openai/gpt-6-luna-decisions` |
| `databricks` | `databricks-openjev-qwen35-4b` |
| `fireworks_ai` | `accounts/fireworks/routers/rune` |
| `azure_ai` | `<your-deployment>` with base model `Microsoft-Decision-1` |
| `ollama` | `tev1:0.8b`, `clef-flash` |

To point at a self-hosted LiteLLM proxy, pass `api_url`:

```python
result = get_decision_response(
    prompt='...', model='jev', provider='litellm_proxy',
    api_url='https://litellm.example.com', api_key='sk-...',
    question_type='noul', instructions='Is this a refund request?',
)
```

Every provider returns the same shape: `{choice, noul, score, confidence,
probabilities}`, so downstream code does not branch on provider. See the
[System One Decisions guide](docs/guides/system-one.md) for the full reference.

### Agent with tools
The `Agent` class in `npcpy` comes with a set of default tools (sh, python, edit_file, web_search, etc.)


```python
from npcpy import Agent
agent = Agent(name='File Operator', model='qwen3.5:2b', provider='ollama')
print(agent.run("Find all Python files over 500 lines in this repo and list them"))
```
```
The following Python files contain more than 500 lines:
 - `./npcpy/npc_sysenv.py` (1486 lines)
 - `./npcpy/memory/knowledge_graph.py` (1449 lines)
 - `./npcpy/memory/kg_population.py` (618 lines)
...
```

### ToolAgent 

Attach custom tools to a `ToolAgent`. 
Here is an example which lets an agent generate images, fine-tune diffusion models, and then use the fine-tuned models for generation.

```python
from npcpy import ToolAgent, gen_image
from npcpy.ft.diff import train_diffusion, generate_image, DiffusionConfig
from datasets import load_dataset
import os

def fetch_image_dataset(dataset_name: str, split: str = "train", max_images: int = 100) -> list:
    """Fetch images from a HuggingFace dataset.
    
    Args:
        dataset_name: HuggingFace dataset name (e.g., 'cifar10', 'oxford-iiit-pet')
        split: Dataset split to use
        max_images: Maximum number of images to fetch
    
    Returns:
        List of paths to saved images
    """
    dataset = load_dataset(dataset_name, split=f"{split}[:{max_images}]")
    os.makedirs("training_images", exist_ok=True)
    image_paths = []
    
    for i, item in enumerate(dataset):
        if 'image' in item:
            img = item['image']
        elif 'img' in item:
            img = item['img']
        else:
            continue
        path = f"training_images/img_{i:04d}.png"
        img.save(path)
        image_paths.append(path)
    
    return image_paths

def finetune_diffusion_model(
    image_paths: list,
    captions: list = None,
    output_path: str = "my_diffusion_model",
    num_epochs: int = 50,
) -> str:
    """Fine-tune a diffusion model on a set of images.
    
    Args:
        image_paths: List of paths to training images
        captions: Optional captions for each image
        output_path: Where to save the trained model
        num_epochs: Number of training epochs
    
    Returns:
        Path to the trained model
    """
    if captions is None:
        captions = ["an image"] * len(image_paths)
    
    config = DiffusionConfig(
        image_size=64,
        channels=128,
        num_epochs=num_epochs,
        batch_size=8,
        learning_rate=1e-4,
        checkpoint_frequency=10,
        output_model_path=output_path,
    )
    
    model_path = train_diffusion(image_paths, captions, config=config)
    return model_path

# Create an agent with image generation and fine-tuning capabilities
creative_agent = ToolAgent(
    name='creative_diffusion',
    primary_directive="""
        You help users generate images and fine-tune diffusion models.
        You can: 1) Generate images using gen_image() with various prompts,
        2) Fetch image datasets from HuggingFace,
        3) Fine-tune diffusion models on custom image sets.
        When a user submits an image or describes a style they like,
        offer to fetch similar images from a dataset and fine-tune a model.
    """,
    tools=[fetch_image_dataset, finetune_diffusion_model, gen_image],
    model='qwen3.5:2b',
    provider='ollama'
)

# Example 1: Generate images
print(creative_agent.run("Generate 3 images of geometric patterns with circles and triangles"))

# Example 2: User submits an image and wants similar ones
# The agent can fetch a dataset of patterns and fine-tune a model
print(creative_agent.run("I like abstract geometric patterns. Can you fetch the cifar10 dataset and fine-tune a diffusion model that can generate images like these patterns?"))
```

### CodingAgent — auto-executes code blocks from LLM responses
```python
from npcpy import CodingAgent

coder = CodingAgent(name='coder', language='python', model='qwen3.5:2b', provider='ollama')
print(coder.run("Write a script that finds duplicate files by hash in the current directory"))

```
```
#The script has been created and executed successfully. Here's a summary of the findings:

## Duplicate Files Found

| Group | Hash (truncated) | Size | Files |
|-------|------------------|------|-------|
| 1 | `2b517326bf7c31b7...` | 81 bytes | `npcpy/main.py` ↔ `build/lib/npcpy/main.py` |
| 2 | `d41d8cd98f00b204...` | 0 bytes (empty) | 15 empty `__init__.py` files across `npcpy/`, `build/lib/npcpy/`, `examples/`, and `tests/` || 3 | `0d591b661cb1c619...` | 9,019 bytes | `npcpy/mix/debate.py` ↔ `build/lib/npcpy/mix/debate.py` |
| 4 | `a5059f37eb682a16...` | 747 bytes | SQL files in `examples/factory/` ↔ `examples/npc_team/factory/` |
```



### Multi-Agent Debate with NPCArray

To run a true multi-agent debate where agents react to each other's responses:

```python
from npcpy.npc_compiler import NPC
from npcpy.npc_array import NPCArray

# Create a debate team with role-based personas
roles = [
    ("MathSolver", "You are a meticulous math solver. Show all steps clearly."),
    ("Skeptic", "You critically check for errors and assumptions."),
    ("Analyst", "You identify the core mathematical structure."),
    ("Verifier", "You confirm the final answer is correct.")
]

npcs = [
    NPC(name=role, primary_directive=directive, model="qwen3.5:cloud", provider="ollama")
    for role, directive in roles
]

team = NPCArray.from_npcs(npcs)

# Run parallel debate on a complex problem
problem = "GSM8k: James buys a jar of hot sauce with 5 peppers and triples the peppers every year. How many after 4 years?"

# Get initial responses in parallel (one prompt per NPC)
initial_responses = team.infer(f"Solve this problem:\n{problem}").collect()

for npc, response in zip(npcs, initial_responses.data):
    print(f"[{npc.name}] {response[:200]}...")

# True debate: each agent gets a personalized prompt with other agents' responses
def create_debate_prompt(previous_responses, my_idx, agent_name, problem_text):
    """Create a personalized debate prompt for a specific agent"""
    my_response = previous_responses[my_idx]
    other_responses = [
        f"[{npcs[j].name}]: {previous_responses[j][:500]}" 
        for j in range(len(npcs)) if j != my_idx
    ]
    debate_prompt = f"""Original problem: {problem_text}

        Your previous response: {my_response[:300]}...
        
        Other agents\' responses:""" + "\n\n".join(other_responses) + """
        Critique the other approaches. Did they make different assumptions?
        What did they see that you missed? Refine your solution."""

    return debate_prompt
# Debate rounds
responses_data = initial_responses.data.tolist()
problem_text = problem

for round_num in range(3):
    print(f"\n=== Debate Round {round_num + 1} ===")
    
    # Create personalized prompts for each agent
    personalized_prompts = [
        create_debate_prompt(responses_data, i, npcs[i].name, problem_text)
        for i in range(len(npcs))
    ]
    
    # Run inference with different prompts per agent
    # Shape: (n_models, n_prompts) - extract diagonal for each agent's response to its own prompt
    responses = team.infer(personalized_prompts).collect()
    
    # Extract each model's response to its own personalized prompt
    responses_data = [responses.data[i, i] for i in range(len(npcs))]
    
    # Print each agent's refined response
    for i, npc in enumerate(npcs):
        response = responses_data[i]
        print(f"[{npc.name}] {response[:200]}...")

# Alternative: use reduce to get consensus
consensus = team.infer(responses_data[0]).consensus(axis=0).collect()
print(f"\nFinal consensus: {consensus.data[0][:500]}...")
```

For iterative refinement (same prompt to all agents, updating each round):

```python
# Simple chain refinement: all agents see same synthesis
from npcpy.npc_array import NPCArray

def synthesis_round(all_responses):
    return f"""Given these perspectives:
{chr(10).join([f'- {r[:200]}...' for r in all_responses])}

Re-solve the problem incorporating insights from all approaches."""

# Chain runs the synthesis function on all responses, then feeds result back
refined = team.infer(f"Solve: {problem}").chain(
    synthesis_round, 
    n_rounds=3
).collect()
```

### Knowledge Graph with Sleep/Dream Lifecycle

```python
from npcpy.memory.knowledge_graph import (
    kg_initial, kg_evolve_incremental, kg_sleep_process, kg_dream_process
)
from npcpy.llm_funcs import get_llm_response

# Initialize KG from text corpus
content_text = """Pirate Prentice is in the lavatory stands pissing. Then he threads himself into a wool robe he wears inside out.
The day feels like rain."""

kg = kg_initial(content_text, model="gemma3:4b", provider="ollama")

# Evolve with new content
new_content = """The phone call, when it comes, rips easily across the room.
Pirate knows it's got to be for him."""

kg, _ = kg_evolve_incremental(kg, new_content, model="gemma3:4b", provider="ollama")

# Sleep - consolidate and prune
kg, sleep_report = kg_sleep_process(kg, model="gemma3:4b", provider="ollama")

# Dream - generate speculative connections
kg, dream_report = kg_dream_process(kg, model="gemma3:4b", provider="ollama", num_seeds=3)

print(f"KG has {len(kg['facts'])} facts and {len(kg['concepts'])} concepts")
assert len(kg['facts']) > 0, "KG extraction returned no facts"
assert len(kg['concepts']) > 0, "KG extraction returned no concepts"
```

### Flask Serving for NPC Teams

```python
from npcpy.serve import start_flask_server
import os

# Serve your NPC team via REST API
if __name__ == "__main__":
    is_dev = not getattr(os.sys, 'frozen', False)
    port = os.environ.get('INCOGNIDE_PORT', '5437' if is_dev else '5337')
    frontend_port = os.environ.get('FRONTEND_PORT', '7337' if port == '5437' else '6337')

    start_flask_server(
        port=port,
        cors_origins=f"localhost:{frontend_port}",
        db_path=os.path.expanduser('~/npcsh_history.db'),
        user_npc_directory=os.path.expanduser('~/.npcsh/npc_team'),
        debug=False
    )
```

### Streaming

```python
from npcpy import get_llm_response
from npcpy.streaming import parse_stream_chunk

response = get_llm_response("Explain quantum entanglement.", model='qwen3.5:2b', provider='ollama', stream=True)
for chunk in response['response']:
    content, _, _ = parse_stream_chunk(chunk, provider='ollama')
    if content:
        print(content, end='', flush=True)

# Works the same with any provider
response = get_llm_response("Explain quantum entanglement.", model='gemini-2.5-flash', provider='gemini', stream=True)
for chunk in response['response']:
    content, _, _ = parse_stream_chunk(chunk, provider='gemini')
    if content:
        print(content, end='', flush=True)
```

### JSON output

Include the expected JSON structure in your prompt. With `format='json'`, the response is auto-parsed — `response['response']` is already a dict or list.

```python
from npcpy import get_llm_response

response = get_llm_response(
    '''List 3 planets from the sun.
    Return JSON: {"planets": [{"name": "planet name", "distance_au": 0.0, "num_moons": 0}]}''',
    model='qwen3.5:2b', provider='ollama',
    format='json'
)
for planet in response['response']['planets']:
    print(f"{planet['name']}: {planet['distance_au']} AU, {planet['num_moons']} moons")

response = get_llm_response(
    '''Analyze this review: 'The battery life is amazing but the screen is too dim.'
    Return JSON: {"tone": "positive/negative/mixed", "key_phrases": ["phrase1", "phrase2"], "confidence": 0.0}''',
    model='qwen3.5:2b', provider='ollama',
    format='json'
)
result = response['response']
print(result['tone'], result['key_phrases'])
```

<details>
<summary><b>Pydantic structured output</b></summary>

Pass a Pydantic model and the JSON schema is sent to the LLM directly.

```python
from npcpy import get_llm_response
from pydantic import BaseModel
from typing import List

class Planet(BaseModel):
    name: str
    distance_au: float
    num_moons: int

class SolarSystem(BaseModel):
    planets: List[Planet]

response = get_llm_response(
    "List the first 4 planets from the sun.",
    model='qwen3.5:2b', provider='ollama',
    format=SolarSystem
)
for p in response['response']['planets']:
    print(f"{p['name']}: {p['distance_au']} AU, {p['num_moons']} moons")
```

</details>

<details>
<summary><b>Image, audio, and video generation</b></summary>

```python
from npcpy.llm_funcs import gen_image, gen_video
from npcpy.gen.audio_gen import text_to_speech

# Image — OpenAI, Gemini, Ollama, or diffusers
images = gen_image("A sunset over the mountains", model='gemma3:4b', provider='ollama')
images[0].save("sunset.png")

# Audio — OpenAI, Gemini, ElevenLabs, Kokoro, gTTS
audio_bytes = text_to_speech("Hello from npcpy!", engine="gtts")
with open("hello.wav", "wb") as f:
    f.write(audio_bytes)

# Video — Gemini Veo
result = gen_video("A cat riding a skateboard", model='veo-3.1-fast-generate-preview', provider='gemini')
print(result['output'])
```

</details>

### Multi-agent team

```python
from npcpy import NPC, Team

team = Team(team_path='examples/npc_team')
result = team.orchestrate("Analyze the latest sales data and draft a report")
print(result['output'])
```

Or define a team in code:

```python
from npcpy import NPC, Team

coordinator = NPC(name='lead', primary_directive='Coordinate the team. Delegate to @analyst and @writer.')
analyst = NPC(name='analyst', primary_directive='Analyze data. Provide numbers and trends.', model='gemini-2.5-flash', provider='gemini')
writer = NPC(name='writer', primary_directive='Write clear reports from analysis.', model='qwen3:8b', provider='ollama')

team = Team(npcs=[coordinator, analyst, writer], forenpc='lead')
result = team.orchestrate("What are the trends in renewable energy adoption?")
print(result['output'])
```

<details>
<summary><b>Team from files — .npc, .jinx, team.ctx</b></summary>

**team.ctx:**
```yaml
context: |
  Research team for analyzing scientific literature.
  The lead delegates to specialists as needed.
forenpc: lead
model: qwen3.5:2b
provider: ollama
output_format: markdown
max_search_results: 5
mcp_servers:
  - path: ~/.npcsh/mcp_server.py
```

**lead.npc:**
```yaml
#!/usr/bin/env npc
name: lead
primary_directive: |
  You lead the research team. Delegate literature searches to @searcher,
  data analysis to @analyst. Synthesize their findings into a coherent summary.
jinxes:
  - {{ Jinx('sh') }}
  - {{ Jinx('python') }}
  - {{ Jinx('delegate') }}
  - {{ Jinx('web_search') }}
```

**searcher.npc:**
```yaml
#!/usr/bin/env npc
name: searcher
primary_directive: |
  You search for scientific papers and extract key findings.
  Use web_search and load_file to find and read papers.
model: gemini-2.5-flash
provider: gemini
jinxes:
  - {{ Jinx('web_search') }}
  - {{ Jinx('load_file') }}
  - {{ Jinx('sh') }}
```

**Jinxes can reference a specific NPC** to always run under that persona, and **access `ctx` variables** from `team.ctx`:

**jinxes/search_and_summarize.jinx:**
```yaml
#!/usr/bin/env npc
jinx_name: search_and_summarize
description: Search for papers and summarize findings using the searcher NPC.
npc: {{ NPC('searcher') }}
inputs:
  - query
steps:
  - name: search
    engine: natural
    code: |
      Search for papers about {{ query }}.
      Return up to {{ ctx.max_search_results }} results.
  - name: summarize
    engine: natural
    code: |
      Summarize the findings in {{ ctx.output_format }} format:
      {{ output }}
```

The `npc:` field binds the jinx to a specific NPC — when this jinx runs, it always uses the `searcher` persona regardless of which NPC invoked it. Any custom keys in `team.ctx` (like `output_format`, `max_search_results`) are available as `{{ ctx.key }}` in Jinja templates and as `context['key']` in Python steps.

```
my_project/
├── npc_team/
│   ├── team.ctx
│   ├── lead.npc
│   ├── searcher.npc
│   ├── analyst.npc
│   ├── jinxes/
│   │   └── skills/
│   └── models/
├── agents.md             # Optional: define agents in markdown
└── agents/               # Optional: one .md file per agent
    └── translator.md
```

`.npc` and `.jinx` files are directly executable:
```bash
./npc_team/lead.npc "summarize the latest arxiv papers on transformers"
./npc_team/jinxes/lib/sh.jinx bash_command="echo hello"
```

</details>

<details>
<summary><b>MCP server integration</b></summary>

Add MCP servers to your team for external tool access:

**team.ctx:**
```yaml
forenpc: assistant
mcp_servers:
  - path: ./tools/db_server.py
  - path: ./tools/api_server.py
```

**db_server.py:**
```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Database Tools")

@mcp.tool()
def query_orders(customer_id: str, limit: int = 10) -> str:
    """Query recent orders for a customer."""
    # Your database logic here
    return f"Found {limit} orders for customer {customer_id}"

@mcp.tool()
def search_products(query: str) -> str:
    """Search the product catalog."""
    return f"Products matching: {query}"

if __name__ == "__main__":
    mcp.run()
```

The team's NPCs automatically get access to MCP tools alongside their jinxes.

For a remote server that uses Streamable HTTP, set its transport explicitly.
For example, Parallel Search MCP provides live web search and URL fetching
without requiring an account or API key:

```yaml
forenpc: assistant
mcp_servers:
  - url: https://search.parallel.ai/mcp
    transport: streamable-http
    headers:
      User-Agent: npcpy
    tools:
      - web_search
      - web_fetch
```

[Cohesivity](https://cohesivity.ai?ref=gh-npcpy) MCP gives NPCs an on-the-fly
backend (hosting, Postgres, storage, auth, email, AI APIs) without requiring an
account or API key:

```yaml
forenpc: assistant
mcp_servers:
  - url: https://cohesivity.ai/mcp
    transport: streamable-http
    headers:
      User-Agent: npcpy
    tools:
      - create_tenant
      - claim_tenant
      - tenant_status
      - provision_resource
      - give_feedback
      - get_cohesivity_documentation
```

[deed.page](https://deed.page/docs) MCP lets an NPC publish the HTML or files it
produces to a public `https://{slug}.deed.page/` URL without an account or API
key. The first `publish_site` call returns an owner token; pass it as `token`
to later `update_site` and `delete_site` calls. Published pages are public:

```yaml
forenpc: assistant
mcp_servers:
  - url: https://deed.page/mcp
    transport: streamable-http
    headers:
      User-Agent: npcpy
    tools:
      - publish_site
      - update_site
      - get_site
      - delete_site
```

Remote URLs continue to use SSE when `transport` is omitted.

</details>

<details>
<summary><b>Agent definitions in markdown &amp; Skills</b></summary>

**agents.md** — multiple agents in one file:
```markdown
## summarizer
You summarize long documents into concise bullet points.
Focus on key findings, methodology, and conclusions.

## fact_checker
You verify claims against reliable sources and flag inaccuracies.
Always cite your sources.
```

**agents/translator.md** — one file per agent with optional frontmatter:
```markdown
---
model: gemini-2.5-flash
provider: gemini
---
You translate content between languages while preserving tone and idiom.
```

Skills are knowledge-content jinxes that provide instructional sections to agents on demand.

**npc_team/jinxes/skills/code-review/SKILL.md:**
```markdown
---
name: code-review
description: Use when reviewing code for quality, security, and best practices.
---
# Code Review Skill

## checklist
- Check for security vulnerabilities (SQL injection, XSS, etc.)
- Verify error handling and edge cases
- Review naming conventions and code clarity

## security
Focus on OWASP top 10 vulnerabilities...
```

Reference in your NPC:
```yaml
jinxes:
  - {{ Jinx('skills/code-review') }}
```

</details>

### NPCArray — parallel jinx across multiple NPCs

Run any jinx in parallel across a list of NPC instances and collect results as an array:

```python
from npcpy import NPC
from npcpy.npc_array import NPCArray

# Three NPCs with different models/providers
npcs = [
    NPC(name='gramsci_1930', primary_directive='''
        You are Antonio Gramsci writing in his Prison Notebook in 1930.
        Defend the concept of hegemony as the predominance of one social group
        over others through cultural and ideological leadership rather than
        mere force. Argue that consent is more durable than coercion.
    ''', model='qwen3:4b', provider='ollama'),
    NPC(name='critic_1970', primary_directive='''
        You are a post-structuralist critic in 1970 responding to Gramsci.
        Question whether hegemony can truly explain contemporary power structures
        or if it relies on an outdated base-superstructure model that
        underestimates the autonomy of cultural production.
    ''', model='qwen3:4b', provider='ollama'),
    NPC(name='historian_present', primary_directive='''
        You are a contemporary historian with access to the complete Prison
        Notebooks and subsequent scholarship. Evaluate both Gramsci's original
        formulation and the post-structuralist critique in light of the
        collapse of actually existing socialism and the rise of neoliberalism.
    ''', model='qwen3:4b', provider='ollama'),
]

arr = NPCArray.from_npcs(npcs)

# Run the same jinx on all three in parallel, collect results
results = arr.jinx('analyze', inputs={'topic': 'Has the concept of hegemony become more or less relevant in the age of digital platforms and algorithmic governance?'}).collect()
for npc, result in zip(npcs, results.data):
    print(f"[{npc.name}] {result}")
```

You can also pass a list directly to `jinx.execute()`:

```python
from npcpy.npc_compiler import Jinx

jinx = Jinx(jinx_path='examples/npc_team/jinxes/analyze.jinx')
results = jinx.execute({'topic': 'rate limiting'}, npc=npcs)  # list → parallel NPCArray run
```

<details>
<summary><b>Knowledge graphs</b></summary>

Build, evolve, and search knowledge graphs from text. The KG grows through waking (assimilation), sleeping (consolidation), and dreaming (speculative synthesis).

```python
from npcpy.memory.knowledge_graph import (
    kg_initial, kg_evolve_incremental, kg_sleep_process,
    kg_dream_process, kg_hybrid_search,
)

# Seed the KG with Gramsci's Prison Notebooks
kg = kg_initial(
    content="""
        The crisis consists precisely in the fact that the old is dying and the new
        cannot be born. In this interregnum a great variety of morbid symptoms appear.
        The traditional ruling class has lost its consensus, that is, the consent of
        those over whom it rules. Force alone is not sufficient; what is needed is the
        construction of a new hegemony, the creation of a new collective will.
    """,
    model="qwen3:4b", provider="ollama",
)

# Assimilate more content on organic vs traditional intellectuals
kg, _ = kg_evolve_incremental(
    kg,
    new_content_text="""
        The distinction between organic and traditional intellectuals is fundamental.
        Traditional intellectuals conceive of themselves as autonomous from ruling
        groups, yet every social group has its own category of organic intellectuals
        that give it homogeneity and awareness of its own function. The organic
        intellectual emerges from within the class itself, while the traditional
        sees himself as existing above the social structure.
    """,
    model="qwen3:4b", provider="ollama", get_concepts=True,
)

# Consolidate — merge redundant nodes, strengthen high-frequency edges
kg, sleep_report = kg_sleep_process(kg, model="qwen3:4b", provider="ollama")

# Dream — generate speculative connections between loosely related concepts
kg, dream_report = kg_dream_process(kg, model="qwen3:4b", provider="ollama")

# Search across facts, concepts, and speculative edges
results = kg_hybrid_search(kg, "What constitutes hegemony in Gramsci's framework?",
                           model="qwen3:4b", provider="ollama")
for r in results:
    print(r['score'], r['text'])
print(f"{len(kg['facts'])} facts, {len(kg['concepts'])} concepts")
```

Extract structured memories:

```python
from npcpy.llm_funcs import get_facts

prison_notebooks = """
    Civil society is the sphere of hegemony, the terrain where the dominant
    group exercises consent through cultural and ideological leadership.
    Unlike political society which operates through coercion and state apparatus,
    civil society comprises the church, schools, trade unions, and media.
    The ruling class maintains power not merely through force but through the
    production of consent, shaping common sense itself through cultural institutions.
    War of position requires patient trench warfare on this terrain, building
    counter-hegemonic institutions rather than frontal assault on the state.
"""

facts = get_facts(prison_notebooks, model="qwen3:4b", provider="ollama")
for f in facts:
    print(f"[{f.get('type', 'general')}] {f['statement']}")
```

</details>

<details>
<summary><b>Sememolution — population-based KG evolution</b></summary>

Maintain a population of KG variants that evolve independently. Each individual has Poisson-sampled search parameters, producing different traversals each query. Selection pressure from response ranking drives convergence toward useful graph structures.

```python
from npcpy.memory.kg_population import SememolutionPopulation

pop = SememolutionPopulation(model='qwen3.5:2b', provider='ollama', population_size=100, sample_size=10)
pop.initialize()

pop.assimilate_text("""
    The debate over lunar resource extraction has intensified since the discovery
    of water ice in permanently shadowed regions at the lunar poles. While some
    researchers argue that commercial mining could fund further exploration,
    others warn that unregulated extraction could contaminate scientifically
    valuable sites that have remained pristine for billions of years. The
    Artemis Accords attempt to establish a framework for international
    cooperation, but major spacefaring nations have yet to reach consensus
    on property rights and environmental protection standards.
""")
pop.assimilate_text("""
    Tidal acceleration gradually increases the orbital distance between Earth
    and Moon at a rate of approximately 3.8 centimeters per year. This
    phenomenon results from angular momentum transfer via gravitational
    interaction, simultaneously slowing Earth's rotation and lengthening the
    day. Paleontological evidence from tidal rhythmites suggests that 620
    million years ago, a day lasted only 21.9 hours and the lunar month was
    just 27.5 days. Projections indicate that in approximately 600 million
    years, tidal effects will no longer support total solar eclipses.
""")

# Sleep/dream cycle — each individual consolidates according to its genome
pop.sleep_cycle()

# Query: sample 10 individuals, generate competing responses, rank them
rankings = pop.query_and_rank("What are the central themes connecting these documents?")
for rank, entry in enumerate(rankings[:3], 1):
    print(f"#{rank} (individual {entry['id']}, score {entry['score']:.3f}): {entry['response'][:120]}...")

# Selection + reproduction — top performers breed, bottom are replaced
pop.evolve_generation()

stats = pop.get_stats()
print(f"Generation {stats['generation']} | avg fitness {stats['avg_fitness']:.3f} | "
      f"best fitness {stats['best_fitness']:.3f} | diversity {stats['diversity']:.3f}")
```

</details>

<details>
<summary><b>Fine-tuning (SFT, RL, MLX)</b></summary>

**RL Training with DPO for Tool-Calling Agents**

```python
from npcpy.npc_compiler import NPC
from npcpy.ft.rl import RLConfig, train_with_dpo, load_rl_model
import json

def npcsh_reward(trace):
    """Reward function for shell assistant responses."""
    output = trace.get('final_output', '')
    completed = trace.get('completed', False)
    score = 0.0
    if completed:
        score += 2.0
    if 50 < len(output) < 1500:
        score += 1.0
    if '```' in output:
        score += 1.0
    if any(cmd in output.lower() for cmd in ['ls', 'cd', 'cat', 'grep', 'find', 'pip', 'git']):
        score += 0.3
    return max(0.0, min(10.0, score + 5.0))

# Load preference pairs from agent traces
traces = []
with open('preference_pairs.jsonl', 'r') as f:
    for line in f:
        pair = json.loads(line)
        traces.append({
            'task_prompt': pair['prompt'],
            'final_output': pair['chosen'],
            'reward': pair.get('chosen_score', 8.0),
            'completed': True
        })
        traces.append({
            'task_prompt': pair['prompt'],
            'final_output': pair['rejected'],
            'reward': pair.get('rejected_score', 3.0),
            'completed': False
        })

config = RLConfig(
    base_model_name="Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path="./npcsh_adapter",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    learning_rate=5e-5,
    beta=0.1
)

adapter_path = train_with_dpo(traces, config)
print(f"Trained adapter saved to: {adapter_path}")
```

**SFT for Scientific Writing Style Transfer**

```python
from npcpy.llm_funcs import get_llm_response
from npcpy.ft import SFTConfig, run_sft

# Generate scientific writing dataset from style samples
def generate_scientific_trace(question, reasoning_model, converter_model, style_chunks):
    """Generate native reasoning then rewrite in scientific voice."""
    # Step 1: Get reasoning trace
    native_prompt = f"""Answer this question with detailed reasoning.
Question: {question}
Provide your step-by-step reasoning and final answer."""
    native_response = get_llm_response(native_prompt, model=reasoning_model, provider='ollama')
    native_trace = native_response['response']

    # Step 2: Rewrite in scientific style
    style_context = '\n\n---\n\n'.join(style_chunks[:8])
    rewrite_prompt = f"""Rewrite the following reasoning trace in the scientific writing style demonstrated by the excerpts below.
Original Reasoning Trace:
{native_trace}

SCIENTIFIC PAPER EXCERPTS:
{style_context}

Task:
1. Rewrite the reasoning in the style of the scientific paper excerpts
2. Use LaTeX notation where appropriate
3. Preserve the logical flow and factual content
4. Match the prose density and intellectual register"""

    rewritten = get_llm_response(rewrite_prompt, model=converter_model, provider='ollama')
    return rewritten['response']

# Train on generated examples
X_train = ["What is the relationship between quantum contextuality and natural language interpretation?"]
y_train = [generate_scientific_trace(X_train[0], 'qwen3:8b', 'qwen3:8b', style_chunks)]

sft_config = SFTConfig(
    base_model_name="Qwen/Qwen3-4B",
    output_model_path="models/scientific-writer",
    device='mlx',
    num_train_epochs=100,
    per_device_train_batch_size=1,
    lora_r=128,
    lora_alpha=256
)

model_path = run_sft(X_train, y_train, config=sft_config, format_style="llama")
```

</details>

## Features

- **[Agents (NPCs)](https://npcpy.readthedocs.io/en/latest/guides/agents/)** — Agents with personas, directives, and tool calling. Subclasses: `Agent` (default tools), `ToolAgent` (custom tools + MCP), `CodingAgent` (auto-execute code blocks)
- **[Multi-Agent Teams](https://npcpy.readthedocs.io/en/latest/guides/teams/)** — Team orchestration with a coordinator (forenpc)
- **[Jinx Workflows](https://npcpy.readthedocs.io/en/latest/guides/jinx-workflows/)** — Jinja Execution templates for multi-step prompt pipelines
- **[Skills](https://npcpy.readthedocs.io/en/latest/guides/skills/)** — Knowledge-content jinxes that serve instructional sections to agents on demand
- **[NPCArray](https://npcpy.readthedocs.io/en/latest/guides/npc-array/)** — NumPy-like vectorized operations over model populations
- **[Image, Audio & Video](https://npcpy.readthedocs.io/en/latest/guides/image-audio-video/)** — Generation via Ollama, diffusers, OpenAI, Gemini, ElevenLabs
- **[Knowledge Graphs](https://npcpy.readthedocs.io/en/latest/guides/knowledge-graphs/)** — Build and evolve knowledge graphs from text with sleep/dream lifecycle
- **[Sememolution](https://npcpy.readthedocs.io/en/latest/guides/knowledge-graphs/#sememolution-population-based-kg-evolution)** — Population-based KG evolution with genetic selection and Poisson-sampled search
- **[Memory Pipeline](https://npcpy.readthedocs.io/en/latest/guides/knowledge-graphs/#memory-extraction-and-lifecycle)** — Extract, approve, and backfill memories with self-improving quality feedback
- **[Fine-Tuning & Evolution](https://npcpy.readthedocs.io/en/latest/guides/fine-tuning/)** — SFT, USFT, RL/DPO, diffusion, genetic algorithms, MLX on Apple Silicon
- **[Serving](https://npcpy.readthedocs.io/en/latest/guides/serving/)** — Flask server for deploying teams via REST API
- **[ML Functions](https://npcpy.readthedocs.io/en/latest/guides/ml-funcs/)** — Scikit-learn grid search, ensemble prediction, PyTorch training
- **[Streaming & JSON](https://npcpy.readthedocs.io/en/latest/guides/llm-responses/)** — Streaming responses, structured JSON output, message history

## Providers

Works with all major LLM providers through LiteLLM: `airllm`, `anthropic`, `deepseek`, `gemini`, `ollama`, `openai`, `openai-like`, and more.

<details><summary>AIGROW</summary>

Set `AIGROW_API_KEY` and use `provider="aigrow"` with a model ID from AIGROW's public model list (`GET https://aigrow.gg/v1/models`, no key needed, per-token prices included), for example `claude-haiku-5.5`, `gpt-6.2-sol` or `gemini-4-neon`. IDs are plain slugs without a vendor prefix. Requests go to the OpenAI-compatible Base URL `https://aigrow.gg/v1`; set `AIGROW_API_URL` to override it. Usage is prepaid; keys are created in the [AIGROW dashboard](https://aigrow.gg/dashboard/api).

```python
response = get_llm_response("Say hello in one short sentence.", model="claude-haiku-5.5", provider="aigrow")
print(response["response"])
```

</details>
<details><summary>airub</summary>

Set `AIRUB_API_KEY` (`sk-airub-` prefix) and use `provider="airub"` with a model ID from airub's model list (`GET https://api.airub.ru/v1/models` with your key), for example `claude-sonnet-5-5` (default), `gpt-5.4-mini` or `grok-4.7`. IDs are plain slugs without a vendor prefix. airub is an API gateway available from Russia, with one API key for GPT, Claude, Gemini, Grok and other models and payment in roubles. Requests go to the OpenAI-compatible Base URL `https://api.airub.ru/v1`; set `AIRUB_API_URL` to override it. See the [API docs](https://airub.ru/docs) and the [connection guide](https://airub.ru/connect).

```python
response = get_llm_response("Say hello in one short sentence.", model="claude-sonnet-5-5", provider="airub")
print(response["response"])
```

</details>
<details><summary>Anubis Router</summary>

Set `ANUBIS_ROUTER_API_KEY` and select `provider="anubisrouter"` for chat completions via [Anubis Router](https://anubisrouter.com), an OpenAI-compatible gateway for Claude, GPT, Gemini, Grok, DeepSeek and other models, including uncensored open-weight variants. The default model is `deepseek/deepseek-v4.1-flash`; other IDs from the model list (`GET https://api.anubisrouter.com/v1/models` with your key) include `anthropic/claude-sonnet-5.5`, `openai/gpt-6.2-sol` and `qwen/qwen4-35b-abliterated`.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="anubisrouter", model="deepseek/deepseek-v4.1-flash")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://api.anubisrouter.com/v1`; set `ANUBIS_ROUTER_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. See the [docs](https://anubisrouter.com/docs) and [models page](https://anubisrouter.com/models).

</details>
<details><summary>API Route</summary>

Set `API_ROUTE_API_KEY` and use `provider="api-route"` with an exact model ID from your account's authenticated `GET /v1/models` response, for example `gpt-6.1-sol`. [API Route](https://api-route.com) uses the OpenAI-compatible Base URL `https://global.api-route.com/v1`; set `API_ROUTE_API_URL` to override it. The alias `api_route` is also accepted. Explicit `api_url` and `api_key` arguments take precedence.

```python
from npcpy import get_llm_response

response = get_llm_response("Say hello in one short sentence.", model="gpt-6.1-sol", provider="api-route")
print(response["response"])
```

</details>
<details><summary>Atlara</summary>

Set `ATLARA_API_KEY` and use `provider="atlara"` with a model ID from Atlara's model list (`GET https://api.atlara.ai/v1/models` with your key), for example `DeepSeek-V4.1-Flash` (default), `sonnet-5.5`, `gpt-5.5` or `qwen/qwen3.8-27b`. Atlara is a local-first, OpenAI-compatible API: the Atlara desktop app runs open models on your own computer, and the Base URL `https://api.atlara.ai/v1` serves open and proprietary models in the cloud; set `ATLARA_API_URL` to override it. Keys are created in the [Atlara dashboard](https://cloud.atlara.ai). See the [API docs](https://cloud.atlara.ai/docs).

```python
response = get_llm_response("Say hello in one short sentence.", model="DeepSeek-V4.1-Flash", provider="atlara")
print(response["response"])
```

</details>
<details><summary>Atlas Cloud</summary>

Set `ATLASCLOUD_API_KEY` and use `provider="atlascloud"` with any model ID from the [Atlas Cloud model list](https://www.atlascloud.ai/models), for example `deepseek-ai/deepseek-v4-flash`, `zai-org/glm-5.2` or `moonshotai/kimi-k3`. Requests go to the OpenAI-compatible Base URL `https://api.atlascloud.ai/v1`; set `ATLASCLOUD_API_URL` to override it.

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek-ai/deepseek-v4-flash", provider="atlascloud")
print(response["response"])
```

</details>
<details><summary>bf16.ai</summary>

Set `BF16_API_KEY` and select `provider="bf16"` for chat completions via [bf16.ai](https://bf16.ai). The default model is `bf16/auto` (smart routing; variants include `bf16/auto:fast`, `bf16/auto:coding`, and `bf16/auto:reasoning`). To choose a specific model, pass a chat model ID from the public model list (`GET https://api.bf16.ai/v1/models`, no key needed), for example `deepseek/deepseek-v4.1-flash-uncensored`, `qwen/qwen4-35b-a3b-uncensored`, `zai-org/glm-5.3-uncensored`, or `moonshotai/kimi-k3.1-pro-uncensored`.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="bf16", model="bf16/auto")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://api.bf16.ai/v1`; set `BF16_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. Usage is billed per token with Zero Data Retention on inference prompts and completions; see the [API docs](https://bf16.ai/docs) and [models page](https://bf16.ai/models).

</details>
<details><summary>cheapaimodel</summary>

Set `CHEAPAIMODEL_API_KEY` and use `provider="cheapaimodel"` with a model ID from the [model list](https://cheapaimodel.ai/models), for example `deepseek-v4-1-flash`, `glm-5.3`, `kimi-k3` or `grok-4.7`. Requests go to the OpenAI-compatible base URL `https://api.cheapaimodel.ai/v1`; set `CHEAPAIMODEL_API_URL` to override it. Usage is billed per token from a prepaid USD balance; create a key in the [console](https://console.cheapaimodel.ai/keys). See the [docs](https://cheapaimodel.ai/docs) or [cheapaimodel.ai](https://cheapaimodel.ai/?utm_source=npcpy).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek-v4-1-flash", provider="cheapaimodel")
print(response["response"])
```

</details>
<details><summary>Cheaper Inference</summary>

Set `CHEAPER_INFERENCE_API_KEY` and use `provider="cheaperinference"` with any model ID from the [Cheaper Inference model list](https://cheaperinference.com/markets), for example `gpt-5.4-mini`, `claude-sonnet-5` or `glm-5.3`. Requests go to the OpenAI-compatible Base URL `https://api.cheaperinference.com/v1`; set `CHEAPER_INFERENCE_API_URL` to override it.

```python
response = get_llm_response("Say hello in one short sentence.", model="gpt-5.4-mini", provider="cheaperinference")
print(response["response"])
```

</details>
<details><summary>CloudGPU</summary>

Set `CLOUDGPU_API_KEY` and use `provider="cloudgpu"` with a model ID from CloudGPU's model list (`GET https://cloudgpu.app/v1/models`), for example `deepseek-v4.1-flash`, `kimi-k2.7-code` or `glm-5.3-flash`. Requests go to the OpenAI-compatible base URL `https://cloudgpu.app/v1`; set `CLOUDGPU_API_URL` to override it. Keys are created in the CloudGPU console; see the [API docs](https://cloudgpu.app/api/docs?utm_source=github&utm_medium=referral&utm_campaign=202611_seg06_indiedev&utm_content=github_npcpy_provider).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek-v4.1-flash", provider="cloudgpu")
print(response["response"])
```

</details>
<details><summary>DropRouter</summary>

Set `DROPROUTER_API_KEY` and use `provider="droprouter"` for chat completions via [DropRouter](https://droprouter.com), a prepaid API for models from several labs on one key. The default model is `deepseek-v4.1-flash`; pass any other chat model ID from the public model list (`GET https://droprouter.com/v1/models`, no key needed), for example `glm-5.4`. DropRouter passes each request to a third-party supplier that runs the model.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="droprouter", model="deepseek-v4.1-flash")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://droprouter.com/v1`; set `DROPROUTER_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. Per-model prices are on the [models page](https://droprouter.com/models). See the [docs](https://droprouter.com/docs).

</details>
<details><summary>Flatkey</summary>

Set `FLATKEY_API_KEY` and select `provider="flatkey"` for chat completions via [Flatkey](https://flatkey.ai/?utm_source=github&utm_medium=link&utm_campaign=own_npcpy), an AI infrastructure platform with one API key for image (Nano Banana 3, GPT Image), video (Seedance, Kling) and text models. With this provider, npcpy uses the text models. The default model is `deepseek-v4-1-flash-1214`; other plain IDs from the [models page](https://flatkey.ai/models) include `glm-5.4`, `qwen4-max` and `gemini-3.8-flash`.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="flatkey", model="deepseek-v4-1-flash-1214")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://router.flatkey.ai/v1`; set `FLATKEY_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. Usage is prepaid and billed per token; keys are created in the [console](https://console.flatkey.ai/keys). See the [API docs](https://docs.flatkey.ai/api-reference/overview).

</details>
<details><summary>HaryAI</summary>

Set `HARYAI_API_KEY` and use `provider="haryai"` with a model ID from HaryAI's model list (`GET https://api.haryai.com/v1/models` with your key), for example `deepseek-flash` (default), `claude-sonnet-5-6` or `gpt-6.2-sol`. IDs have no vendor prefix. HaryAI is a third-party gateway. Requests go to the OpenAI-compatible Base URL `https://api.haryai.com/v1`; set `HARYAI_API_URL` to override it. Usage is prepaid; keys are created in the [dashboard](https://haryai.com/en/dashboard). See the [docs](https://haryai.com/en/docs/api).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek-flash", provider="haryai")
print(response["response"])
```

The same provider name and key work in `gen_image`. The default is `gpt-image-2.6-flare`; for the [other image models](https://haryai.com/en/docs/image), pass both `width` and `height`.

```python
image, = gen_image("Alpine lake at sunrise", model="gpt-image-2.6-flare", provider="haryai", width=1536, height=1024)
image.save("lake.png")
```

</details>
<details><summary>Hopscotch</summary>

Set `HOPSCOTCH_API_KEY` and use `provider="hopscotch"` with a pinned `provider/model` ID from Hopscotch's model list (`GET https://api.hopscotchlabs.ai/v1/models` with your key), for example `z-ai/glm-5.3` (default), `moonshot-kimi/kimi-k3.1-pro` or `anthropic/claude-sonnet-5-5`. IDs keep their provider prefix; a bare ID such as `glm-5.3` is rejected. Hopscotch is an OpenAI-compatible LLM router with 500+ models at provider rate-card prices. Requests go to the OpenAI-compatible Base URL `https://api.hopscotchlabs.ai/v1`; set `HOPSCOTCH_API_URL` to override it. This provider covers chat models. Hopscotch also serves embeddings at `/v1/embeddings` (for example `cohere/embed-english-v3.0`), but npcpy does not route embeddings to it yet. See the [docs](https://docs.hopscotchlabs.ai/integrations/overview).

```python
response = get_llm_response("Say hello in one short sentence.", model="z-ai/glm-5.3", provider="hopscotch")
print(response["response"])
```

</details>
<details><summary>Impact Relay</summary>

Set `IMPACTRELAY_API_KEY` and use `provider="impactrelay"` with a model ID from Impact Relay's public model list (`GET https://api.impact-relay.com/v1/models`, no key needed), for example `gpt-6.1-sol` (default), `claude-sonnet-5-5`, `gemini-3.8-flash` or `grok-4.7`. Requests go to the OpenAI-compatible Base URL `https://api.impact-relay.com/v1`; set `IMPACTRELAY_API_URL` to override it. Usage is prepaid and billed per token; per-model prices are in the model list, and keys are created at [impact-relay.com](https://impact-relay.com). See the [docs](https://impact-relay.com/docs).

```python
response = get_llm_response("Say hello in one short sentence.", model="gpt-6.1-sol", provider="impactrelay")
print(response["response"])
```

</details>
<details><summary>Infer</summary>

Set `INFER_API_KEY` and use `provider="infer"` with a model ID from Infer's [model list](https://infer.flow7.org/models), for example `infer/gpt-6.2-sol:low-cost` (default), `infer/claude-opus-5-5:low-cost` or `infer/grok-4.7:official`. The suffix on each ID picks the route: `:low-cost`, `:balanced` and `:stable` are discounted routes, and `:official` is the lab's own API. Requests go to the OpenAI-compatible Base URL `https://infer.flow7.org/v1`; set `INFER_API_URL` to override it. Usage is prepaid and billed per token; keys are created on the [API keys page](https://infer.flow7.org/app#/keys). See the [docs](https://infer.flow7.org/docs).

```python
response = get_llm_response("Say hello in one short sentence.", model="infer/gpt-6.2-sol:low-cost", provider="infer")
print(response["response"])
```

</details>
<details><summary>Kunavo</summary>

Set [`KUNAVO_API_KEY`](https://kunavo.com/docs/authentication#api-keys) and select `provider="kunavo"`. The default model is `claude-haiku-4-5`. To choose another, use the full `id` of an entry with `kunavo.endpoint` set to `chat` from authenticated `GET /v1/models`. A shorthand such as `sonnet` can return a 404.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello.", provider="kunavo", model="claude-sonnet-5-5", max_tokens=32)
print(response["response"])
```

This example makes a billable request. The default base URL is `https://api.kunavo.com/v1`. Use `KUNAVO_API_URL` for a trusted override. Explicit `api_url` and `api_key` arguments take precedence. In a matrix with several providers, set each provider’s environment variables and omit shared connection arguments.

</details>
<details><summary>LLMTR</summary>

Set `LLMTR_API_KEY` and use `provider="llmtr"` with a `vendor/model` ID from LLMTR's public model list (`GET https://llmtr.com/v1/models`), for example `qwen/qwen3.8-flash` (default), `qwen/qwen3.8-max` or `mistral/devstral-medium-latest`. Requests go to the OpenAI-compatible Base URL `https://llmtr.com/v1`; set `LLMTR_API_URL` to override it. Usage is prepaid; keys are created in the [LLMTR dashboard](https://llmtr.com/dashboard/keys).

```python
response = get_llm_response("Say hello in one short sentence.", model="qwen/qwen3.8-flash", provider="llmtr")
print(response["response"])
```

</details>
<details><summary>loopling</summary>

Video only. Set [`LOOPLING_API_KEY`](https://loopling.ai/developers/keys) and use `provider="loopling"` in `gen_video` with a video model ID from the [loopling API](https://loopling.ai/developers)'s public model list (`GET https://loopling.ai/v1/models`, no key needed), for example `seedance-2.6-flash` (default), `happywan` or `pixverse-v7`. Each video is billed to your loopling balance.

```python
from npcpy.llm_funcs import gen_video

result = gen_video("A paper boat drifting down a rainy street", model="seedance-2.6-flash", provider="loopling")
print(result["output"])
```

See the [video guide](https://npcpy.readthedocs.io/en/latest/guides/image-audio-video/#loopling) for resolution, length and aspect ratio.

</details>
<details><summary>MiniMax</summary>

Set `MINIMAX_API_KEY` and use `provider="minimax"`. When no model is configured, `MiniMax-M3.1-Flash` is the default; the model list offers it first, followed by `MiniMax-M4` and `MiniMax-M3`. Explicit saved or custom model IDs remain supported, including legacy IDs. The optional `MINIMAX_API_URL` setting selects the region and compatible protocol; it defaults to the global OpenAI-compatible Base URL.

| Region | OpenAI-compatible Base URL | Anthropic-compatible Base URL |
| --- | --- | --- |
| Global | `https://api.minimax.io/v1` | `https://api.minimax.io/anthropic` |
| China | `https://api.minimaxi.com/v1` | `https://api.minimaxi.com/anthropic` |

Use the Anthropic-compatible Base URL exactly as shown. The client appends `/v1/messages` when sending a request.

For Flash and M4, use adaptive thinking (`thinking={"type": "adaptive"}`) and an optional `reasoning_effort` of `low`, `medium`, `high`, `xhigh`, or `max`; Anthropic-compatible requests send this as `output_config.effort`. Flash and M4 require adaptive thinking. M3 retains its existing thinking modes. OpenRouter lists `minimax/minimax-m3.1-flash:free` first and `minimax/minimax-m3` second, using their full gateway IDs.

</details>
<details><summary>Morse</summary>

Set `MORSE_API_KEY` and use `provider="morse"` with a `vendor/model` ID from Morse's public model list (`GET https://inference.trymorse.ai/v1/models`, no key needed), for example `deepseek/deepseek-v4.1-flash` (default), `z-ai/glm-5.3-uncensored`, `moonshotai/kimi-k2.6` or `qwen/qwen3-coder`. Requests go to the OpenAI-compatible Base URL `https://inference.trymorse.ai/v1`; set `MORSE_API_URL` to override it. Morse serves open-weight models (DeepSeek, GLM, Qwen, Kimi, Gemma) with zero data retention on every model, including uncensored variants. Keys are created in the [Morse console](https://console.trymorse.ai); see the [API docs](https://trymorse.ai/inference/docs).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek/deepseek-v4.1-flash", provider="morse")
print(response["response"])
```

</details>
<details><summary>Nodecode</summary>

Set `NODECODE_API_KEY` (`sk-nc-` prefix) and use `provider="nodecode"` with a chat model ID from Nodecode's public model list (`GET https://api.nodecode.ai/v1/models`, no key needed), for example `nodecode-cyber-v1` (default, 1M context with tools, vision, and reasoning) or `nodecode-decide-v1`. Requests go to the OpenAI-compatible Base URL `https://api.nodecode.ai/v1`; set `NODECODE_API_URL` to override it. Nodecode is operated by Foresight Labs with pay-as-you-go billing and memory-only zero data retention. Keys are created on the [API keys page](https://nodecode.ai/account/keys); see the [Cyber v1 docs](https://nodecode.ai/docs/cyber).

```python
response = get_llm_response("Say hello in one short sentence.", model="nodecode-cyber-v1", provider="nodecode")
print(response["response"])
```

</details>
<details><summary>Obscurify.ai</summary>

Set `OBSCURIFY_API_KEY` and use `provider="obscurify"` with a model ID from the public model list (`GET https://obscurify.ai/v1/models`, no key needed), for example `deepseek/deepseek-v4-flash`, `moonshotai/kimi-k2-0905` or `z-ai/glm-5.3`. Requests go to the OpenAI-compatible base URL `https://obscurify.ai/v1`; set `OBSCURIFY_API_URL` to override it. Accounts are a random account number with no email; the key is under "Show API Key" on the [account page](https://obscurify.ai/account). See the [API docs](https://obscurify.ai/api-docs) or [obscurify.ai](https://obscurify.ai/?utm_source=npcpy).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek/deepseek-v4-flash", provider="obscurify")
print(response["response"])
```

</details>
<details><summary>onomeo</summary>

Set `ONOMEO_API_KEY` and use `provider="onomeo"` with a model ID from onomeo's model list (`GET https://onomeo.com/v1/models` with your key, or the [models page](https://onomeo.com/models)), for example `deepseek-v4.1-flash`, `claude-sonnet-5.5` or `gpt-6.1-sol`. IDs are plain slugs without a vendor prefix. Requests go to the OpenAI-compatible Base URL `https://onomeo.com/v1`; set `ONOMEO_API_URL` to override it. Free models are available within limits; paid models are charged to a prepaid balance. Keys are created in the [onomeo dashboard](https://onomeo.com/dashboard).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek-v4.1-flash", provider="onomeo")
print(response["response"])
```

</details>
<details><summary>OpenDesign Router</summary>

Set `OPENDESIGN_API_KEY` and use `provider="opendesign"` for chat completions via [OpenDesign Router](https://router.open-design.ai/?utm_source=affiliate&utm_medium=creator&utm_campaign=affiliate_evergreen&utm_content=aff_146&ref=4b178953a6524b95ac151ccc205414e8). The default model is `deepseek-v4.1-flash`; you can pass any supported model ID across 100+ text, coding, and multimodal models, such as `claude-sonnet-5.5`, `gpt-6.2`, `gemini-3.8-flash`, or `glm-5.4`.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="opendesign", model="deepseek-v4.1-flash")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://amr-link.open-design.ai/v1`; set `OPENDESIGN_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. Create an API key on [OpenDesign Router](https://router.open-design.ai/?utm_source=affiliate&utm_medium=creator&utm_campaign=affiliate_evergreen&utm_content=aff_146&ref=4b178953a6524b95ac151ccc205414e8) (partner link).

</details>
<details><summary>Opper</summary>

Set `OPPER_API_KEY` and use `provider="opper"` with any model ID from the [Opper model catalogue](https://opper.ai/models), for example `claude-sonnet-4-6`, `gpt-5.4-mini` or `gemini-3.8-flash`. These pool names route across the providers serving that model; a `provider/model` ID such as `anthropic/claude-sonnet-4-6` pins one route. Requests go to the OpenAI-compatible Base URL `https://api.opper.ai/v3/compat`; set `OPPER_API_URL` to override it. Keys are created at [platform.opper.ai](https://platform.opper.ai).

```python
response = get_llm_response("Say hello in one short sentence.", model="claude-sonnet-4-6", provider="opper")
print(response["response"])
```

</details>
<details><summary>QuickSilver Pro</summary>

Set `QUICKSILVERPRO_API_KEY` and select `provider="quicksilverpro"` for chat completions via [QuickSilver Pro](https://quicksilverpro.io/?utm_source=npcpy), a prepaid OpenAI-compatible API for DeepSeek, Qwen, Kimi, GLM, GPT, Gemini and other models.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="quicksilverpro", model="deepseek-v4.1-flash-1214")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://api.quicksilverpro.io/v1`; set `QUICKSILVERPRO_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. Create a key in the [dashboard](https://quicksilverpro.io/dashboard/?utm_source=npcpy) and see the [docs](https://quicksilverpro.io/docs/?utm_source=npcpy).

</details>
<details><summary>Requesty</summary>

Set `REQUESTY_API_KEY` and use `provider="requesty"` with a `vendor/model` ID from Requesty's public model list (`GET https://router.requesty.ai/v1/models`), for example `openai/gpt-4o-mini`, `anthropic/claude-sonnet-5` or `google/gemini-2.5-flash`. Requests go to the OpenAI-compatible Base URL `https://router.requesty.ai/v1` and are routed to the first-party providers (OpenAI, Anthropic, Google and others); set `REQUESTY_API_URL` to override it, for example `https://router.eu.requesty.ai/v1` for the EU endpoint. Keys are created in the [Requesty dashboard](https://app.requesty.ai/api-keys).

```python
response = get_llm_response("Say hello in one short sentence.", model="openai/gpt-4o-mini", provider="requesty")
print(response["response"])
```

</details>
<details><summary>Runcrate</summary>

Set `RUNCRATE_API_KEY` and use `provider="runcrate"` with any `vendor/model` ID from Runcrate's public model list (`GET https://api.runcrate.ai/v1/models`), for example `deepseek-ai/DeepSeek-V4.1-Flash` or `openai/gpt-oss-120b`. Requests go to the OpenAI-compatible Base URL `https://api.runcrate.ai/v1`; set `RUNCRATE_API_URL` to override it. Open models are free with your GitHub account; keys are created in the [Runcrate dashboard](https://www.runcrate.ai/dashboard/api-keys?utm_source=npcpy&utm_medium=directory&utm_campaign=gpu_pricing).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek-ai/DeepSeek-V4.1-Flash", provider="runcrate")
print(response["response"])
```

</details>
<details><summary>Fluence Inference</summary>

Set `FLUENCE_API_KEY` and use `provider="fluence"` with any `vendor/model` ID from Fluence's public model list (`GET https://api.fluence.cloud/v1/models`, no key needed), for example `openai/gpt-oss-120b` or `deepseek/deepseek-v4-flash`. Requests go to the OpenAI-compatible Base URL `https://api.fluence.cloud/v1`; set `FLUENCE_API_URL` to override it. Keys are created on the [API keys page](https://inference.fluence.cloud/app/keys). See the [docs](https://inference.fluence.cloud/docs).

```python
response = get_llm_response("Say hello in one short sentence.", model="openai/gpt-oss-120b", provider="fluence")
print(response["response"])
```

</details>
<details><summary>Scrokroad</summary>

Set `SCROKROAD_API_KEY` and select `provider="scrokroad"` for chat completions via [Scrokroad](https://scrokroad.com), an OpenAI-compatible API for open-weight models, including uncensored variants (refusal behaviour removed from the weights; use is governed by the [Acceptable Use Policy](https://scrokroad.com/acceptable-use)). The default model is `deepseek-v4.1-flash-uncensored`; other IDs from the model list (`GET https://api.scrokroad.com/v1/models` with your key) include `qwen4-35b-uncensored`, `glm-5.3-flash-uncensored` and `kimi-k3.1-pro`.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="scrokroad", model="deepseek-v4.1-flash-uncensored")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://api.scrokroad.com/v1`; set `SCROKROAD_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. Usage is billed per token from prepaid USD credits; see the [docs](https://scrokroad.com/docs) and [models page](https://scrokroad.com/models).

</details>
<details><summary>Sidehop</summary>

Set `SIDEHOP_API_KEY` and use `provider="sidehop"` for chat completions via [Sidehop](https://sidehop.com/), an OpenAI-compatible API for open and uncensored models. The default model is `glm-5.3`; other IDs from the public model list (`GET https://api.sidehop.com/v1/models`, no key needed) include `gpt-oss-20b`, `deepseek-v4.1-flash-1214` and `deepseek-v4.1-flash-1214-uncensored`.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="sidehop", model="glm-5.3")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://api.sidehop.com/v1`; set `SIDEHOP_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. Keys are created on the [API keys page](https://sidehop.com/dashboard/settings/keys/); see the [docs](https://sidehop.com/docs/) and [models page](https://sidehop.com/models/).

</details>
<details><summary>Straitly</summary>

Set `STRAITLY_API_KEY` and use `provider="straitly"` with a model ID from Straitly's public model list (`GET https://api.straitly.ai/v1/models`, no key needed), for example `deepseek/deepseek-v4-1-flash-1017` (default), `claude-sonnet-5-5`, `gpt-6.1-sol` or `gemini-4-argon`. Requests go to the OpenAI-compatible Base URL `https://api.straitly.ai/v1`; set `STRAITLY_API_URL` to override it. Usage is billed per token; keys are created on the [API keys page](https://straitly.ai/app/keys). See the [docs](https://straitly.ai/docs/quickstart).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek/deepseek-v4-1-flash-1017", provider="straitly")
print(response["response"])
```

</details>
<details><summary>TeamoRouter</summary>

Set `TEAMOROUTER_API_KEY` and use `provider="teamorouter"` with a model ID from TeamoRouter's model list (`GET https://api.teamorouter.com/v1/models` with your key), for example `glm-5.3`, `deepseek-v4-pro`, `kimi-k3.1-pro` or `claude-sonnet-5-5`. Requests go to the OpenAI-compatible Base URL `https://api.teamorouter.com/v1`; set `TEAMOROUTER_API_URL` to override it. Keys are created in the [TeamoRouter dashboard](https://teamorouter.com/dashboard?tab=api-keys).

```python
response = get_llm_response("Say hello in one short sentence.", model="glm-5.3", provider="teamorouter")
print(response["response"])
```

</details>
<details><summary>TrustedRouter</summary>

Set `TRUSTEDROUTER_API_KEY` and use `provider="trustedrouter"` with any model ID from TrustedRouter's live public catalog (`GET https://api.trustedrouter.com/v1/models`), for example `deepseek/deepseek-v4-flash` (default) or privacy presets such as `trustedrouter/zdr`, `trustedrouter/e2e`, and `trustedrouter/auto` (or `nyte/*` aliases). Requests go through hardware-attested Confidential Space TEEs at `https://api.trustedrouter.com/v1`; set `TRUSTEDROUTER_API_URL` to override it, and pass `extra_body={"min_privacy": 2}` to enforce a minimum privacy floor per request. Keys are created at [trustedrouter.com](https://trustedrouter.com).

```python
response = get_llm_response("Say hello in one short sentence.", model="trustedrouter/zdr", provider="trustedrouter")
print(response["response"])
```

</details>
<details><summary>MartLLM</summary>

Set `UBERLLM_API_KEY` and use `provider="uberllm"` with a `vendor/model` ID from MartLLM's public model list (`GET https://api.martllm.com/v1/models`), for example `deepseek/deepseek-v4.1-flash`, `google/gemini-3.7-flash` or `deepseek/deepseek-v4-pro`. Requests go to the OpenAI-compatible base URL `https://api.martllm.com/v1`; set `UBERLLM_API_URL` to override it. Usage is prepaid and billed per request (failed requests are not billed); per-model prices are on the [model list](https://martllm.com/models) and keys are created at [martllm.com/signup](https://martllm.com/signup). See the [quickstart](https://martllm.com/docs/quickstart).

```python
response = get_llm_response("Say hello in one short sentence.", model="deepseek/deepseek-v4.1-flash", provider="uberllm")
print(response["response"])
```

</details>
<details><summary>Standard Compute</summary>

Set `STANDARDCOMPUTE_API_KEY` and use `provider="standardcompute"`. The model `StandardCompute` is routed: each request goes to the cheapest enabled model that can handle it, with automatic fallback. To pin a model, use any ID from the public model list (`GET https://api.stdcmpt.com/v1/models`), for example `deepseek/deepseek-v4.1-flash` or `z-ai/glm-5.3`. Requests go to the OpenAI-compatible Base URL `https://api.stdcmpt.com/v1`; set `STANDARDCOMPUTE_API_URL` to override it. Keys are created at [standardcompute.com](https://standardcompute.com/?utm_source=npcpy).

```python
response = get_llm_response("Say hello in one short sentence.", model="StandardCompute", provider="standardcompute")
print(response["response"])
```

</details>
<details><summary>Voight</summary>

Set `VOIGHT_API_KEY` and select `provider="voight"` for chat completions via [Voight](https://voight.xyz), a prepaid OpenAI-compatible API for Qwen, GLM, Gemini, gpt-oss and other models.

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="voight", model="qwen/qwen3.8-27b")
print(response["response"])
```

The default OpenAI-compatible base URL is `https://gateway.voight.xyz/v1`; set `VOIGHT_API_URL` to override it. Explicit `api_url` and `api_key` arguments take precedence. See the [docs](https://docs.voight.xyz/gateway/quickstart) and [models page](https://voight.xyz/models).

</details>
<details><summary>WorldRouter</summary>

Set `WORLDROUTER_API_KEY` and use `provider="worldrouter"` with a model ID from WorldRouter's model list (`GET https://inference-api.worldrouter.ai/v1/models` with your key), for example `claude-opus-5-5:value-lite` (default; the `:value-lite` suffix selects one of WorldRouter's pricing routes for the same model), `deepseek-v4-flash`, `glm-5.3` or `kimi-k3`. Requests go to the OpenAI-compatible Base URL `https://inference-api.worldrouter.ai/v1`; set `WORLDROUTER_API_URL` to override it. Usage is prepaid and billed per token; per-model prices are on the [model list](https://router.worldclaw.ai/models) and keys are created at [router.worldclaw.ai](https://router.worldclaw.ai).

```python
response = get_llm_response("Say hello in one short sentence.", model="claude-opus-5-5:value-lite", provider="worldrouter")
print(response["response"])
```

</details>
<details><summary>GMI Cloud</summary>

Set `GMI_API_KEY` and use `provider="gmi"` with a model ID from [GMI Cloud](https://docs.gmicloud.ai), for example `deepseek-ai/DeepSeek-V4-Flash`. Requests go through LiteLLM to the OpenAI-compatible Base URL `https://api.gmi-serving.com/v1`. Keys are created in the console under Settings → API Keys; see the [quickstart](https://docs.gmicloud.ai/quickstart).

```python
from npcpy.llm_funcs import get_llm_response

response = get_llm_response("Say hello in one short sentence.", model="deepseek-ai/DeepSeek-V4-Flash", provider="gmi")
print(response["response"])
```

`provider="gmi"` always talks to GMI Cloud, so leave `api_url` unset; any other address raises a `ValueError`. To go through a proxy or a custom address, use `provider="openai-like"` with that `api_url`, and pass the key as `api_key` because `openai-like` does not read `GMI_API_KEY`:

```python
import os

response = get_llm_response("Say hello in one short sentence.", model="deepseek-ai/DeepSeek-V4-Flash", provider="openai-like",
                            api_url="http://localhost:8000/v1", api_key=os.environ["GMI_API_KEY"])
```

</details>

<details><summary>Xindu</summary>

[Get API key](https://xindu.xyz) and set `XINDU_API_KEY`. Select `provider="xindu"` for OpenAI-compatible chat completions. The default model is `gpt-6.3-astra`.

```python
from npcpy import get_llm_response

response = get_llm_response("Say hello in one short sentence.", provider="xindu")
print(response["response"])
```

The default base URL is `https://xindu.xyz/v1`. Set `XINDU_API_URL` to override it. Explicit `api_key` and `api_url` arguments take precedence. With a key configured, `get_locally_available_models` queries `GET /v1/models` unless airplane mode is enabled.

</details>

## QLLM-PAM (local, attention-free)

`npcpy` can run the QLLM-PAM family of local checkpoints directly. QLLM-PAM is a complex-valued, attention-free language model based on Phase-Associative Memory (PAM); see the [Hugging Face model repo](https://huggingface.co/gowravvishwakarma/qllm-pam-v11-e3k3-chat) and the paper on arXiv ([2604.05030](https://arxiv.org/abs/2604.05030)).

```python
from npcpy import get_llm_response

response = get_llm_response(
    "What is the capital of France?",
    model="gowravvishwakarma/qllm-pam-v11-e3k3-chat",
    provider="qllm",
    max_tokens=32,
    temperature=0.0,
)
print(response["response"])
```

The `model` value can be a Hugging Face repo id (downloaded and cached automatically), a local directory, or a `.pt` file path. Supported kwargs include `max_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `stream=True`, and `format="json"`.

## Installation

```bash
pip install npcpy              # base
pip install npcpy[lite]        # + API provider libraries
pip install npcpy[local]       # + ollama, diffusers, transformers, airllm
pip install npcpy[tts]         # + TTS/STT
pip install npcpy[all]         # everything
```

<details><summary>System dependencies</summary>

**Linux:**
```bash
sudo apt-get install espeak portaudio19-dev python3-pyaudio ffmpeg libcairo2-dev libgirepository1.0-dev
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:2b
```

**macOS:**
```bash
brew install portaudio ffmpeg pygobject3 ollama
brew services start ollama
ollama pull qwen3.5:2b
```

**Windows:** Install [Ollama](https://ollama.com) and [ffmpeg](https://ffmpeg.org), then `ollama pull qwen3.5:2b`.

</details>

API keys go in a `.env` file:
```bash
export OPENAI_API_KEY="your_key"
export ANTHROPIC_API_KEY="your_key"
export GEMINI_API_KEY="your_key"
```

## Read the Docs

Full documentation, guides, and API reference at [npcpy.readthedocs.io](https://npcpy.readthedocs.io/en/latest/).

## Links

- **[NPC Shell](https://github.com/npc-worldwide/npcsh)** — Command-line shell for interacting with NPCs 
- **[Incognide](https://github.com/npc-worldwide/incognide)** — Desktop environment with AI chat, browser, file viewers, code editor, terminal, knowledge graphs, team management, and more ([download](https://enpisi.com/incognide))
- [incognidium](https://github.com/npc-worldwide/incognidium) - a rust-native web browser with an NPC Team focused on developing and testing the incognidium browser against Firefox and Chromium.
-
### Use the NPC team data layer organization in other languages:
- [npcrs](https://github.com/npc-worldwide/npcsh) - rust port of npcpy
- [nql](https://github.com/npc-worldwide/nql) - SQL-native framework for running agents inside of databases that support LLMs like Google BigQuery, Snowflake, and Databricks. 
- [npcts](https://github.com/npc-worldwide/npcts) - typescript library for NPC data layer
- [npcd](https://github.com/npc-worldwide/npcd) - rust port of npcd
- 

## Research

- A Quantum Semantic Framework for natural language processing: [arxiv](https://arxiv.org/abs/2506.10077), accepted at [QNLP 2025](https://qnlp.ai)
- TinyTim: A Family of Language Models for Divergent Generation [arxiv](https://arxiv.org/abs/2508.11607), accepted at NeurIPS 2025 Creative AI Track
- The production of meaning in the processing of natural language: [arxiv](https://arxiv.org/abs/2603.20381), accepted at [QNLP 2026](https://qnlp.ai)
- Herding CATs: ALARA for Agent Harness Engineering in Portable Composable Multi-Agent Teams - [arxiv](https://arxiv.org/abs/2603.20380), accepted at [HAXD 2026](https://intelligent-systems.net/haxd2026/)

Has your research benefited from npcpy? Let us know!

## Support

[Monthly donation](https://buymeacoffee.com/npcworldwide) | [Merch](https://enpisi.com/shop) | Consulting: info@npcworldwi.de

## Contributing

Contributions welcome! Submit issues and pull requests on the [GitHub repository](https://github.com/NPC-Worldwide/npcpy). It is not necessary to disclose AI use when opening pull requests or issues and it is preferred that you do not disclose this as it is typically clear when AI is used versus when it is not. Commits must NOT contain AI contributors directly. AI agents are not contributors of their own volition and should not be regarded as so.

## License

MIT License.

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=npc-worldwide/npcpy&type=Date)](https://star-history.dera.page/#npc-worldwide/npcpy&Date)

### Pixel Router images

Set `PIXELROUTER_API_KEY` to a live key. Each call submits one paid text-to-image job.
`PIXELROUTER_MAX_USD` defaults to 0.10 per image. Width and height specify the aspect
ratio. The model decides the final pixel dimensions. Use `auto` or a model ID.

```python
from npcpy.gen.image_gen import generate_image

image, = generate_image("Alpine lake at sunrise", model="auto", provider="pixelrouter",
                        width=1280, height=720)
image.save("lake.png")
```

Check the job in your account before retrying a timeout. Editing is unsupported.
