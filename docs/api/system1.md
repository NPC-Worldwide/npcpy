# System One

Use a trained classifier, a local Ollama model or a hosted provider to choose
between options, answer yes/no questions or assign scores.

See the [System One Decisions guide](../guides/system-one.md) for usage.

## npcpy.ft.system1

Local backend: train a small classifier over sentence-transformer embeddings.

::: npcpy.ft.system1
    options:
      show_source: true
      members: true
      filters:
        - "!^_"
        - "!^[A-Z]{2,}"
        - "!test_"
      inherited_members: false
      show_root_heading: false
      show_if_no_docstring: true

## npcpy.gen.systemone

Ollama backend: `POST /v1/systemone` against a local decision model.

::: npcpy.gen.systemone
    options:
      show_source: true
      members: true
      filters:
        - "!^_"
        - "!^[A-Z]{2,}"
        - "!test_"
      inherited_members: false
      show_root_heading: false
      show_if_no_docstring: true

## npcpy.gen.decision

Lower-level decision helpers. `get_decision_response` in `npcpy.llm_funcs` is the
entrypoint. It resolves model, provider and credentials and passes the request
through to `decision_request`, which routes it to a backend in this order:

1. `model_path` (or `NPCPY_DECISION_MODEL`) -- a locally trained system1 predictor.
2. `provider="ollama"` -- the local Ollama System One endpoint (`get_ollama_decision`).
3. any other provider -- LiteLLM's hosted decision routes (`get_litellm_decision`).

::: npcpy.gen.decision
    options:
      show_source: true
      members: true
      filters:
        - "!^_"
        - "!^[A-Z]{2,}"
        - "!test_"
      inherited_members: false
      show_root_heading: false
      show_if_no_docstring: true
