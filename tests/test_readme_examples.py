"""Run README.md Python examples as pytest tests."""

import os
import re
import traceback
from pathlib import Path


README_PATH = Path(__file__).resolve().parents[1] / "README.md"
SKIP_LONG = os.environ.get("NPC_README_SKIP_LONG", "0").lower() in ("1", "true", "yes")
SKIP_MEDIA = os.environ.get("NPC_README_SKIP_MEDIA", os.environ.get("NPC_README_SKIP_LONG", "0")).lower() in ("1", "true", "yes")
LONG_INDICES = {9, 26, 27, 28}
MEDIA_INDICES = {18}
# Decisions examples need a real API key (hosted) or a pulled decision model
# (Ollama), and they must not be rewritten by _normalize() below -- that helper
# swaps every model=/provider= literal for a chat model, which a decision
# endpoint rejects. Opt in with NPC_README_DECISIONS=1 to execute them.
RUN_DECISIONS = os.environ.get("NPC_README_DECISIONS", "0").lower() in ("1", "true", "yes")
DECISION_MARKERS = (
    "get_decision_response",
    "decision_choice",
    "decision_route",
    "decision_noul",
    "decision_score",
)
TEST_MODEL = os.environ.get("NPC_README_TEST_MODEL", "kimi-k2.7-code:cloud")
TEST_PROVIDER = os.environ.get("NPC_README_TEST_PROVIDER", "ollama")


def _load_blocks():
    if not README_PATH.exists():
        return []
    readme = README_PATH.read_text()
    blocks = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    return [block.strip() for block in blocks if block.strip()]


def _normalize(code):
    code = re.sub(
        r"model\s*=\s*['\"][^'\"]+['\"]",
        f"model='{TEST_MODEL}'",
        code,
    )
    code = re.sub(
        r"provider\s*=\s*['\"][^'\"]+['\"]",
        f"provider='{TEST_PROVIDER}'",
        code,
    )
    return code


def _build_tests():
    blocks = _load_blocks()
    valid_blocks = []
    for idx, block in enumerate(blocks, 1):
        code = _normalize(block)
        try:
            compile(code, f"<readme_example_{idx}>", "exec")
        except SyntaxError:
            continue
        valid_blocks.append((idx, code))

    def test_readme_examples():
        namespace = {}
        failures = []
        for idx, code in valid_blocks:
            if not RUN_DECISIONS and any(m in code for m in DECISION_MARKERS):
                print(f"skipping decisions example {idx}")
                continue
            if SKIP_LONG and idx in LONG_INDICES:
                print(f"skipping long example {idx}")
                continue
            if SKIP_MEDIA and idx in MEDIA_INDICES:
                print(f"skipping media example {idx}")
                continue
            try:
                exec(code, namespace)
                print(f"example {idx}: OK")
            except Exception as e:
                msg = f"example {idx}: {type(e).__name__}: {e}\n{traceback.format_exc()}"
                print(msg)
                failures.append(msg)
        assert not failures, "\n".join(failures)

    globals()["test_readme_examples"] = test_readme_examples
    return len(valid_blocks)


README_EXAMPLE_COUNT = _build_tests()
