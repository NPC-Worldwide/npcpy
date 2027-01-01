"""Example: Model Ensembler as a random forest of System 1 decision trees.

This demonstrates the intended design:

1. Build a genome of specialist branches (math, factual, code, ...).
2. Train a System 1 predictor per gene so each branch learns when to fire.
3. Route queries: System 1 fast path → ensemble of confident branches →
   System 2 classical reasoning fallback.

Run with:
    PYTHONPATH=.. python example_model_ensembler_system1.py
"""

import os
import tempfile
from unittest.mock import patch

import npcpy.ft.model_ensembler as me
from npcpy.ft.model_ensembler import (
    create_model_genome,
    train_genome_system1_predictors,
    ResponseRouter,
)


def main():
    genome = create_model_genome(["math", "factual", "code"])

    labeled_queries = [
        # math examples
        {"query": "solve 2+2", "specialization": "math"},
        {"query": "calculate the derivative of x^2", "specialization": "math"},
        {"query": "what is 15 times 7", "specialization": "math"},
        {"query": "integrate sin(x)", "specialization": "math"},
        # factual examples
        {"query": "what is the capital of France", "specialization": "factual"},
        {"query": "who wrote Hamlet", "specialization": "factual"},
        {"query": "when did World War II end", "specialization": "factual"},
        {"query": "where is Mount Everest located", "specialization": "factual"},
        # code examples
        {"query": "write a python function to sort a list", "specialization": "code"},
        {"query": "debug this javascript error", "specialization": "code"},
        {"query": "explain recursion with a class example", "specialization": "code"},
        {"query": "what does this sql query do", "specialization": "code"},
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        trained_genome = train_genome_system1_predictors(
            genome,
            labeled_queries,
            output_dir=os.path.join(tmpdir, "genome_s1"),
        )

        router = ResponseRouter(fast_threshold=0.6, ensemble_threshold=0.4)

        test_queries = [
            "compute 5 factorial",
            "who invented the telephone",
            "refactor this loop into a list comprehension",
            "write a haiku about autumn leaves",
        ]

        # In a real deployment System 2 is a full reasoning model (e.g. via
        # ollama).  Here we mock it so the demo runs without a local LLM.
        with patch.object(me, "get_llm_response", return_value={"response": "[system2 fallback]"}):
            for query in test_queries:
                result = router.route_query(query, trained_genome)
                path = (
                    "fast" if result["used_fast_path"]
                    else "ensemble" if result.get("used_ensemble")
                    else "system2"
                )
                gene = result.get("gene", "none")
                print(f"[{path:8}] gene={gene:8} conf={result['confidence']:.3f} | {query}")


if __name__ == "__main__":
    main()
