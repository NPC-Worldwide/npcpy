"""Test suite for npcpy.ft.model_ensembler.

Covers the System 1 / System 2 routing design:
- ModelGene / create_model_genome
- mutate_model_genome / crossover_model_genomes
- evaluate_model_genome fitness
- ResponseRouter routing (fast path / ensemble / full reasoning)
- honest confidence reporting
"""

import random
from unittest.mock import patch, MagicMock

import pytest

import npcpy.ft.model_ensembler as me
from npcpy.ft.model_ensembler import (
    ModelGene, create_model_genome, mutate_model_genome,
    crossover_model_genomes, evaluate_model_genome, ResponseRouter,
    generate_trigger_patterns,
)


@pytest.fixture(autouse=True)
def seed_random():
    random.seed(42)


def _fake_model_stack():
    """Patch load_sft_model + predict_sft so routing logic can be tested
    without real fine-tuned models."""
    fake_model = MagicMock()
    fake_tokenizer = MagicMock()

    def fake_predict_sft(model, tokenizer, query, temperature=0.1):
        return f"answer:{query}"

    return (
        patch.object(me, 'load_sft_model', return_value=(fake_model, fake_tokenizer)),
        patch.object(me, 'predict_sft', side_effect=fake_predict_sft),
    )


class TestModelGene:
    def test_defaults(self):
        gene = ModelGene()
        assert gene.sft_path is None
        assert gene.rl_path is None
        assert gene.specialization == "general"
        assert gene.confidence_threshold == 0.7
        assert gene.trigger_patterns == []

    def test_custom_values(self):
        gene = ModelGene(
            sft_path="models/math_sft",
            specialization="math",
            trigger_patterns=["calculate"],
            confidence_threshold=0.85,
        )
        assert gene.sft_path == "models/math_sft"
        assert gene.specialization == "math"
        assert gene.confidence_threshold == 0.85


class TestGenerateTriggerPatterns:
    def test_known_specializations(self):
        assert "calculate" in generate_trigger_patterns("math")
        assert "function" in generate_trigger_patterns("code")
        assert "what is" in generate_trigger_patterns("factual")
        assert "analyze" in generate_trigger_patterns("analysis")

    def test_unknown_specialization_falls_back(self):
        assert generate_trigger_patterns("unknown_domain") == ["general"]


class TestCreateModelGenome:
    def test_creates_one_gene_per_specialization(self):
        genome = create_model_genome(["math", "code", "factual"])
        assert len(genome) == 3
        assert [g.specialization for g in genome] == ["math", "code", "factual"]

    def test_genes_have_trigger_patterns(self):
        genome = create_model_genome(["math", "code"])
        for gene in genome:
            assert gene.trigger_patterns
            assert gene.confidence_threshold >= 0.6
            assert gene.confidence_threshold <= 0.9

    def test_empty_specializations(self):
        genome = create_model_genome([])
        assert genome == []


class TestMutateModelGenome:
    def test_adjust_threshold_stays_in_bounds(self):
        genome = [ModelGene(specialization="math", confidence_threshold=0.9)]
        for _ in range(20):
            mutated = mutate_model_genome(genome, mutation_type="adjust_threshold")
            for gene in mutated:
                assert 0.5 <= gene.confidence_threshold <= 0.95

    def test_add_trigger_adds_pattern(self):
        genome = [ModelGene(specialization="math", trigger_patterns=["calculate"])]
        mutated = mutate_model_genome(genome, mutation_type="add_trigger")
        assert len(mutated[0].trigger_patterns) >= 1

    def test_remove_gene_keeps_at_least_one(self):
        genome = [ModelGene(specialization="a"), ModelGene(specialization="b")]
        for _ in range(10):
            mutated = mutate_model_genome(genome, mutation_type="remove_gene")
            assert len(mutated) >= 1

    def test_duplicate_gene_appends(self):
        genome = [ModelGene(specialization="math", trigger_patterns=["calculate"])]
        mutated = mutate_model_genome(genome, mutation_type="duplicate_gene")
        assert len(mutated) == 2
        assert mutated[-1].specialization == "math_variant"


class TestCrossoverModelGenomes:
    def test_splices_two_genomes(self):
        g1 = [ModelGene(specialization="a"), ModelGene(specialization="b")]
        g2 = [ModelGene(specialization="c"), ModelGene(specialization="d")]
        child = crossover_model_genomes(g1, g2)
        assert len(child) >= 1

    def test_empty_genome_returns_other(self):
        g1 = [ModelGene(specialization="a")]
        assert crossover_model_genomes([], g1) == g1
        assert crossover_model_genomes(g1, []) == g1

    def test_single_gene_genomes_do_not_crash(self):
        g1 = [ModelGene(specialization="a")]
        g2 = [ModelGene(specialization="b")]
        child = crossover_model_genomes(g1, g2)
        assert len(child) >= 1

    def test_does_not_mutate_inputs(self):
        g1 = [ModelGene(specialization="a"), ModelGene(specialization="b")]
        g2 = [ModelGene(specialization="c"), ModelGene(specialization="d")]
        crossover_model_genomes(g1, g2)
        assert [g.specialization for g in g1] == ["a", "b"]
        assert [g.specialization for g in g2] == ["c", "d"]


class TestResponseRouterRouting:
    def test_fast_path_fires_on_trigger_match(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(sft_path="models/math_sft", specialization="math",
                          trigger_patterns=["calculate"], confidence_threshold=0.85),
            ]
            router = ResponseRouter(fast_threshold=0.8)
            result = router.route_query("Please calculate 2+2", genome)
            assert result['used_fast_path'] is True
            assert result['gene'] == "math"
            assert result['confidence'] == 0.85

    def test_fast_path_falls_through_below_threshold(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(sft_path="models/math_sft", specialization="math",
                          trigger_patterns=["calculate"], confidence_threshold=0.5),
            ]
            router = ResponseRouter(fast_threshold=0.8, ensemble_threshold=0.3)
            with patch.object(me, 'get_llm_response', return_value={'response': 'reasoning'}):
                result = router.route_query("Please calculate 2+2", genome)
            # fast path below threshold -> ensemble path (math gene still responds)
            assert result['used_fast_path'] is False
            assert result.get('used_ensemble') is True

    def test_fast_path_skips_gene_without_sft_path(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(specialization="math", trigger_patterns=["calculate"],
                          confidence_threshold=0.9),  # no sft_path
            ]
            router = ResponseRouter(fast_threshold=0.8, ensemble_threshold=0.3)
            with patch.object(me, 'get_llm_response', return_value={'response': 'reasoning'}):
                result = router.route_query("Please calculate 2+2", genome)
            assert result['used_fast_path'] is False
            assert result['response'] == 'reasoning'

    def test_ensemble_returns_highest_weight_response(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(sft_path="models/math_sft", specialization="math",
                          trigger_patterns=["calculate"], confidence_threshold=0.85),
                ModelGene(sft_path="models/factual_sft", specialization="factual",
                          trigger_patterns=["calculate"], confidence_threshold=0.70),
            ]
            router = ResponseRouter(fast_threshold=0.99, ensemble_threshold=0.6)
            result = router.route_query("Please calculate 2+2", genome)
            assert result['used_fast_path'] is False
            assert result['used_ensemble'] is True
            assert result['gene'] == "math"  # higher weight wins
            assert result['n_specialists'] == 2
            assert result['agreement'] == 1.0
            assert result['weights'] == {"math": 0.85, "factual": 0.70}

    def test_full_reasoning_when_no_genes_have_models(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(specialization="math", trigger_patterns=["calculate"],
                          confidence_threshold=0.85),  # no sft_path
            ]
            router = ResponseRouter()
            with patch.object(me, 'get_llm_response', return_value={'response': 'full reasoning'}):
                result = router.route_query("Please calculate 2+2", genome)
            assert result['used_fast_path'] is False
            assert result.get('used_ensemble') is False
            assert result['response'] == 'full reasoning'
            assert result['confidence'] == 0.5

    def test_correctness_check(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(sft_path="models/math_sft", specialization="math",
                          trigger_patterns=["calculate"], confidence_threshold=0.9),
            ]
            router = ResponseRouter(fast_threshold=0.8)
            result = router.route_query("calculate 2+2", genome, ground_truth="answer:calculate 2+2")
            assert result['correct'] is True

            result = router.route_query("calculate 2+2", genome, ground_truth="wrong answer")
            assert result['correct'] is False

    def test_models_are_cached_across_queries(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(sft_path="models/math_sft", specialization="math",
                          trigger_patterns=["calculate"], confidence_threshold=0.9),
            ]
            router = ResponseRouter(fast_threshold=0.8)
            router.route_query("calculate 1", genome)
            router.route_query("calculate 2", genome)
            # load_sft_model should have been called exactly once
            assert me.load_sft_model.call_count == 1


class TestEvaluateModelGenome:
    def test_fitness_rewards_correct_and_fast(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(sft_path="models/math_sft", specialization="math",
                          trigger_patterns=["calculate"], confidence_threshold=0.9),
            ]
            router = ResponseRouter(fast_threshold=0.8)
            test_cases = [
                {"query": "calculate 2+2", "ground_truth": "answer:calculate 2+2"},
                {"query": "calculate 3+3", "ground_truth": "answer:calculate 3+3"},
            ]
            fitness = evaluate_model_genome(genome, test_cases, router)
            assert fitness > 0

    def test_fitness_penalizes_wrong_answers(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            genome = [
                ModelGene(sft_path="models/math_sft", specialization="math",
                          trigger_patterns=["calculate"], confidence_threshold=0.9),
            ]
            router = ResponseRouter(fast_threshold=0.8)
            test_cases = [
                {"query": "calculate 2+2", "ground_truth": "totally wrong"},
            ]
            fitness_wrong = evaluate_model_genome(genome, test_cases, router)
            test_cases[0]["ground_truth"] = "answer:calculate 2+2"
            fitness_right = evaluate_model_genome(genome, test_cases, router)
            assert fitness_right > fitness_wrong


class TestResponseCache:
    def test_cache_is_initialized(self):
        router = ResponseRouter()
        assert router.response_cache == {}
        assert router._model_cache == {}


class TestEvaluateModelGenomeEdgeCases:
    def test_empty_test_cases_raises(self):
        load_patch, pred_patch = _fake_model_stack()
        with load_patch, pred_patch:
            router = ResponseRouter()
            genome = [ModelGene(specialization="math")]
            with pytest.raises(ValueError):
                evaluate_model_genome(genome, [], router)
