"""Test the System 1 integration in npcpy.ft.model_ensembler.

The model ensembler is a random forest of model decision trees: each gene
learns a sub-pattern (System 1) that decides whether to fire its specialist.
If no gene fires, fall back to classical/System 2 reasoning.
"""

import random
from unittest.mock import patch, MagicMock

import pytest

import npcpy.ft.model_ensembler as me
from npcpy.ft.model_ensembler import (
    ModelGene, ResponseRouter, create_model_genome,
    create_system1_examples_for_genome, train_genome_system1_predictors,
)


@pytest.fixture(autouse=True)
def seed_random():
    random.seed(42)


@pytest.fixture
def fake_system1():
    """Return a mock System1Predictor that fires on exact specializations."""
    predictor = MagicMock()

    def fake_noul(query, instructions):
        # Fire if the specialization named in the instructions appears in the query.
        # e.g. "Should the math specialist handle this query?" + query "solve 2+2"
        # We simulate by checking the first word of the query against the
        # specialization extracted from instructions.
        spec = instructions.replace("Should the ", "").split(" specialist")[0]
        value = 0.9 if spec in query.lower() else 0.1
        result = MagicMock()
        result.noul = value
        return result

    predictor.noul = MagicMock(side_effect=fake_noul)
    return predictor


@pytest.fixture
def fake_model_stack():
    fake_model = MagicMock()
    fake_tokenizer = MagicMock()

    def fake_predict_sft(model, tokenizer, query, temperature=0.1):
        return f"{query}"

    return (
        patch.object(me, 'load_sft_model', return_value=(fake_model, fake_tokenizer)),
        patch.object(me, 'predict_sft', side_effect=fake_predict_sft),
    )


class TestGeneMatchesSystem1:
    def test_system1_fires_before_legacy_trigger(self, fake_system1):
        with patch.object(me, 'load_system1', return_value=fake_system1):
            gene = ModelGene(
                sft_path="models/math_sft",
                specialization="math",
                trigger_patterns=["calculate"],
                confidence_threshold=0.5,
                system1_predictor_path="system1/math",
                system1_question={"type": "noul", "instructions": "Should the math specialist handle this query?"},
            )
            router = ResponseRouter()
            matched, score = router._gene_matches("solve 2+2 math", gene)
            assert matched is True
            assert score == 0.9

    def test_legacy_trigger_used_when_no_system1(self):
        gene = ModelGene(
            sft_path="models/math_sft",
            specialization="math",
            trigger_patterns=["calculate"],
            confidence_threshold=0.85,
        )
        router = ResponseRouter()
        matched, score = router._gene_matches("Please calculate 2+2", gene)
        assert matched is True
        assert score == 0.85

    def test_no_match_when_no_trigger_and_no_system1(self):
        gene = ModelGene(specialization="math")
        router = ResponseRouter()
        matched, score = router._gene_matches("write a poem", gene)
        assert matched is False
        assert score == 0.0


class TestFastPathSystem1:
    def test_fast_path_uses_system1_score(self, fake_system1, fake_model_stack):
        load_patch, pred_patch = fake_model_stack
        with load_patch, pred_patch, patch.object(me, 'load_system1', return_value=fake_system1):
            genome = [
                ModelGene(
                    sft_path="models/math_sft",
                    specialization="math",
                    system1_predictor_path="system1/math",
                    system1_question={"type": "noul", "instructions": "Should the math specialist handle this query?"},
                ),
            ]
            router = ResponseRouter(fast_threshold=0.8)
            result = router.route_query("solve 2+2 math", genome)
            assert result['used_fast_path'] is True
            assert result['gene'] == "math"
            assert result['confidence'] == 0.9


class TestEnsembleSystem1:
    def test_ensemble_filters_genes_by_system1_score(self, fake_system1, fake_model_stack):
        load_patch, pred_patch = fake_model_stack
        with load_patch, pred_patch, patch.object(me, 'load_system1', return_value=fake_system1):
            genome = [
                ModelGene(
                    sft_path="models/math_sft",
                    specialization="math",
                    system1_predictor_path="system1/all",
                    system1_question={"type": "noul", "instructions": "Should the math specialist handle this query?"},
                ),
                ModelGene(
                    sft_path="models/factual_sft",
                    specialization="factual",
                    system1_predictor_path="system1/all",
                    system1_question={"type": "noul", "instructions": "Should the factual specialist handle this query?"},
                ),
            ]
            router = ResponseRouter(fast_threshold=0.99, ensemble_threshold=0.5)
            result = router.route_query("solve 2+2 math", genome)
            assert result['used_fast_path'] is False
            assert result['used_ensemble'] is True
            assert result['gene'] == "math"
            # factual gene scored 0.1, so it should not have participated
            assert result['n_specialists'] == 1


class TestTrainingHelpers:
    def test_create_system1_examples_one_per_gene(self):
        genome = create_model_genome(["math", "factual"])
        labeled = [
            {"query": "solve 2+2", "specialization": "math"},
            {"query": "what is the capital", "specialization": "factual"},
        ]
        examples = create_system1_examples_for_genome(genome, labeled)
        # 2 queries * 2 genes = 4 examples
        assert len(examples) == 4
        # math query should be positive for math gene, negative for factual
        math_pos = [e for e in examples if e.state == "solve 2+2" and e.question_name == "math"]
        assert len(math_pos) == 1
        assert float(math_pos[0].answer) == 1.0
        math_neg = [e for e in examples if e.state == "solve 2+2" and e.question_name == "factual"]
        assert float(math_neg[0].answer) == 0.0

    def test_train_genome_system1_predictors_returns_new_genome(self):
        with patch.object(me, 'train_system1', return_value="/tmp/fake_s1") as fake_train:
            genome = create_model_genome(["math", "factual"])
            labeled = [
                {"query": "solve 2+2", "specialization": "math"},
                {"query": "what is the capital", "specialization": "factual"},
            ]
            new_genome = train_genome_system1_predictors(genome, labeled, output_dir="/tmp/fake_s1")
            # original unchanged
            assert genome[0].system1_predictor_path is None
            # new genome has paths and questions
            for gene in new_genome:
                assert gene.system1_predictor_path == "/tmp/fake_s1"
                assert gene.system1_question is not None
                assert gene.specialization in gene.system1_question["instructions"]
            fake_train.assert_called_once()


class TestSystem1FallbackToSystem2:
    def test_no_fire_fallback_to_full_reasoning(self, fake_model_stack):
        load_patch, pred_patch = fake_model_stack
        with load_patch, pred_patch, patch.object(me, 'get_llm_response', return_value={'response': 'classical reasoning'}) as llm_patch:
            genome = [
                ModelGene(
                    sft_path="models/math_sft",
                    specialization="math",
                    trigger_patterns=["calculate"],
                    confidence_threshold=0.99,
                ),
            ]
            router = ResponseRouter(fast_threshold=0.99, ensemble_threshold=0.99)
            result = router.route_query("write a poem", genome)
            assert result['used_fast_path'] is False
            assert result['used_ensemble'] is False
            assert result['response'] == 'classical reasoning'
            llm_patch.assert_called_once()
