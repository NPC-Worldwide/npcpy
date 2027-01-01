import time
import copy
import random
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union
from npcpy.llm_funcs import get_llm_response

try:
    from npcpy.ft.sft import predict_sft, load_sft_model
except Exception:
    predict_sft = None
    load_sft_model = None

try:
    from npcpy.ft.system1 import (
        load_system1,
        System1Predictor,
        train_system1,
        System1Example,
        System1Config,
    )
except Exception:
    load_system1 = None
    System1Predictor = None
    train_system1 = None
    System1Example = None
    System1Config = None

@dataclass
class ModelGene:
    """
    Represents a branch in a random forest of model decision trees.

    A gene learns sub-patterns (System 1) that decide whether to fire its
    specialist model.  It can fire via:

    * ``trigger_patterns`` -- hard-coded substring triggers (legacy)
    * ``system1_predictor_path`` -- a trained npcpy.ft.system1 model that
      answers a routing question and returns a calibrated probability

    If no gene fires, the router falls back to full System 2 reasoning.
    """
    sft_path: Optional[str] = None
    rl_path: Optional[str] = None
    base_model: str = "Qwen/Qwen3-0.6B"
    specialization: str = "general"
    trigger_patterns: List[str] = field(default_factory=list)
    confidence_threshold: float = 0.7
    # System 1 decision-tree branch
    system1_predictor_path: Optional[str] = None
    system1_question: Optional[Dict[str, Any]] = None

def generate_trigger_patterns(specialization: str) -> List[str]:
    """
    Generate trigger patterns for a given specialization domain
    """
    patterns = {
        'math': ['calculate', 'solve', 'equation', 'number'],
        'code': ['function', 'class', 'bug', 'debug', 'code'],
        'creative': ['story', 'poem', 'creative', 'imagine'],
        'factual': ['what is', 'who is', 'when did', 'where is'],
        'analysis': ['analyze', 'compare', 'evaluate', 'assess']
    }
    
    return patterns.get(specialization, ['general'])

def create_model_genome(
    specializations: List[str],
    base_model: str = "Qwen/Qwen3-0.6B"
) -> List[ModelGene]:
    """
    Initialize a genome of specialized models
    """
    genome = []
    
    for spec in specializations:
        gene = ModelGene(
            base_model=base_model,
            specialization=spec,
            trigger_patterns=generate_trigger_patterns(spec),
            confidence_threshold=random.uniform(0.6, 0.9)
        )
        genome.append(gene)
    
    return genome

def mutate_model_genome(
    genome: List[ModelGene],
    mutation_type: str = 'random'
) -> List[ModelGene]:
    """
    Apply genetic mutation to model genome
    """
    new_genome = copy.deepcopy(genome)
    
    mutations = [
        'adjust_threshold',
        'add_trigger',
        'remove_gene',
        'duplicate_gene'
    ]
    
    if mutation_type == 'random':
        mutation_type = random.choice(mutations)
    
    if mutation_type == 'adjust_threshold':
        gene = random.choice(new_genome)
        gene.confidence_threshold += random.uniform(-0.1, 0.1)
        gene.confidence_threshold = max(
            0.5,
            min(0.95, gene.confidence_threshold)
        )
    
    elif mutation_type == 'add_trigger':
        gene = random.choice(new_genome)
        new_trigger = f"pattern_{random.randint(1, 100)}"
        if new_trigger not in gene.trigger_patterns:
            gene.trigger_patterns.append(new_trigger)
    
    elif mutation_type == 'remove_gene' and len(new_genome) > 1:
        new_genome.pop(random.randint(0, len(new_genome) - 1))
    
    elif mutation_type == 'duplicate_gene':
        gene = random.choice(new_genome)
        new_gene = copy.deepcopy(gene)
        new_gene.specialization = f"{gene.specialization}_variant"
        new_genome.append(new_gene)
    
    return new_genome

def crossover_model_genomes(
    genome1: List[ModelGene],
    genome2: List[ModelGene]
) -> List[ModelGene]:
    """
    Crossover two model genomes to create child genome
    """
    if not genome1 or not genome2:
        return genome1 or genome2

    # Guard: a valid split must leave at least one gene on each side.
    lo = 1
    hi = min(len(genome1), len(genome2)) - 1
    if hi < lo:
        # Genomes too small to splice meaningfully -- clone one of them.
        return copy.deepcopy(genome1)

    split = random.randint(lo, hi)

    child = genome1[:split] + genome2[split:]

    if not child:
        return copy.deepcopy(genome1)

    return child

def evaluate_model_genome(
    genome: List[ModelGene],
    test_cases: List[Dict[str, Any]],
    router: 'ResponseRouter'
) -> float:
    """
    Evaluate fitness of a model genome based on accuracy,
    speed and efficiency
    """
    if not test_cases:
        raise ValueError("test_cases must not be empty")

    correct = 0
    total_time = 0
    fast_responses = 0

    for test_case in test_cases:
        result = router.route_query(
            test_case['query'],
            genome,
            test_case.get('ground_truth')
        )
        
        if result['correct']:
            correct += 1
        
        total_time += result['response_time']
        
        if result['used_fast_path']:
            fast_responses += 1
    
    accuracy = correct / len(test_cases)
    speed_bonus = fast_responses / len(test_cases)
    efficiency = 1.0 / (total_time / len(test_cases))
    
    fitness = (
        accuracy * 0.6 +
        speed_bonus * 0.2 +
        efficiency * 0.2
    )
    
    return fitness

class ResponseRouter:
    """
    Routes queries through fast path, ensemble or full reasoning 
    based on confidence thresholds
    """
    def __init__(
        self,
        fast_threshold: float = 0.8,
        ensemble_threshold: float = 0.6
    ):
        self.fast_threshold = fast_threshold
        self.ensemble_threshold = ensemble_threshold
        self.response_cache = {}
        self._model_cache = {}

    def _load_gene_model(self, gene: ModelGene):
        """Load a gene's SFT/RL model, cached by path."""
        if load_sft_model is None:
            return None
        model_path = gene.rl_path or gene.sft_path
        if not model_path:
            return None
        if model_path not in self._model_cache:
            try:
                self._model_cache[model_path] = load_sft_model(model_path)
            except Exception:
                return None
        return self._model_cache[model_path]

    def _load_gene_system1(self, gene: ModelGene):
        """Load a gene's trained System 1 predictor, cached by path."""
        if load_system1 is None or not gene.system1_predictor_path:
            return None
        path = gene.system1_predictor_path
        if path not in self._model_cache:
            try:
                self._model_cache[path] = load_system1(path)
            except Exception:
                return None
        return self._model_cache[path]

    def _gene_system1_score(
        self,
        gene: ModelGene,
        query: str,
        question_type: str = "noul"
    ) -> Optional[float]:
        """
        Ask the gene's System 1 predictor whether this query matches the gene.
        Returns a probability in [0, 1], or None when no predictor / question.
        """
        predictor = self._load_gene_system1(gene)
        if predictor is None or not gene.system1_question:
            return None

        question = gene.system1_question
        effective_type = question.get("type", question_type)
        instructions = question.get("instructions", "")
        criteria = question.get("criteria")

        try:
            if effective_type == "noul":
                result = predictor.noul(query, instructions)
                return float(result.noul)
            elif effective_type == "score":
                result = predictor.score(query, instructions, criteria or [])
                return float(result.confidence)
            elif effective_type == "choice":
                result = predictor.choice(query, instructions, criteria or {})
                return float(result.confidence)
        except Exception:
            return None
        return None
    
    def route_query(
        self,
        query: str,
        genome: List[ModelGene],
        ground_truth: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Route query through system 1 fast path, 
        ensemble or system 2 reasoning
        """
        start_time = time.time()
        
        fast_response = self._try_fast_path(query, genome)
        
        if fast_response and fast_response['confidence'] > (
            self.fast_threshold
        ):
            response_time = time.time() - start_time
            
            result = {
                'response': fast_response['answer'],
                'confidence': fast_response['confidence'],
                'used_fast_path': True,
                'response_time': response_time,
                'correct': (
                    ground_truth is None or
                    self._check_correctness(
                        fast_response['answer'],
                        ground_truth
                    )
                )
            }
            if 'gene' in fast_response:
                result['gene'] = fast_response['gene']
            return result
        
        ensemble_response = self._try_ensemble(query, genome)
        
        if ensemble_response['confidence'] > (
            self.ensemble_threshold
        ):
            response_time = time.time() - start_time
            
            result = {
                'response': ensemble_response['answer'],
                'confidence': ensemble_response['confidence'],
                'used_fast_path': False,
                'used_ensemble': True,
                'response_time': response_time,
                'correct': (
                    ground_truth is None or
                    self._check_correctness(
                        ensemble_response['answer'],
                        ground_truth
                    )
                )
            }
            # Propagate honest ensemble metadata
            for key in ('gene', 'agreement', 'n_specialists', 'weights'):
                if key in ensemble_response:
                    result[key] = ensemble_response[key]
            return result
        
        full_response = self._full_reasoning(query)
        response_time = time.time() - start_time
        
        return {
            'response': full_response,
            'confidence': 0.5,
            'used_fast_path': False,
            'used_ensemble': False,
            'response_time': response_time,
            'correct': (
                ground_truth is None or
                self._check_correctness(
                    full_response,
                    ground_truth
                )
            )
        }
    
    def _gene_matches(
        self,
        query: str,
        gene: ModelGene
    ) -> tuple:
        """
        Decide whether a gene fires on a query.

        Returns (matched, score).  A gene matches when either:

        * a trained System 1 predictor says yes (primary), or
        * a legacy substring trigger pattern hits (fallback).

        The score is a probability in [0, 1].
        """
        # 1. Prefer trained System 1 predictor.
        s1_score = self._gene_system1_score(gene, query)
        if s1_score is not None:
            return True, s1_score

        # 2. Legacy substring trigger fallback.
        if gene.trigger_patterns:
            query_lower = query.lower()
            if any(pattern in query_lower for pattern in gene.trigger_patterns):
                return True, float(gene.confidence_threshold)

        return False, 0.0

    def _try_fast_path(
        self,
        query: str,
        genome: List[ModelGene]
    ) -> Optional[Dict[str, Any]]:
        """
        Fast System 1 routing: first gene whose branch fires wins.

        The branch fires when its System 1 predictor (or legacy substring
        trigger) matches the query and its score exceeds ``fast_threshold``.
        """
        for gene in genome:
            matched, score = self._gene_matches(query, gene)
            if not matched or score <= self.fast_threshold:
                continue
            if not gene.sft_path:
                continue
            loaded = self._load_gene_model(gene)
            if loaded is None:
                continue
            model, tokenizer = loaded

            response = predict_sft(
                model,
                tokenizer,
                query,
                temperature=0.1
            )

            return {
                'answer': response,
                'confidence': score,
                'gene': gene.specialization
            }

        return None
    
    def _try_ensemble(
        self,
        query: str,
        genome: List[ModelGene]
    ) -> Dict[str, Any]:
        """
        Ensemble path: every gene with a loaded specialist gets a relevance
        score from its System 1 branch (or legacy confidence threshold) and
        we pick the highest-scoring answer.

        This is still a *selection* ensemble (pick one specialist), not an
        averaging ensemble.  The reported confidence is the winning gene's
        relevance score, which is honest when the score comes from a trained
        System 1 predictor.
        """
        responses = []

        for gene in genome:
            if not (gene.sft_path or gene.rl_path):
                continue
            loaded = self._load_gene_model(gene)
            if loaded is None:
                continue

            # Relevance score: System 1 predictor if available, else legacy.
            _, score = self._gene_matches(query, gene)
            # Only let a branch vote if it actually fires above the ensemble
            # threshold.  This keeps the ensemble a true random-forest style
            # vote among confident sub-patterns.
            if score < self.ensemble_threshold:
                continue

            model, tokenizer = loaded
            response = predict_sft(
                model,
                tokenizer,
                query,
                temperature=0.3
            )

            responses.append({
                'answer': response,
                'weight': score,
                'gene': gene.specialization
            })

        if not responses:
            return {'answer': '', 'confidence': 0.0, 'gene': None}

        # Weighted selection: highest relevance score wins.
        best = max(responses, key=lambda x: x['weight'])
        winners = [r for r in responses
                   if r['answer'].strip().lower() == best['answer'].strip().lower()]
        agreement = len(winners) / len(responses)

        return {
            'answer': best['answer'],
            'confidence': best['weight'],
            'gene': best['gene'],
            'agreement': agreement,
            'n_specialists': len(responses),
            'weights': {r['gene']: r['weight'] for r in responses}
        }
    
    def _full_reasoning(
        self,
        query: str,
        model: str = "qwen3:1.7b",
        provider: str = "ollama"
    ) -> str:
        """
        Fall back to full system 2 reasoning
        """
        response = get_llm_response(
            query,
            model=model,
            provider=provider
        )
        
        return response.get('response', '')
    
    def _check_correctness(
        self,
        response: str,
        ground_truth: str
    ) -> bool:
        """
        Check if response matches ground truth
        """
        response_lower = response.lower().strip()
        truth_lower = ground_truth.lower().strip()
        
        return response_lower == truth_lower or (
            truth_lower in response_lower
        )

def create_system1_examples_for_genome(
    genome: List[ModelGene],
    labeled_queries: List[Dict[str, Any]]
) -> List[System1Example]:
    """
    Build System 1 training examples from labeled query/gene pairs.

    ``labeled_queries`` is a list like:

        [{"query": "solve 2+2", "specialization": "math"},
         {"query": "write a poem", "specialization": "creative"}]

    Each example asks, for one gene, "Should this gene fire on this query?"
    with a yes/no answer.
    """
    examples = []
    for item in labeled_queries:
        query = item.get("query", "")
        target = item.get("specialization", "general")
        for gene in genome:
            answer = 1.0 if gene.specialization == target else 0.0
            examples.append(
                System1Example(
                    state=query,
                    question_type="noul",
                    instructions=(
                        f"Should the {gene.specialization} specialist "
                        f"handle this query?"
                    ),
                    answer=answer,
                    question_name=gene.specialization,
                )
            )
    return examples


def train_genome_system1_predictors(
    genome: List[ModelGene],
    labeled_queries: List[Dict[str, Any]],
    output_dir: str = "./genome_system1",
    config: Optional[System1Config] = None,
) -> List[ModelGene]:
    """
    Train one System 1 predictor per gene for fast routing.

    Returns a *new* genome whose genes have ``system1_predictor_path`` and
    ``system1_question`` populated.  If ``train_system1`` is unavailable, the
    original genome is returned unchanged.
    """
    if train_system1 is None:
        return copy.deepcopy(genome)

    new_genome = copy.deepcopy(genome)

    # Train a single multi-question predictor so all genes share one encoder.
    examples = create_system1_examples_for_genome(new_genome, labeled_queries)
    if not examples:
        return new_genome

    config = config or System1Config(output_dir=output_dir)
    config.output_dir = output_dir
    trained_path = train_system1(examples, config=config)

    for gene in new_genome:
        gene.system1_predictor_path = trained_path
        gene.system1_question = {
            "type": "noul",
            "instructions": (
                f"Should the {gene.specialization} specialist "
                f"handle this query?"
            ),
        }

    return new_genome

