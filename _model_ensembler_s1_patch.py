"""Integration helpers for npcpy System 1 decision methods into ModelGene / ResponseRouter.

The model ensembler is a random forest of model decision trees: each gene is a
branch that decides whether to fire on an input.  npcpy's system1 modules
provide fast, calibrated, local or hosted decision predictors, so a gene can
use a trained system1 model as its trigger instead of hand-written substrings.
"""
from typing import Any, Dict, List, Optional

try:
    from npcpy.ft.system1 import load_system1, choice, noul, score
    _SYSTEM1_AVAILABLE = True
except Exception:
    load_system1 = choice = noul = score = None
    _SYSTEM1_AVAILABLE = False

try:
    from npcpy.gen.decision import decision_choice
    _DECISION_AVAILABLE = True
except Exception:
    decision_choice = None
    _DECISION_AVAILABLE = False


def system1_available() -> bool:
    return _SYSTEM1_AVAILABLE


def _load_predictor(path: str):
    if not _SYSTEM1_AVAILABLE:
        raise ImportError("npcpy.ft.system1 is not available")
    return load_system1(path)


def _ask_predictor(predictor: Any, question: Dict[str, Any], state: Any) -> Dict[str, Any]:
    """Ask a single question of a loaded System1Predictor.

    Returns a normalized dict with at least 'answer', 'confidence',
    'probabilities' and 'type'.
    """
    qtype = (question.get("type") or "choice").lower()
    instructions = question.get("instructions", "")
    criteria = question.get("criteria")

    if qtype == "choice":
        result = choice(state, instructions, criteria, predictor=predictor, question_name=question.get("name", "default"))
        return {
            "type": "choice",
            "answer": result.choice,
            "confidence": float(getattr(result, "confidence", 0.0) or 0.0),
            "probabilities": dict(getattr(result, "probabilities", {}) or {}),
        }
    if qtype == "noul":
        result = noul(state, instructions, predictor=predictor, question_name=question.get("name", "default"))
        return {
            "type": "noul",
            "answer": "yes" if (getattr(result, "noul", 0.0) or 0.0) > 0.5 else "no",
            "confidence": float(getattr(result, "noul", 0.0) or 0.0),
            "probabilities": dict(getattr(result, "probabilities", {}) or {}),
        }
    if qtype == "score":
        result = score(state, instructions, criteria, predictor=predictor, question_name=question.get("name", "default"))
        return {
            "type": "score",
            "answer": str(int(round(getattr(result, "score", 0.0) or 0.0))),
            "confidence": float(getattr(result, "confidence", 0.0) or 0.0),
            "probabilities": dict(getattr(result, "probabilities", {}) or {}),
        }
    raise ValueError(f"Unsupported system1 question type: {qtype}")


def ask_gene_system1(
    gene: Any,
    query: Any,
    predictor_cache: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Use a gene's trained system1 predictor to decide whether to fire.

    Returns None if the gene has no system1 predictor or if it cannot be
    loaded.  Otherwise returns a dict with the decision answer, confidence and
    probabilities.
    """
    path = getattr(gene, "system1_predictor_path", None)
    question = getattr(gene, "system1_question", None)
    if not path or not question:
        return None

    if path not in predictor_cache:
        try:
            predictor_cache[path] = _load_predictor(path)
        except Exception:
            return None

    predictor = predictor_cache.get(path)
    if predictor is None:
        return None

    try:
        return _ask_predictor(predictor, question, query)
    except Exception:
        return None


def evaluate_system1_confidence(
    results: List[Dict[str, Any]],
    genes: List[Any],
) -> Optional[Dict[str, Any]]:
    """Pick the specialist gene with the highest system1 decision confidence.

    This is the ensemble layer over the forest of system1 decision trees:
    every gene that has a working predictor votes with its confidence, and the
    highest-confidence answer wins.  The reported confidence is honest: it is
    the winner's own system1 confidence, not an average of unrelated weights.
    """
    if not results:
        return None

    best_idx = max(range(len(results)), key=lambda i: results[i]["confidence"])
    best = results[best_idx]
    gene = genes[best_idx]

    # Agreement: how many other genes returned the same answer as the winner.
    winners = [r for r in results if r["answer"].strip().lower() == best["answer"].strip().lower()]
    agreement = len(winners) / len(results)

    return {
        "answer": best["answer"],
        "confidence": best["confidence"],
        "gene": gene.specialization,
        "agreement": agreement,
        "n_specialists": len(results),
        "weights": {gene.specialization: r["confidence"] for r, gene in zip(results, genes)},
        "probabilities": best.get("probabilities", {}),
        "decision_type": best.get("type", "choice"),
    }
