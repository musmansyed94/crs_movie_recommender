from __future__ import annotations

import logging
from statistics import mean

from app.config import settings
from app.logging import configure_logging, log_progress
from app.schemas import ScoringWeights
from app.services.feedback_store import FeedbackStore
from app.services.scorer_config import save_scoring_weights


logger = logging.getLogger(__name__)


def optimize_from_feedback() -> ScoringWeights:
    store = FeedbackStore(str(settings.feedback_path))
    log_progress(logger, "loading_feedback_for_optimization", 20, feedback_path=str(settings.feedback_path))
    rows = store.list_all()
    if not rows:
        log_progress(logger, "no_feedback_found_using_default_weights", 100, feedback_records=0)
        return ScoringWeights(
            current_intent_weight=settings.current_intent_weight,
            retrieval_relevance_weight=settings.retrieval_relevance_weight,
            history_personalization_weight=settings.history_personalization_weight,
            negative_tag_penalty=settings.negative_tag_penalty,
        )

    rag_ratings = [row["rating"] for row in rows if row.get("mode") == "rag"]
    multi_agent_ratings = [row["rating"] for row in rows if row.get("mode") == "multi_agent"]
    avg_rating = mean(row["rating"] for row in rows)
    log_progress(
        logger,
        "optimizing_scoring_weights",
        70,
        feedback_records=len(rows),
        rag_feedback=len(rag_ratings),
        multi_agent_feedback=len(multi_agent_ratings),
        average_rating=avg_rating,
    )

    current_intent = 0.6 + max(0.0, avg_rating - 3.0) * 0.03
    retrieval_weight = 0.3 + max(0.0, (mean(rag_ratings) if rag_ratings else avg_rating) - 3.0) * 0.02
    personalization_weight = 0.1 + max(0.0, (mean(multi_agent_ratings) if multi_agent_ratings else avg_rating) - 3.0) * 0.02
    total = current_intent + retrieval_weight + personalization_weight

    return ScoringWeights(
        current_intent_weight=current_intent / total,
        retrieval_relevance_weight=retrieval_weight / total,
        history_personalization_weight=personalization_weight / total,
        negative_tag_penalty=max(0.05, settings.negative_tag_penalty - max(0.0, avg_rating - 3.0) * 0.02),
    )


def main() -> None:
    configure_logging(settings.log_level, settings.log_file_path)
    log_progress(logger, "weight_optimization_started", 0, scorer_config_path=str(settings.scorer_config_path))
    weights = optimize_from_feedback()
    save_scoring_weights(str(settings.scorer_config_path), weights)
    log_progress(logger, "weight_optimization_completed", 100, scorer_config_path=str(settings.scorer_config_path))
    print(weights.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
