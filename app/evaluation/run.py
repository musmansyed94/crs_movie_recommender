from __future__ import annotations

import argparse
from collections import defaultdict
import logging

from app.config import settings
from app.data.loaders import read_jsonl
from app.llm.client import LLMClient
from app.logging import configure_logging, log_progress
from app.observability.langfuse import LangfuseObserver
from app.retrieval.index import HybridRetriever
from app.schemas import ChatMessage, EvaluationExample, ScoringWeights
from app.services.preference_extractor import PreferenceExtractor
from app.services.recommender import RecommendationService
from app.services.user_profiles import UserProfileStore


logger = logging.getLogger(__name__)


def evaluate(limit: int | None = None) -> dict[str, float]:
    retriever = HybridRetriever(
        docs_path=settings.retrieval_docs_path,
        embedding_model_name=settings.embedding_model_name,
        index_dir=settings.index_dir,
        dense_weight=settings.dense_retrieval_weight,
        sparse_weight=settings.sparse_retrieval_weight,
    )
    recommender = RecommendationService(
        retriever=retriever,
        preference_extractor=PreferenceExtractor(),
        user_profile_store=UserProfileStore(str(settings.users_path)),
        llm_client=LLMClient(api_key=None, model=settings.openai_model),
        observer=LangfuseObserver(enabled=False),
        default_top_k=settings.top_k,
        rerank_k=settings.rerank_k,
        scoring_weights=ScoringWeights(
            current_intent_weight=settings.current_intent_weight,
            retrieval_relevance_weight=settings.retrieval_relevance_weight,
            history_personalization_weight=settings.history_personalization_weight,
            negative_tag_penalty=settings.negative_tag_penalty,
        ),
    )

    examples = [EvaluationExample(**row) for row in read_jsonl(settings.evaluation_path)]
    if limit is not None:
        examples = examples[:limit]

    hits_at_k = defaultdict(int)
    recall_at_k = defaultdict(float)
    reciprocal_rank_total = 0.0
    total = 0

    for example in examples:
        total += 1
        if total == 1 or total % max(1, len(examples) // 5) == 0:
            progress = min(95, int((total / max(1, len(examples))) * 100))
            log_progress(logger, "evaluation_in_progress", progress, processed=total, total_examples=len(examples))

        history = [ChatMessage(role="user", content=item) for item in example.history_messages if item]
        user_profile = recommender.user_profile_store.get(example.user_id)
        preference_profile = recommender.build_preference_profile(example.query, history, user_profile)
        preference_profile.excluded_titles.extend(
            recommender._titles_from_item_ids(example.disliked_item_ids)  # noqa: SLF001
        )
        candidates = recommender.rank_candidates(
            message=example.query,
            preference_profile=preference_profile,
            user_profile=user_profile,
            excluded_titles={title.lower().strip() for title in preference_profile.excluded_titles},
            top_k=10,
        )

        ranked_item_ids = [item.item_id for item in candidates]
        relevant_ids = set(example.relevant_item_ids)
        for cutoff in (1, 3, 5, 10):
            top_items = ranked_item_ids[:cutoff]
            hit = any(item_id in top_items for item_id in relevant_ids)
            if hit:
                hits_at_k[cutoff] += 1
            recall_at_k[cutoff] += (
                len(relevant_ids.intersection(top_items)) / len(relevant_ids) if relevant_ids else 0.0
            )

        for rank, item_id in enumerate(ranked_item_ids, start=1):
            if item_id in relevant_ids:
                reciprocal_rank_total += 1.0 / rank
                break

    metrics = {f"hit_rate@{cutoff}": hits_at_k[cutoff] / total if total else 0.0 for cutoff in (1, 3, 5, 10)}
    metrics.update({f"recall@{cutoff}": recall_at_k[cutoff] / total if total else 0.0 for cutoff in (1, 3, 5, 10)})
    metrics["mrr"] = reciprocal_rank_total / total if total else 0.0
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline recommendation evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N examples.")
    args = parser.parse_args()

    configure_logging(settings.log_level, settings.log_file_path)
    log_progress(
        logger,
        "evaluation_started",
        0,
        evaluation_path=str(settings.evaluation_path),
        limit=args.limit,
    )
    metrics = evaluate(limit=args.limit)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    log_progress(logger, "evaluation_completed", 100, metrics=metrics, limit=args.limit)


if __name__ == "__main__":
    main()
