from __future__ import annotations

import argparse
import json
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


def build_recommendation_service() -> RecommendationService:
    retriever = HybridRetriever(
        docs_path=settings.retrieval_docs_path,
        embedding_model_name=settings.embedding_model_name,
        index_dir=settings.index_dir,
        dense_weight=settings.dense_retrieval_weight,
        sparse_weight=settings.sparse_retrieval_weight,
    )
    return RecommendationService(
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


def analyze_errors(limit: int | None, misses: int, top_k: int) -> list[dict[str, object]]:
    service = build_recommendation_service()
    examples = [EvaluationExample(**row) for row in read_jsonl(settings.evaluation_path)]
    if limit is not None:
        examples = examples[:limit]

    failures: list[dict[str, object]] = []
    for index, example in enumerate(examples, start=1):
        if index == 1 or index % max(1, len(examples) // 5) == 0:
            progress = min(95, int((index / max(1, len(examples))) * 100))
            log_progress(logger, "error_analysis_in_progress", progress, processed=index, total_examples=len(examples))

        history = [ChatMessage(role="user", content=item) for item in example.history_messages if item]
        user_profile = service.user_profile_store.get(example.user_id)
        preference_profile = service.build_preference_profile(example.query, history, user_profile)
        disliked_titles = service._titles_from_item_ids(example.disliked_item_ids)  # noqa: SLF001
        for title in disliked_titles:
            if title not in preference_profile.excluded_titles:
                preference_profile.excluded_titles.append(title)

        candidates = service.rank_candidates(
            message=example.query,
            preference_profile=preference_profile,
            user_profile=user_profile,
            excluded_titles={title.lower().strip() for title in preference_profile.excluded_titles},
            top_k=top_k,
        )
        ranked_ids = [candidate.item_id for candidate in candidates]
        if any(item_id in ranked_ids[:top_k] for item_id in example.relevant_item_ids):
            continue

        failures.append(
            {
                "user_id": example.user_id,
                "conversation_id": example.conversation_id,
                "query": example.query,
                "history_messages": example.history_messages,
                "liked_titles": service._titles_from_item_ids(example.liked_item_ids),  # noqa: SLF001
                "disliked_titles": disliked_titles,
                "expected_titles": service._titles_from_item_ids(example.relevant_item_ids),  # noqa: SLF001
                "preference_profile": preference_profile.model_dump(),
                "top_predictions": [
                    {
                        "title": candidate.title,
                        "item_id": candidate.item_id,
                        "score": round(candidate.score, 4),
                        "retrieval_score": round(candidate.retrieval_score, 4),
                        "intent_score": round(candidate.intent_score, 4),
                        "personalization_score": round(candidate.personalization_score, 4),
                        "tags": candidate.tags,
                        "genres": candidate.metadata.get("genres", []),
                        "recommended_from_like_titles": candidate.metadata.get("recommended_from_like_titles", []),
                        "recommended_away_from_titles": candidate.metadata.get("recommended_away_from_titles", []),
                    }
                    for candidate in candidates[:top_k]
                ],
            }
        )
        if len(failures) >= misses:
            break

    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect recommendation misses from the offline evaluation set.")
    parser.add_argument("--limit", type=int, default=100, help="Inspect only the first N evaluation examples.")
    parser.add_argument("--misses", type=int, default=10, help="Print up to N failed examples.")
    parser.add_argument("--top-k", type=int, default=5, help="Treat a hit as present in the top K predictions.")
    parser.add_argument(
        "--output",
        type=str,
        default="pretty",
        choices=("pretty", "json"),
        help="Render the report as readable text or JSON.",
    )
    args = parser.parse_args()

    configure_logging(settings.log_level, settings.log_file_path)
    log_progress(
        logger,
        "error_analysis_started",
        0,
        evaluation_path=str(settings.evaluation_path),
        limit=args.limit,
        misses=args.misses,
        top_k=args.top_k,
    )
    failures = analyze_errors(limit=args.limit, misses=args.misses, top_k=args.top_k)

    if args.output == "json":
        print(json.dumps(failures, ensure_ascii=False, indent=2))
    else:
        if not failures:
            print("No misses found in the inspected sample.")
        for index, failure in enumerate(failures, start=1):
            print(f"\n=== Miss {index} ===")
            print(f"User: {failure['user_id']}  Conversation: {failure['conversation_id']}")
            print(f"Query: {failure['query']}")
            if failure["history_messages"]:
                print("History:")
                for line in failure["history_messages"]:
                    print(f"- {line}")
            print(f"Expected: {', '.join(failure['expected_titles']) or 'unknown'}")
            print(f"Liked: {', '.join(failure['liked_titles']) or 'none'}")
            print(f"Disliked: {', '.join(failure['disliked_titles']) or 'none'}")
            print("Top predictions:")
            for candidate in failure["top_predictions"]:
                print(
                    "- "
                    f"{candidate['title']} "
                    f"(score={candidate['score']}, retrieval={candidate['retrieval_score']}, "
                    f"intent={candidate['intent_score']}, personalization={candidate['personalization_score']})"
                )
                print(f"  genres={candidate['genres']}, tags={candidate['tags']}")
                print(f"  recommended_from_like_titles={candidate['recommended_from_like_titles']}")
                print(f"  recommended_away_from_titles={candidate['recommended_away_from_titles']}")

    log_progress(logger, "error_analysis_completed", 100, failures=len(failures))


if __name__ == "__main__":
    main()
