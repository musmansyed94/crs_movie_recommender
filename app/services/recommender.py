from __future__ import annotations

import json
import re
from typing import AsyncIterator

from app.llm.client import LLMClient
from app.observability.langfuse import LangfuseObserver
from app.retrieval.index import HybridRetriever
from app.schemas import (
    CandidateMovie,
    ChatMessage,
    PreferenceProfile,
    RecommendationRequest,
    RecommendationResult,
    ScoringWeights,
    UserProfileRecord,
)
from app.services.few_shot import FewShotRecommendationService
from app.services.multi_agent import MultiAgentRecommendationService
from app.services.preference_extractor import PreferenceExtractor
from app.services.user_profiles import UserProfileStore


STOPWORDS = {
    "a",
    "an",
    "and",
    "any",
    "but",
    "for",
    "from",
    "give",
    "like",
    "make",
    "me",
    "movie",
    "movies",
    "please",
    "recommend",
    "something",
    "that",
    "the",
    "this",
    "want",
    "with",
}

FORMAT_NOISE = {
    "vhs",
    "dvd",
    "blu",
    "bluray",
    "blu-ray",
    "edition",
    "disc",
    "extended",
    "collection",
    "season",
    "complete",
    "series",
    "widescreen",
    "unrated",
    "version",
}


class RecommendationService:
    def __init__(
        self,
        retriever: HybridRetriever,
        preference_extractor: PreferenceExtractor,
        user_profile_store: UserProfileStore,
        llm_client: LLMClient,
        observer: LangfuseObserver,
        default_top_k: int,
        rerank_k: int,
        scoring_weights: ScoringWeights,
    ) -> None:
        self.retriever = retriever
        self.preference_extractor = preference_extractor
        self.user_profile_store = user_profile_store
        self.llm_client = llm_client
        self.observer = observer
        self.few_shot_service = FewShotRecommendationService(llm_client=llm_client, observer=observer)
        self.multi_agent_service = MultiAgentRecommendationService(llm_client=llm_client, observer=observer)
        self.default_top_k = default_top_k
        self.rerank_k = rerank_k
        self.scoring_weights = scoring_weights

    async def recommend(self, request: RecommendationRequest) -> RecommendationResult:
        with self.observer.observation(
            name="recommendation-request",
            input={
                "message": request.message,
                "user_id": request.user_id,
                "top_k": request.top_k,
                "history_length": len(request.history or []),
            },
        ) as request_obs:
            user_profile = self.user_profile_store.get(request.user_id)
            preference_profile = self.build_preference_profile(request.message, request.history, user_profile)
            with self.observer.observation(
                name="candidate-retrieval",
                input={"message": request.message, "user_id": request.user_id},
            ) as retrieval_obs:
                candidates = self.rank_candidates(
                    message=request.message,
                    preference_profile=preference_profile,
                    user_profile=user_profile,
                    excluded_titles={title.lower().strip() for title in preference_profile.excluded_titles},
                    top_k=request.top_k or self.default_top_k,
                )
                retrieval_obs.update(
                    output={
                        "candidate_titles": [item.title for item in candidates],
                        "candidate_count": len(candidates),
                    }
                )
            answer = await self._generate_answer(preference_profile, request.history, request.message, candidates)
            if request.mode == "few_shot":
                answer = await self.few_shot_service.generate_answer(
                    message=request.message,
                    history=request.history,
                    preference_profile=preference_profile,
                    candidates=candidates,
                )
            if request.mode == "multi_agent":
                answer = await self.multi_agent_service.generate_answer(
                    message=request.message,
                    history=request.history,
                    preference_profile=preference_profile,
                    candidates=candidates,
                )
            request_obs.update(
                output={
                    "answer_preview": answer[:500],
                    "candidate_titles": [item.title for item in candidates],
                    "mode": request.mode,
                }
            )
            return RecommendationResult(
                preference_profile=preference_profile,
                candidates=candidates,
                answer=answer,
            )

    async def stream_recommendation(self, request: RecommendationRequest) -> AsyncIterator[str]:
        result = await self.recommend(request)
        if not self.llm_client.enabled:
            yield result.answer
            return
        if request.mode in {"few_shot", "multi_agent"}:
            yield result.answer
            return

        system_prompt, user_prompt = self._build_generation_prompts(
            preference_profile=result.preference_profile,
            history=request.history,
            message=request.message,
            candidates=result.candidates,
        )
        async for chunk in self.llm_client.stream(system_prompt, user_prompt):
            yield chunk

    def build_preference_profile(
        self,
        message: str,
        history: list[ChatMessage] | None,
        user_profile: UserProfileRecord | None,
    ) -> PreferenceProfile:
        request_profile = self.preference_extractor.extract(message=message, history=history or [])
        if not user_profile:
            return request_profile

        liked_titles = list(request_profile.liked_titles)
        disliked_titles = list(request_profile.disliked_titles)
        excluded_titles = list(request_profile.excluded_titles)

        dataset_likes = self._titles_from_item_ids([item for convo in user_profile.conversations for item in convo.user_likes])
        dataset_dislikes = self._titles_from_item_ids([item for convo in user_profile.conversations for item in convo.user_dislikes])

        for title in dataset_likes:
            if title not in liked_titles:
                liked_titles.append(title)
        for title in dataset_dislikes:
            if title not in disliked_titles:
                disliked_titles.append(title)
            if title not in excluded_titles:
                excluded_titles.append(title)

        request_profile.liked_titles = liked_titles
        request_profile.disliked_titles = disliked_titles
        request_profile.excluded_titles = excluded_titles
        return request_profile

    def rank_candidates(
        self,
        message: str,
        preference_profile: PreferenceProfile,
        user_profile: UserProfileRecord | None,
        excluded_titles: set[str],
        top_k: int,
    ) -> list[CandidateMovie]:
        query = self._build_personalized_query(message, preference_profile)
        candidates = self.retriever.recommend_candidates(query=query, excluded_titles=excluded_titles, top_k=max(top_k * 3, 20))
        blocked_titles = {
            _normalize_title(title)
            for title in (
                preference_profile.liked_titles
                + preference_profile.disliked_titles
                + preference_profile.excluded_titles
            )
            if title.strip()
        }

        scored: list[CandidateMovie] = []
        for candidate in candidates:
            normalized_candidate = _normalize_title(candidate.title)
            if normalized_candidate in blocked_titles:
                continue
            intent_score = self._score_current_intent(candidate, message, preference_profile)
            retrieval_score = max(candidate.retrieval_score, 0.0)
            personalization_score = self._score_user_history(candidate, user_profile)
            quality_bonus = self._quality_bonus(candidate)
            penalty = self._constraint_penalty(candidate, preference_profile)

            candidate.intent_score = intent_score
            candidate.personalization_score = personalization_score
            candidate.score = (
                self.current_intent_weight * intent_score
                + self.retrieval_relevance_weight * retrieval_score
                + self.history_personalization_weight * personalization_score
                + quality_bonus
                - penalty
            )
            if candidate.score > 0:
                scored.append(candidate)

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[: self.rerank_k]

    def _build_personalized_query(self, message: str, preference_profile: PreferenceProfile) -> str:
        parts = [message, preference_profile.free_text_summary]
        if preference_profile.preferred_genres:
            parts.append("preferred genres " + ", ".join(preference_profile.preferred_genres))
        if preference_profile.desired_attributes:
            parts.append("desired attributes " + ", ".join(preference_profile.desired_attributes))
        if preference_profile.hard_constraints:
            parts.append("avoid " + ", ".join(preference_profile.hard_constraints))
        if preference_profile.liked_titles:
            seed_titles = ", ".join(preference_profile.liked_titles[:3])
            parts.append("users who liked " + seed_titles)
            parts.append("reference titles " + seed_titles)
        if preference_profile.disliked_titles:
            parts.append("avoid titles like " + ", ".join(preference_profile.disliked_titles[:3]))
        return " ".join(part for part in parts if part)

    def _score_current_intent(self, candidate: CandidateMovie, message: str, preference_profile: PreferenceProfile) -> float:
        score = 0.0
        candidate_text = self._candidate_search_text(candidate)
        lowered_message = message.lower()

        for title in preference_profile.liked_titles:
            title_key = title.lower()
            if title_key in lowered_message:
                if title_key in candidate_text:
                    score += 0.45
                elif any(title_key in related.lower() for related in candidate.related_titles):
                    score += 0.25
                elif any(
                    title_key in related.lower() and candidate.metadata.get("recommended_from_like_support", {}).get(related, 0) >= 2
                    for related in candidate.metadata.get("recommended_from_like_titles", [])
                ):
                    score += 0.35

        for genre in preference_profile.preferred_genres:
            if genre.lower() in candidate_text:
                score += 0.25
        for attribute in preference_profile.desired_attributes:
            if attribute.lower() in candidate_text:
                score += 0.18
        for disliked in preference_profile.disliked_titles:
            disliked_key = disliked.lower()
            if disliked_key == candidate.title.lower():
                score -= 1.0
            if any(
                disliked_key in item.lower() and candidate.metadata.get("recommended_away_from_support", {}).get(item, 0) >= 2
                for item in candidate.metadata.get("recommended_away_from_titles", [])
            ):
                score += 0.1

        for token in _meaningful_tokens(message):
            if token in candidate_text:
                score += 0.015
        return max(score, 0.0)

    def _score_user_history(self, candidate: CandidateMovie, user_profile: UserProfileRecord | None) -> float:
        if not user_profile:
            return 0.0

        liked_item_ids = {item_id for conversation in user_profile.conversations for item_id in conversation.user_likes}
        disliked_item_ids = {item_id for conversation in user_profile.conversations for item_id in conversation.user_dislikes}

        score = 0.0
        if candidate.item_id in user_profile.user_might_like:
            score += 1.0
        if candidate.item_id in user_profile.history_interaction:
            score -= 0.45
        if candidate.item_id in disliked_item_ids:
            score -= 1.0

        known_liked_titles = {
            self.retriever.doc_lookup[item_id].title.lower()
            for item_id in liked_item_ids
            if item_id in self.retriever.doc_lookup
        }
        collaborative_titles = {title.lower() for title in candidate.metadata.get("recommended_from_like_titles", [])}
        score += 0.2 * len(known_liked_titles & collaborative_titles)
        return max(score, 0.0)

    def _constraint_penalty(self, candidate: CandidateMovie, preference_profile: PreferenceProfile) -> float:
        penalty = 0.0
        candidate_text = self._candidate_search_text(candidate)
        if "disliked_by_some_users" in candidate.tags:
            penalty += self.negative_tag_penalty
        for item in preference_profile.avoided_genres + preference_profile.hard_constraints:
            if item.lower() in candidate_text:
                penalty += 0.35
        return penalty

    def _quality_bonus(self, candidate: CandidateMovie) -> float:
        positive_mentions = float(candidate.metadata.get("positive_mentions", 0))
        negative_mentions = float(candidate.metadata.get("negative_mentions", 0))
        popularity = float(candidate.metadata.get("popularity", 0))
        positive_bonus = min(0.15, (positive_mentions * 0.04) + (popularity * 0.01))
        negative_penalty = min(0.12, negative_mentions * 0.03)
        return positive_bonus - negative_penalty

    def _candidate_search_text(self, candidate: CandidateMovie) -> str:
        metadata = candidate.metadata
        return " ".join(
            [
                candidate.title,
                candidate.text,
                " ".join(candidate.related_titles),
                " ".join(metadata.get("genres", [])),
                " ".join(metadata.get("lexical_hints", [])),
                " ".join(metadata.get("recommended_from_like_titles", [])),
                " ".join(metadata.get("recommended_away_from_titles", [])),
            ]
        ).lower()

    def _titles_from_item_ids(self, item_ids: list[str]) -> list[str]:
        titles: list[str] = []
        seen: set[str] = set()
        for item_id in item_ids:
            doc = self.retriever.doc_lookup.get(item_id)
            if not doc:
                continue
            key = doc.title.lower()
            if key in seen:
                continue
            seen.add(key)
            titles.append(doc.title)
        return titles

    async def _generate_answer(
        self,
        preference_profile: PreferenceProfile,
        history: list[ChatMessage] | None,
        message: str,
        candidates: list[CandidateMovie],
    ) -> str:
        if not self.llm_client.enabled:
            return self._fallback_answer(preference_profile, candidates)
        system_prompt, user_prompt = self._build_generation_prompts(preference_profile, history, message, candidates)
        with self.observer.observation(
            name="llm-generation",
            as_type="generation",
            model=self.llm_client.model,
            input={"message": message, "candidate_count": len(candidates)},
        ) as generation_obs:
            answer = await self.llm_client.complete(system_prompt, user_prompt)
            generation_obs.update(output=answer)
            return answer

    def _build_generation_prompts(
        self,
        preference_profile: PreferenceProfile,
        history: list[ChatMessage] | None,
        message: str,
        candidates: list[CandidateMovie],
    ) -> tuple[str, str]:
        system_prompt = (
            "You are a movie conversational recommender system. "
            "Recommend only from the retrieved candidates. "
            "Respect this ranking policy: current intent first, retrieval evidence second, user history third. "
            "Hard constraints and dislikes override all softer signals."
        )
        history_payload = [{"role": item.role, "content": item.content} for item in (history or [])]
        user_prompt = (
            f"Preference profile:\n{json.dumps(preference_profile.model_dump(), indent=2)}\n\n"
            f"History:\n{json.dumps(history_payload, indent=2)}\n\n"
            f"Latest message:\n{message}\n\n"
            f"Candidates:\n{json.dumps([item.model_dump() for item in candidates], indent=2)}\n\n"
            "Recommend exactly 3 movies when possible. "
            "Explain each in one sentence. "
            "If no good match exists, say so briefly."
        )
        return system_prompt, user_prompt

    def _fallback_answer(self, preference_profile: PreferenceProfile, candidates: list[CandidateMovie]) -> str:
        if not candidates:
            return "I could not find a strong recommendation that fits the current request and constraints."
        lines = ["Based on your current request and profile, here are grounded recommendations:"]
        for candidate in candidates[:3]:
            reason = "it ranked highly on current intent and retrieval evidence"
            if preference_profile.desired_attributes:
                reason = f"it aligns with the requested tone: {', '.join(preference_profile.desired_attributes)}"
            if preference_profile.liked_titles:
                reason += f", while staying close to {preference_profile.liked_titles[0]}"
            lines.append(f"- {candidate.title}: {reason}.")
        return "\n".join(lines)

    @property
    def current_intent_weight(self) -> float:
        return self.scoring_weights.current_intent_weight

    @property
    def retrieval_relevance_weight(self) -> float:
        return self.scoring_weights.retrieval_relevance_weight

    @property
    def history_personalization_weight(self) -> float:
        return self.scoring_weights.history_personalization_weight

    @property
    def negative_tag_penalty(self) -> float:
        return self.scoring_weights.negative_tag_penalty


def _meaningful_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", text.lower())
    seen: set[str] = set()
    result: list[str] = []
    for token in tokens:
        if token in STOPWORDS or token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result


def _normalize_title(title: str) -> str:
    normalized = title.lower().replace("&amp;", "and")
    normalized = re.sub(r"\[[^\]]*\]|\([^\)]*\)", " ", normalized)
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    tokens = [token for token in normalized.split() if token not in FORMAT_NOISE]
    return " ".join(tokens)
