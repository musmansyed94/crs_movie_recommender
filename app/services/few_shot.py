from __future__ import annotations

import json

from app.llm.client import LLMClient
from app.observability.langfuse import LangfuseObserver
from app.schemas import CandidateMovie, ChatMessage, PreferenceProfile


FEW_SHOT_EXAMPLES = [
    {
        "user_request": "I liked epic fantasy movies with strong characters, but I do not want anything childish.",
        "preference_summary": {
            "liked_titles": ["The Fellowship of the Ring"],
            "disliked_titles": [],
            "preferred_genres": ["fantasy"],
            "avoided_genres": [],
            "desired_attributes": ["epic", "serious", "character-driven"],
            "hard_constraints": ["childish"],
        },
        "candidate_titles": ["The Lord of the Rings: The Return of the King", "Excalibur", "Legend"],
        "assistant_answer": (
            "You might enjoy The Lord of the Rings: The Return of the King, Excalibur, and Legend. "
            "They fit the epic fantasy tone, lean more serious than childish, and stay aligned with strong character-driven storytelling."
        ),
    },
    {
        "user_request": "Recommend a polished classic movie similar to White Christmas.",
        "preference_summary": {
            "liked_titles": ["White Christmas"],
            "disliked_titles": [],
            "preferred_genres": [],
            "avoided_genres": [],
            "desired_attributes": ["classic", "cozy"],
            "hard_constraints": [],
        },
        "candidate_titles": ["Holiday Inn", "Easter Parade", "Meet Me in St. Louis"],
        "assistant_answer": (
            "A strong set of classic follow-ups would be Holiday Inn, Easter Parade, and Meet Me in St. Louis. "
            "Each keeps the polished, warm, classic-Hollywood feel that makes White Christmas appealing."
        ),
    },
]


class FewShotRecommendationService:
    def __init__(self, llm_client: LLMClient, observer: LangfuseObserver) -> None:
        self.llm_client = llm_client
        self.observer = observer

    async def generate_answer(
        self,
        message: str,
        history: list[ChatMessage] | None,
        preference_profile: PreferenceProfile,
        candidates: list[CandidateMovie],
    ) -> str:
        if not self.llm_client.enabled:
            return self._fallback_answer(candidates)

        with self.observer.observation(
            name="few-shot-generation",
            as_type="generation",
            model=self.llm_client.model,
            input={"message": message, "candidate_count": len(candidates)},
        ) as obs:
            system_prompt = (
                "You are a few-shot movie conversational recommender. "
                "Learn the response style and decision pattern from the examples, then answer the new request. "
                "Recommend only from the provided candidate movies."
            )
            examples_text = json.dumps(FEW_SHOT_EXAMPLES, indent=2)
            user_prompt = (
                f"Few-shot examples:\n{examples_text}\n\n"
                f"Current preference summary:\n{json.dumps(preference_profile.model_dump(), indent=2)}\n\n"
                f"Conversation history:\n{json.dumps([item.model_dump() for item in (history or [])], indent=2)}\n\n"
                f"Current user request:\n{message}\n\n"
                f"Candidate movies:\n{json.dumps([item.model_dump() for item in candidates], indent=2)}\n\n"
                "Recommend exactly 3 movies when possible. Explain them briefly in a natural conversational style."
            )
            output = await self.llm_client.complete(system_prompt, user_prompt)
            obs.update(output=output)
            return output

    def _fallback_answer(self, candidates: list[CandidateMovie]) -> str:
        if not candidates:
            return "I could not find a strong few-shot recommendation from the candidate pool."
        lines = ["Few-shot mode fallback recommendations:"]
        for candidate in candidates[:3]:
            lines.append(f"- {candidate.title}: selected as a plausible in-context match.")
        return "\n".join(lines)
