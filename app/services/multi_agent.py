from __future__ import annotations

import json

from app.llm.client import LLMClient
from app.observability.langfuse import LangfuseObserver
from app.schemas import CandidateMovie, ChatMessage, PreferenceProfile


class MultiAgentRecommendationService:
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
            name="multi-agent-orchestration",
            input={"message": message, "candidate_count": len(candidates)},
        ) as orchestration_obs:
            profile_brief = await self._preference_agent(message, history, preference_profile)
            shortlist = await self._retrieval_agent(message, candidates, profile_brief)
            final_answer = await self._critic_agent(message, shortlist, profile_brief)
            orchestration_obs.update(
                output={
                    "profile_brief": profile_brief[:300],
                    "shortlist_preview": shortlist[:300],
                    "answer_preview": final_answer[:500],
                }
            )
            return final_answer

    async def _preference_agent(
        self,
        message: str,
        history: list[ChatMessage] | None,
        preference_profile: PreferenceProfile,
    ) -> str:
        with self.observer.observation(name="agent-preference-analyst", as_type="generation") as obs:
            system_prompt = (
                "You are Preference Analyst Agent in a movie conversational recommender system. "
                "Summarize the user's intent, constraints, and taste in 4 short bullets."
            )
            user_prompt = (
                f"Latest message:\n{message}\n\n"
                f"History:\n{json.dumps([item.model_dump() for item in (history or [])], indent=2)}\n\n"
                f"Structured preference profile:\n{json.dumps(preference_profile.model_dump(), indent=2)}"
            )
            output = await self.llm_client.complete(system_prompt, user_prompt)
            obs.update(output=output)
            return output

    async def _retrieval_agent(
        self,
        message: str,
        candidates: list[CandidateMovie],
        profile_brief: str,
    ) -> str:
        with self.observer.observation(name="agent-retrieval-planner", as_type="generation") as obs:
            system_prompt = (
                "You are Candidate Selection Agent in a movie CRS. "
                "Review the retrieved candidates and pick the 3 strongest matches. "
                "Only use the provided candidates. Explain your selection briefly."
            )
            user_prompt = (
                f"User message:\n{message}\n\n"
                f"Profile brief:\n{profile_brief}\n\n"
                f"Retrieved candidates:\n{json.dumps([item.model_dump() for item in candidates], indent=2)}"
            )
            output = await self.llm_client.complete(system_prompt, user_prompt)
            obs.update(output=output)
            return output

    async def _critic_agent(
        self,
        message: str,
        shortlist: str,
        profile_brief: str,
    ) -> str:
        with self.observer.observation(name="agent-critic", as_type="generation") as obs:
            system_prompt = (
                "You are Final Recommendation Agent in a multi-agent movie CRS. "
                "Produce the final user-facing answer. "
                "Recommend exactly 3 movies if possible, keep it concise, and ensure the answer follows the user's current intent."
            )
            user_prompt = (
                f"User message:\n{message}\n\n"
                f"Preference summary:\n{profile_brief}\n\n"
                f"Candidate selection notes:\n{shortlist}"
            )
            output = await self.llm_client.complete(system_prompt, user_prompt)
            obs.update(output=output)
            return output

    def _fallback_answer(self, candidates: list[CandidateMovie]) -> str:
        if not candidates:
            return "I could not find a strong multi-agent recommendation from the candidate pool."
        lines = ["Multi-agent mode fallback recommendations:"]
        for candidate in candidates[:3]:
            lines.append(f"- {candidate.title}: selected from the strongest retrieved candidates.")
        return "\n".join(lines)
