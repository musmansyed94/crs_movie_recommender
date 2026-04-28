from __future__ import annotations

from openai import AsyncOpenAI


class LLMClient:
    def __init__(self, api_key: str | None, model: str) -> None:
        self.model = model
        self.client = AsyncOpenAI(api_key=api_key) if api_key else None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        if not self.client:
            raise RuntimeError("LLM client is not configured. Set OPENAI_API_KEY.")

        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    async def stream(self, system_prompt: str, user_prompt: str):
        if not self.client:
            raise RuntimeError("LLM client is not configured. Set OPENAI_API_KEY.")

        stream = await self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if delta:
                yield delta
