from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod

from app.schemas import ChatMessage


logger = logging.getLogger(__name__)


class SessionStore(ABC):
    @abstractmethod
    def get_or_create_session_id(self, session_id: str | None) -> str: ...

    @abstractmethod
    def get_history(self, session_id: str) -> list[ChatMessage]: ...

    @abstractmethod
    def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None: ...

    @abstractmethod
    def clear(self, session_id: str) -> None: ...


class InMemorySessionStore(SessionStore):
    def __init__(self, max_turns: int = 10, default_session_id: str = "YOUR_SESSION_ID") -> None:
        self.max_turns = max_turns
        self.default_session_id = default_session_id
        self._sessions: dict[str, list[ChatMessage]] = {}

    def get_or_create_session_id(self, session_id: str | None) -> str:
        resolved_session_id = session_id or self.default_session_id
        self._sessions.setdefault(resolved_session_id, [])
        return resolved_session_id

    def get_history(self, session_id: str) -> list[ChatMessage]:
        return list(self._sessions.get(session_id, []))

    def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.extend(
            [
                ChatMessage(role="user", content=user_message),
                ChatMessage(role="assistant", content=assistant_message),
            ]
        )
        self._sessions[session_id] = history[-self.max_turns :]

    def clear(self, session_id: str) -> None:
        self._sessions[session_id] = []


class RedisSessionStore(SessionStore):
    def __init__(
        self,
        redis_url: str,
        max_turns: int = 10,
        default_session_id: str = "YOUR_SESSION_ID",
    ) -> None:
        from redis import Redis

        self.max_turns = max_turns
        self.default_session_id = default_session_id
        self.client = Redis.from_url(redis_url, decode_responses=True)

    def get_or_create_session_id(self, session_id: str | None) -> str:
        return session_id or self.default_session_id

    def get_history(self, session_id: str) -> list[ChatMessage]:
        payload = self.client.get(self._key(session_id))
        if not payload:
            return []
        rows = json.loads(payload)
        return [ChatMessage(**row) for row in rows]

    def append_turn(self, session_id: str, user_message: str, assistant_message: str) -> None:
        history = self.get_history(session_id)
        history.extend(
            [
                ChatMessage(role="user", content=user_message),
                ChatMessage(role="assistant", content=assistant_message),
            ]
        )
        trimmed = history[-self.max_turns :]
        self.client.set(self._key(session_id), json.dumps([item.model_dump() for item in trimmed]))

    def clear(self, session_id: str) -> None:
        self.client.delete(self._key(session_id))

    def _key(self, session_id: str) -> str:
        return f"movie-crs:session:{session_id}"


def build_session_store(
    backend: str,
    redis_url: str | None,
    max_turns: int,
    default_session_id: str,
) -> SessionStore:
    if backend == "redis" and redis_url:
        logger.info("Using Redis-backed session memory")
        return RedisSessionStore(
            redis_url=redis_url,
            max_turns=max_turns,
            default_session_id=default_session_id,
        )
    logger.info("Using in-memory session memory")
    return InMemorySessionStore(max_turns=max_turns, default_session_id=default_session_id)
