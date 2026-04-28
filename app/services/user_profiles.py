from __future__ import annotations

from app.data.loaders import read_jsonl
from app.schemas import UserProfileRecord


class UserProfileStore:
    def __init__(self, users_path: str) -> None:
        rows = read_jsonl(users_path)
        self._profiles = {
            row["user_id"]: UserProfileRecord(**row)
            for row in rows
        }

    def get(self, user_id: str | None) -> UserProfileRecord | None:
        if not user_id:
            return None
        return self._profiles.get(user_id)
