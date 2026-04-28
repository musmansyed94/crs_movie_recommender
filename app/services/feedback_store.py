from __future__ import annotations

import logging

from app.data.loaders import read_jsonl, write_jsonl
from app.logging import log_progress
from app.schemas import FeedbackRequest


logger = logging.getLogger(__name__)


class FeedbackStore:
    def __init__(self, path: str) -> None:
        self.path = path

    def append(self, feedback: FeedbackRequest) -> None:
        log_progress(logger, "loading_feedback_store", 20, path=self.path)
        existing = read_jsonl(self.path) if _exists(self.path) else []
        existing.append(feedback.model_dump())
        log_progress(logger, "writing_feedback_store", 80, path=self.path, feedback_records=len(existing))
        write_jsonl(self.path, existing)
        log_progress(logger, "feedback_store_updated", 100, path=self.path, feedback_records=len(existing))

    def list_all(self) -> list[dict]:
        if not _exists(self.path):
            return []
        return read_jsonl(self.path)


def _exists(path: str) -> bool:
    from pathlib import Path

    return Path(path).exists()
