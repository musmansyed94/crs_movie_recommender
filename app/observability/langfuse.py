from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator


class _NoOpObservation:
    def update(self, **_: object) -> None:
        return None


class LangfuseObserver:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.client = None
        if not enabled:
            return
        try:
            from langfuse import get_client

            self.client = get_client()
        except Exception:
            self.client = None
            self.enabled = False

    @contextmanager
    def observation(self, *, name: str, as_type: str = "span", **kwargs: object) -> Iterator[object]:
        if not self.enabled or self.client is None:
            yield _NoOpObservation()
            return

        with self.client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as observation:
            yield observation

    def flush(self) -> None:
        if not self.enabled or self.client is None:
            return
        try:
            self.client.flush()
        except Exception:
            return
