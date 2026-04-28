from fastapi.testclient import TestClient

from app.api.main import _attach_session_history
from app.schemas import RecommendationRequest
from app.services.session_memory import InMemorySessionStore


def test_attach_session_history_respects_explicit_empty_history():
    store = InMemorySessionStore(default_session_id="YOUR_SESSION_ID")
    session_id = store.get_or_create_session_id("abc")
    store.append_turn(session_id, "first", "response")

    request = RecommendationRequest(message="fresh", history=[])
    effective_request, resolved_session_id = _attach_session_history(request, "abc", store)

    assert resolved_session_id == "abc"
    assert effective_request.history == []
