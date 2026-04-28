from app.services.session_memory import InMemorySessionStore


def test_in_memory_session_store_keeps_recent_turns():
    store = InMemorySessionStore(max_turns=4, default_session_id="YOUR_SESSION_ID")
    session_id = store.get_or_create_session_id(None)
    store.append_turn(session_id, "one", "a")
    store.append_turn(session_id, "two", "b")
    store.append_turn(session_id, "three", "c")
    history = store.get_history(session_id)
    assert len(history) == 4
    assert history[0].content == "two"
    assert history[-1].content == "c"
