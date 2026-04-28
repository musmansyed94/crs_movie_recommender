from app.schemas import ChatMessage
from app.services.preference_extractor import PreferenceExtractor


def test_preference_extractor_handles_avoidance():
    extractor = PreferenceExtractor()
    profile = extractor.extract(
        message="Recommend a dark fantasy movie but not childish and no animation",
        history=[ChatMessage(role="user", content="I liked \"The Fellowship of the Ring\"")],
    )
    assert "fantasy" in profile.preferred_genres
    assert "dark" in profile.desired_attributes
    assert "childish" in profile.hard_constraints
    assert "animation" in profile.avoided_genres
