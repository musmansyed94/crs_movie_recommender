from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class RecommendationRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[ChatMessage] | None = None
    user_id: str | None = None
    top_k: int | None = None
    reset_session: bool = False
    mode: Literal["rag", "few_shot", "multi_agent"] = "rag"


class FeedbackRequest(BaseModel):
    message: str = Field(min_length=1)
    selected_title: str = Field(min_length=1)
    mode: Literal["rag", "few_shot", "multi_agent"]
    user_id: str | None = None
    session_id: str | None = None
    rating: int = Field(ge=1, le=5)
    comment: str | None = None
    candidate_titles: list[str] = Field(default_factory=list)


class ScoringWeights(BaseModel):
    current_intent_weight: float = 0.6
    retrieval_relevance_weight: float = 0.3
    history_personalization_weight: float = 0.1
    negative_tag_penalty: float = 0.2


class MovieDocument(BaseModel):
    item_id: str
    title: str
    source: str = "item_map"
    synopsis: str | None = None
    tags: list[str] = Field(default_factory=list)
    genres: list[str] = Field(default_factory=list)
    mentions: int = 0
    positive_mentions: int = 0
    negative_mentions: int = 0
    related_titles: list[str] = Field(default_factory=list)
    lexical_hints: list[str] = Field(default_factory=list)


class ConversationTurn(BaseModel):
    speaker: Literal["User", "Agent"]
    text: str


class ConversationRecord(BaseModel):
    conversation_id: int
    raw_text: str
    turns: list[ConversationTurn]


class UserConversationLabel(BaseModel):
    conversation_id: int
    user_likes: list[str] = Field(default_factory=list)
    user_dislikes: list[str] = Field(default_factory=list)
    rec_item: list[str] = Field(default_factory=list)


class UserProfileRecord(BaseModel):
    user_id: str
    user_index: int | None = None
    history_interaction: list[str] = Field(default_factory=list)
    user_might_like: list[str] = Field(default_factory=list)
    conversations: list[UserConversationLabel] = Field(default_factory=list)


class RetrievalDocument(BaseModel):
    item_id: str
    title: str
    text: str
    tags: list[str] = Field(default_factory=list)
    popularity: int = 0
    positive_mentions: int = 0
    negative_mentions: int = 0
    related_titles: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PreferenceProfile(BaseModel):
    liked_titles: list[str] = Field(default_factory=list)
    disliked_titles: list[str] = Field(default_factory=list)
    preferred_genres: list[str] = Field(default_factory=list)
    avoided_genres: list[str] = Field(default_factory=list)
    desired_attributes: list[str] = Field(default_factory=list)
    excluded_titles: list[str] = Field(default_factory=list)
    hard_constraints: list[str] = Field(default_factory=list)
    free_text_summary: str = ""


class CandidateMovie(BaseModel):
    item_id: str
    title: str
    text: str
    score: float
    retrieval_score: float = 0.0
    dense_score: float = 0.0
    sparse_score: float = 0.0
    intent_score: float = 0.0
    personalization_score: float = 0.0
    tags: list[str] = Field(default_factory=list)
    related_titles: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RecommendationResult(BaseModel):
    preference_profile: PreferenceProfile
    candidates: list[CandidateMovie]
    answer: str


class EvaluationExample(BaseModel):
    user_id: str
    conversation_id: int
    query: str
    liked_item_ids: list[str] = Field(default_factory=list)
    relevant_item_ids: list[str] = Field(default_factory=list)
    disliked_item_ids: list[str] = Field(default_factory=list)
    history_messages: list[str] = Field(default_factory=list)
