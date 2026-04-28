from __future__ import annotations

import re

from app.schemas import ChatMessage, PreferenceProfile


GENRE_KEYWORDS = {
    "action",
    "adventure",
    "animation",
    "cartoon",
    "comedy",
    "crime",
    "drama",
    "fantasy",
    "family",
    "horror",
    "kids",
    "mystery",
    "romance",
    "sci-fi",
    "science fiction",
    "superhero",
    "thriller",
    "war",
    "western",
}

ATTRIBUTE_KEYWORDS = {
    "adult",
    "animated",
    "character-driven",
    "childish",
    "classic",
    "cozy",
    "dark",
    "emotional",
    "epic",
    "funny",
    "gritty",
    "intense",
    "lighthearted",
    "serious",
    "slow-burn",
    "uplifting",
}


class PreferenceExtractor:
    def extract(self, message: str, history: list[ChatMessage]) -> PreferenceProfile:
        combined_messages = [entry.content for entry in history if entry.role == "user"]
        combined_messages.append(message)
        combined_text = " ".join(combined_messages).strip()

        liked_titles = self._find_titles_by_cue(combined_text, positive=True)
        disliked_titles = self._find_titles_by_cue(combined_text, positive=False)
        preferred_genres = self._find_keywords(combined_text, GENRE_KEYWORDS)
        desired_attributes = self._find_keywords(combined_text, ATTRIBUTE_KEYWORDS)
        avoided_genres = self._extract_avoided_keywords(combined_text, GENRE_KEYWORDS)
        avoided_attributes = self._extract_avoided_keywords(combined_text, ATTRIBUTE_KEYWORDS)

        hard_constraints = sorted(dict.fromkeys(avoided_genres + avoided_attributes))
        excluded_titles = list(disliked_titles)

        return PreferenceProfile(
            liked_titles=liked_titles,
            disliked_titles=disliked_titles,
            preferred_genres=[item for item in preferred_genres if item not in avoided_genres],
            avoided_genres=avoided_genres,
            desired_attributes=[item for item in desired_attributes if item not in avoided_attributes],
            excluded_titles=excluded_titles,
            hard_constraints=hard_constraints,
            free_text_summary=combined_text,
        )

    def _find_titles_by_cue(self, text: str, positive: bool) -> list[str]:
        positive_cues = ("liked", "loved", "enjoyed", "similar to", "like ")
        negative_cues = ("disliked", "hated", "didn't like", "did not like", "avoid")
        cues = positive_cues if positive else negative_cues

        candidates: list[str] = []
        lowered = text.lower()
        for cue in cues:
            start = 0
            while True:
                idx = lowered.find(cue, start)
                if idx == -1:
                    break
                window = text[idx : idx + 140]
                quoted = re.findall(r'"([^"]+)"', window)
                if quoted:
                    candidates.extend(quoted)
                start = idx + len(cue)
        return _unique_preserve_order(candidates)

    def _find_keywords(self, text: str, keywords: set[str]) -> list[str]:
        lowered = text.lower()
        return sorted(keyword for keyword in keywords if keyword in lowered)

    def _extract_avoided_keywords(self, text: str, keywords: set[str]) -> list[str]:
        lowered = text.lower()
        matches: list[str] = []
        for keyword in keywords:
            patterns = (
                f"no {keyword}",
                f"not {keyword}",
                f"avoid {keyword}",
                f"without {keyword}",
                f"less {keyword}",
                f"too {keyword}",
            )
            if any(pattern in lowered for pattern in patterns):
                matches.append(keyword)
        return sorted(dict.fromkeys(matches))


def _unique_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result
