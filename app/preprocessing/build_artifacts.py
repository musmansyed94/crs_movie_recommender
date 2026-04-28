from __future__ import annotations

import argparse
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

from app.data.loaders import read_json, read_jsonl, write_json, write_jsonl
from app.logging import configure_logging, log_progress


logger = logging.getLogger(__name__)


TURN_PATTERN = re.compile(r"^(User|Agent):\s*(.*)$")
STOPWORDS = {"the", "a", "an", "and", "of", "for", "to", "in", "on", "with", "movie", "vhs"}
GENRE_KEYWORDS = {
    "action",
    "adventure",
    "animation",
    "comedy",
    "crime",
    "drama",
    "family",
    "fantasy",
    "horror",
    "mystery",
    "romance",
    "sci-fi",
    "science fiction",
    "thriller",
    "war",
    "western",
}
ATTRIBUTE_KEYWORDS = {
    "adult",
    "animated",
    "cartoon",
    "childish",
    "classic",
    "cozy",
    "dark",
    "emotional",
    "epic",
    "family",
    "funny",
    "gritty",
    "kids",
    "lighthearted",
    "serious",
    "superhero",
}


def parse_conversation_text(content: str) -> list[dict]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.isdigit() and current:
            blocks.append(current)
            current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)

    records: list[dict] = []
    for conversation_id, block in enumerate(blocks):
        turns: list[dict] = []
        raw_text_parts: list[str] = []
        for line in block:
            match = TURN_PATTERN.match(line)
            if not match:
                continue
            speaker, text = match.groups()
            turns.append({"speaker": speaker, "text": text})
            raw_text_parts.append(f"{speaker}: {text}")
        if turns:
            records.append(
                {
                    "conversation_id": conversation_id,
                    "raw_text": "\n".join(raw_text_parts),
                    "turns": turns,
                }
            )
    return records


def normalize_user_profiles(final_data_records: list[dict], user_id_map: dict[str, int]) -> list[dict]:
    profiles: list[dict] = []
    for record in final_data_records:
        for user_id, payload in record.items():
            conversations: list[dict] = []
            for conversation_entry in payload.get("Conversation", []):
                for _, detail in conversation_entry.items():
                    conversations.append(
                        {
                            "conversation_id": detail.get("conversation_id"),
                            "user_likes": detail.get("user_likes", []),
                            "user_dislikes": detail.get("user_dislikes", []),
                            "rec_item": detail.get("rec_item", []),
                        }
                    )

            profiles.append(
                {
                    "user_id": user_id,
                    "user_index": user_id_map.get(user_id),
                    "history_interaction": payload.get("history_interaction", []),
                    "user_might_like": payload.get("user_might_like", []),
                    "conversations": conversations,
                }
            )
    return profiles


def infer_genres_and_hints(title: str) -> tuple[list[str], list[str]]:
    lowered = title.lower()
    genres = sorted(keyword for keyword in GENRE_KEYWORDS if keyword in lowered)
    hints = sorted(keyword for keyword in ATTRIBUTE_KEYWORDS if keyword in lowered)

    token_hints = [
        token
        for token in re.findall(r"[a-zA-Z][a-zA-Z\-]+", lowered)
        if token not in STOPWORDS and len(token) > 3
    ]
    hints.extend(token_hints[:6])
    return genres, sorted(dict.fromkeys(hints))


def build_movie_catalog(item_map: dict[str, str], user_profiles: list[dict]) -> list[dict]:
    popularity = Counter()
    positive_mentions = Counter()
    negative_mentions = Counter()
    co_occurrence = defaultdict(Counter)
    recommended_from_likes = defaultdict(Counter)
    recommended_away_from_dislikes = defaultdict(Counter)

    for profile in user_profiles:
        interacted = set(profile.get("history_interaction", []))
        interacted.update(profile.get("user_might_like", []))
        for item_id in profile.get("history_interaction", []):
            popularity[item_id] += 1
        for item_id in profile.get("user_might_like", []):
            popularity[item_id] += 2

        for conversation in profile.get("conversations", []):
            liked = conversation.get("user_likes", [])
            disliked = conversation.get("user_dislikes", [])
            recommended = conversation.get("rec_item", [])
            for item_id in liked:
                positive_mentions[item_id] += 1
                interacted.add(item_id)
            for item_id in disliked:
                negative_mentions[item_id] += 1
                interacted.add(item_id)
            for item_id in recommended:
                popularity[item_id] += 3
                interacted.add(item_id)
                for liked_id in liked:
                    if liked_id != item_id:
                        recommended_from_likes[item_id][liked_id] += 1
                for disliked_id in disliked:
                    if disliked_id != item_id:
                        recommended_away_from_dislikes[item_id][disliked_id] += 1

        interacted_list = list(interacted)
        for item_id in interacted_list:
            for other in interacted_list:
                if item_id != other:
                    co_occurrence[item_id][other] += 1

    movies: list[dict] = []
    seen_item_ids = set(item_map.keys()) | set(popularity.keys())
    for item_id in sorted(seen_item_ids):
        title = item_map.get(item_id, f"Unknown title for {item_id}")
        genres, lexical_hints = infer_genres_and_hints(title)
        tags: list[str] = []
        if positive_mentions[item_id]:
            tags.append("liked_by_users")
        if negative_mentions[item_id]:
            tags.append("disliked_by_some_users")
        if popularity[item_id] >= 2:
            tags.append("frequently_seen")

        related_titles = [
            item_map.get(related_id, f"Unknown title for {related_id}")
            for related_id, _ in co_occurrence[item_id].most_common(5)
        ]
        recommended_from_like_titles = [
            item_map.get(related_id, f"Unknown title for {related_id}")
            for related_id, _ in recommended_from_likes[item_id].most_common(5)
        ]
        recommended_away_from_titles = [
            item_map.get(related_id, f"Unknown title for {related_id}")
            for related_id, _ in recommended_away_from_dislikes[item_id].most_common(5)
        ]
        recommended_from_like_support = {
            item_map.get(related_id, f"Unknown title for {related_id}"): count
            for related_id, count in recommended_from_likes[item_id].most_common(5)
        }
        recommended_away_from_support = {
            item_map.get(related_id, f"Unknown title for {related_id}"): count
            for related_id, count in recommended_away_from_dislikes[item_id].most_common(5)
        }

        movies.append(
            {
                "item_id": item_id,
                "title": title,
                "source": "item_map",
                "synopsis": None,
                "tags": tags,
                "genres": genres,
                "mentions": popularity[item_id],
                "positive_mentions": positive_mentions[item_id],
                "negative_mentions": negative_mentions[item_id],
                "related_titles": related_titles,
                "recommended_from_like_titles": recommended_from_like_titles,
                "recommended_away_from_titles": recommended_away_from_titles,
                "recommended_from_like_support": recommended_from_like_support,
                "recommended_away_from_support": recommended_away_from_support,
                "lexical_hints": lexical_hints,
            }
        )
    return movies


def build_retrieval_documents(movies: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for movie in movies:
        text_parts = [
            f"Title: {movie['title']}.",
            f"Movie ID: {movie['item_id']}.",
            f"Genres: {', '.join(movie.get('genres', [])) or 'unknown'}.",
            f"Lexical hints: {', '.join(movie.get('lexical_hints', [])) or 'none'}.",
            f"Observed tags: {', '.join(movie.get('tags', [])) or 'no known tags'}.",
            f"Positive mentions: {movie.get('positive_mentions', 0)}.",
            f"Negative mentions: {movie.get('negative_mentions', 0)}.",
            f"Related titles: {', '.join(movie.get('related_titles', [])) or 'none'}.",
            (
                "Commonly recommended to users who liked: "
                f"{', '.join(movie.get('recommended_from_like_titles', [])) or 'unknown'}."
            ),
            (
                "Commonly recommended when users disliked: "
                f"{', '.join(movie.get('recommended_away_from_titles', [])) or 'unknown'}."
            ),
            f"Observed mention count: {movie.get('mentions', 0)}.",
        ]
        rows.append(
            {
                "item_id": movie["item_id"],
                "title": movie["title"],
                "text": " ".join(text_parts),
                "tags": movie.get("tags", []),
                "popularity": movie.get("mentions", 0),
                "positive_mentions": movie.get("positive_mentions", 0),
                "negative_mentions": movie.get("negative_mentions", 0),
                "related_titles": movie.get("related_titles", []),
                "metadata": {
                    "genres": movie.get("genres", []),
                    "lexical_hints": movie.get("lexical_hints", []),
                    "positive_mentions": movie.get("positive_mentions", 0),
                    "negative_mentions": movie.get("negative_mentions", 0),
                    "popularity": movie.get("mentions", 0),
                    "recommended_from_like_titles": movie.get("recommended_from_like_titles", []),
                    "recommended_away_from_titles": movie.get("recommended_away_from_titles", []),
                    "recommended_from_like_support": movie.get("recommended_from_like_support", {}),
                    "recommended_away_from_support": movie.get("recommended_away_from_support", {}),
                },
            }
        )
    return rows


def build_evaluation_dataset(user_profiles: list[dict], item_map: dict[str, str]) -> list[dict]:
    rows: list[dict] = []
    for profile in user_profiles:
        for conversation in profile.get("conversations", []):
            likes = [item_map.get(item_id, item_id) for item_id in conversation.get("user_likes", [])]
            dislikes = [item_map.get(item_id, item_id) for item_id in conversation.get("user_dislikes", [])]
            liked_text = ", ".join(likes)
            disliked_text = ", ".join(dislikes)
            query_parts: list[str] = []
            if likes:
                query_parts.append(f"I enjoyed {liked_text}.")
            if dislikes:
                query_parts.append(f"I did not enjoy {disliked_text}.")
            query_parts.append("Recommend a movie that matches the liked titles and avoids the dislikes.")
            query = " ".join(query_parts)
            rows.append(
                {
                    "user_id": profile["user_id"],
                    "conversation_id": conversation.get("conversation_id", -1),
                    "query": query,
                    "liked_item_ids": conversation.get("user_likes", []),
                    "relevant_item_ids": conversation.get("rec_item", []),
                    "disliked_item_ids": conversation.get("user_dislikes", []),
                    "history_messages": [
                        message
                        for message in (
                            f"I liked {liked_text}." if likes else "",
                            f"Please avoid movies like {disliked_text}." if dislikes else "",
                        )
                        if message
                    ],
                }
            )
    return rows


def build_manifest(raw_dir: Path, output_dir: Path, counts: dict[str, int]) -> dict:
    return {
        "raw_dir": str(raw_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "counts": counts,
        "artifacts": {
            "movies": str((output_dir / "movies.jsonl").resolve()),
            "conversations": str((output_dir / "conversations.jsonl").resolve()),
            "users": str((output_dir / "users.jsonl").resolve()),
            "retrieval_documents": str((output_dir / "retrieval_documents.jsonl").resolve()),
            "evaluation_dataset": str((output_dir / "evaluation_dataset.jsonl").resolve()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess movie CRS raw files.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-file", type=Path, default=Path("logs/preprocessing.log"))
    args = parser.parse_args()

    configure_logging(args.log_level, args.log_file)

    raw_dir = args.raw_dir
    output_dir = args.output_dir

    log_progress(
        logger,
        "preprocessing_started",
        0,
        raw_dir=str(raw_dir),
        output_dir=str(output_dir),
    )

    log_progress(logger, "reading_conversation_file", 10, file=str(raw_dir / "conversation.txt"))
    conversations = parse_conversation_text((raw_dir / "conversation.txt").read_text(encoding="utf-8"))
    log_progress(logger, "reading_final_data", 25, file=str(raw_dir / "final_data.jsonl"))
    final_data_records = read_jsonl(raw_dir / "final_data.jsonl")
    log_progress(logger, "reading_item_map", 35, file=str(raw_dir / "item_map.json"))
    item_map = read_json(raw_dir / "item_map.json")
    log_progress(logger, "reading_user_ids", 45, file=str(raw_dir / "user_ids.json"))
    user_id_map = read_json(raw_dir / "user_ids.json")

    log_progress(logger, "normalizing_user_profiles", 55, source_records=len(final_data_records))
    users = normalize_user_profiles(final_data_records, user_id_map)
    log_progress(logger, "building_movie_catalog", 70, users=len(users), known_titles=len(item_map))
    movies = build_movie_catalog(item_map, users)
    log_progress(logger, "building_retrieval_documents", 80, movies=len(movies))
    retrieval_documents = build_retrieval_documents(movies)
    log_progress(logger, "building_evaluation_dataset", 85, users=len(users))
    evaluation_dataset = build_evaluation_dataset(users, item_map)

    log_progress(logger, "writing_processed_artifacts", 92, output_dir=str(output_dir))
    write_jsonl(output_dir / "conversations.jsonl", conversations)
    write_jsonl(output_dir / "users.jsonl", users)
    write_jsonl(output_dir / "movies.jsonl", movies)
    write_jsonl(output_dir / "retrieval_documents.jsonl", retrieval_documents)
    write_jsonl(output_dir / "evaluation_dataset.jsonl", evaluation_dataset)
    write_json(
        output_dir / "manifest.json",
        build_manifest(
            raw_dir=raw_dir,
            output_dir=output_dir,
            counts={
                "conversations": len(conversations),
                "users": len(users),
                "movies": len(movies),
                "retrieval_documents": len(retrieval_documents),
                "evaluation_dataset": len(evaluation_dataset),
            },
        ),
    )
    log_progress(
        logger,
        "preprocessing_completed",
        100,
        conversations=len(conversations),
        users=len(users),
        movies=len(movies),
        retrieval_documents=len(retrieval_documents),
        evaluation_dataset=len(evaluation_dataset),
        output_dir=str(output_dir),
    )


if __name__ == "__main__":
    main()
