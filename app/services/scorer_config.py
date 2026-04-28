from __future__ import annotations

from app.data.loaders import read_json, write_json
from app.schemas import ScoringWeights


def load_scoring_weights(path: str, defaults: ScoringWeights) -> ScoringWeights:
    from pathlib import Path

    config_path = Path(path)
    if not config_path.exists():
        return defaults
    payload = read_json(config_path)
    return ScoringWeights(**{**defaults.model_dump(), **payload})


def save_scoring_weights(path: str, weights: ScoringWeights) -> None:
    write_json(path, weights.model_dump())
