from __future__ import annotations

import logging

from app.config import settings
from app.logging import configure_logging, log_progress
from app.retrieval.index import HybridRetriever
logger = logging.getLogger(__name__)


def main() -> None:
    configure_logging(settings.log_level, settings.log_file_path)
    log_progress(logger, "index_rebuild_started", 0, docs_path=str(settings.retrieval_docs_path))
    HybridRetriever(
        docs_path=settings.retrieval_docs_path,
        embedding_model_name=settings.embedding_model_name,
        index_dir=settings.index_dir,
        dense_weight=settings.dense_retrieval_weight,
        sparse_weight=settings.sparse_retrieval_weight,
    )
    log_progress(logger, "index_rebuild_completed", 100, index_dir=str(settings.index_dir))
    print("Index ready")


if __name__ == "__main__":
    main()
