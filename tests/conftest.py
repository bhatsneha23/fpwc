from unittest.mock import Mock

import pytest
import requests

from app.services import embeddings, reranker


@pytest.fixture
def models(monkeypatch):
    encoder = Mock()
    encoder.encode.return_value = [1.0] + [0.0] * 383
    monkeypatch.setattr(embeddings, "model", lambda: encoder)
    ranker = Mock()
    ranker.predict.side_effect = lambda pairs: list(range(len(pairs)))
    monkeypatch.setattr(reranker, "reranker", lambda: ranker)
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    return post
