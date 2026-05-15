import os
import pytest

# Prevent any real API calls or file system writes during tests
os.environ.setdefault("GEMINI_API_KEY", "test-key")


FAKE_EMBEDDING = [0.1] * 3072


@pytest.fixture
def fake_embedding():
    return FAKE_EMBEDDING


@pytest.fixture
def mock_embedder(mocker):
    embedder = mocker.MagicMock()
    embedder.embed_text.return_value = FAKE_EMBEDDING
    embedder.embed_media.return_value = FAKE_EMBEDDING
    embedder.embed_query.return_value = FAKE_EMBEDDING
    return embedder


@pytest.fixture
def mock_vision(mocker):
    vision = mocker.MagicMock()
    vision.describe.return_value = "A test image showing a diagram."
    vision.describe_bytes.return_value = "Page content: test text on page one."
    return vision
