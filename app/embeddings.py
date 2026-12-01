from fastembed import TextEmbedding

from app.config import EMBEDDING_DIM, EMBEDDING_MODEL, EMBEDDING_MODEL_DIR

_model: TextEmbedding | None = None


def get_model() -> TextEmbedding:
    global _model
    if _model is None:
        if EMBEDDING_MODEL_DIR.is_dir():
            _model = TextEmbedding(model_name=EMBEDDING_MODEL, specific_model_path=str(EMBEDDING_MODEL_DIR))
        else:
            _model = TextEmbedding(model_name=EMBEDDING_MODEL)
    return _model


def _as_vectors(raw) -> list[list[float]]:
    vectors = [[float(value) for value in vector] for vector in raw]
    for vector in vectors:
        if len(vector) != EMBEDDING_DIM:
            raise RuntimeError(f"Expected {EMBEDDING_DIM} embedding dimensions, got {len(vector)}.")
    return vectors


def embed_passages(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return _as_vectors(get_model().passage_embed(texts))


def embed_query(text: str) -> list[float]:
    vectors = _as_vectors(get_model().query_embed([text]))
    return vectors[0]


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in values) + "]"
