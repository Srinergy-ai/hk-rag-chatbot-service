import hashlib
import re

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

_STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "for", "with", "at",
    "is", "are", "was", "were", "be", "do", "does", "did", "what", "how", "when",
    "where", "who", "why", "which", "can", "i", "we", "our", "my", "me", "you",
    "your", "it", "this", "that", "from", "about", "please", "tell",
}


def document_hash(title: str, category: str | None, content: str) -> str:
    payload = f"{title.strip()}\n{(category or '').strip()}\n{content.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_guideline(content: str) -> list[str]:
    text = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if len(text) <= CHUNK_SIZE:
        return [text]

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        pieces = _split_long(paragraph, CHUNK_SIZE) if len(paragraph) > CHUNK_SIZE else [paragraph]
        for piece in pieces:
            if not current:
                current = piece
                continue
            if len(current) + 2 + len(piece) <= CHUNK_SIZE:
                current = f"{current}\n\n{piece}"
                continue
            chunks.append(current.strip())
            tail = current[-CHUNK_OVERLAP:].strip()
            current = f"{tail}\n\n{piece}".strip() if tail else piece
    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _split_long(paragraph: str, size: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > size:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(sentence), size):
                pieces.append(sentence[start : start + size].strip())
            continue
        if current and len(current) + 1 + len(sentence) > size:
            pieces.append(current)
            current = sentence
        else:
            current = sentence if not current else f"{current} {sentence}"
    if current:
        pieces.append(current)
    return [piece for piece in pieces if piece]


def relevant_excerpt(question: str, text: str, limit: int = 900) -> str:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
    if not sentences:
        return text[:limit].strip()

    terms = {
        token
        for token in re.findall(r"[a-z0-9']+", question.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }
    if not terms:
        return text[:limit].strip()

    scored = [(sum(1 for term in terms if term in sentence.lower()), index, sentence) for index, sentence in enumerate(sentences)]
    ranked = sorted((item for item in scored if item[0] > 0), key=lambda item: (-item[0], item[1]))
    if not ranked:
        return text[:limit].strip()

    chosen = sorted(ranked[:4], key=lambda item: item[1])
    excerpt = " ".join(item[2] for item in chosen).strip()
    if len(excerpt) > limit:
        return excerpt[:limit].rsplit(" ", 1)[0].strip()
    return excerpt
