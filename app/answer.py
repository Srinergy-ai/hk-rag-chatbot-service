import re

import httpx

from app.chunking import relevant_excerpt
from app.config import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL
from app.db import connection
from app.embeddings import embed_query, vector_literal

MIN_VECTOR_SCORE = 0.62

_GUIDELINE_WORD = re.compile(r"\b(guidelines?|sops?|policies|procedures)\b", re.IGNORECASE)
# A follow-up that only makes sense with the previous turn ("that distinction", "what about royal").
_FOLLOWUP_CUE = re.compile(
    r"\b("
    r"difference|differences|distinction|distinguish|compare|comparison|versus|vs|"
    r"clarify|clarification|clearer|separately|separate|"
    r"elaborate|expand|"
    r"what about|how about|and for"
    r")\b",
    re.IGNORECASE,
)
_FOLLOWUP_PRONOUN = re.compile(r"\b(it|that|this|those|them|they|these|other|both)\b", re.IGNORECASE)
_CATALOG_FILLER = {
    "a", "about", "active", "all", "an", "and", "any", "are", "at", "available",
    "be", "been", "being", "can", "complete", "current", "did", "do", "does",
    "every", "everything", "for", "from", "full", "give", "has", "have", "here",
    "how", "i", "in", "is", "it", "just", "list", "location", "locations", "me",
    "my", "of", "on", "or", "our", "please", "related", "show", "some", "tell",
    "that", "the", "them", "there", "these", "this", "those", "to", "us", "we",
    "what", "where", "which", "with", "you", "your",
}


_SEARCH_WHERE = """
            "sourceType" IN ('sop', 'document')
              AND (
                "locationId" = ANY(%s)
                OR ("sourceType" = 'document' AND "locationId" IS NULL)
              )
"""


def _search(location_ids: list[str], question: str) -> list[dict]:
    query_vector = vector_literal(embed_query(question))
    with connection() as conn:
        vector_hits = conn.execute(
            f"""
            SELECT
              id,
              "sourceType",
              "sourceId",
              "locationId",
              title,
              "chunkText",
              metadata,
              1 - (embedding <=> %s::extensions.vector) AS score
            FROM "KnowledgeChunk"
            WHERE {_SEARCH_WHERE}
            ORDER BY embedding <=> %s::extensions.vector
            LIMIT 8
            """,
            (query_vector, location_ids, query_vector),
        ).fetchall()

        keyword_hits: list[dict] = []
        if re.search(r"[A-Za-z0-9]", question):
            try:
                with conn.transaction():
                    keyword_hits = conn.execute(
                        f"""
                        SELECT
                          id,
                          "sourceType",
                          "sourceId",
                          "locationId",
                          title,
                          "chunkText",
                          metadata,
                          1 - (embedding <=> %s::extensions.vector) AS score
                        FROM "KnowledgeChunk"
                        WHERE {_SEARCH_WHERE}
                          AND to_tsvector('english', title || ' ' || "chunkText") @@ plainto_tsquery('english', %s)
                        ORDER BY ts_rank(
                          to_tsvector('english', title || ' ' || "chunkText"),
                          plainto_tsquery('english', %s)
                        ) DESC
                        LIMIT 4
                        """,
                        (query_vector, location_ids, question, question),
                    ).fetchall()
            except Exception:
                keyword_hits = []

    merged: dict[str, dict] = {}
    for hit in vector_hits:
        item = dict(hit)
        item["keyword"] = False
        item["score"] = float(item["score"])
        merged[item["id"]] = item
    for hit in keyword_hits:
        item = dict(hit)
        item["score"] = float(item["score"])
        existing = merged.get(item["id"])
        if existing is None:
            item["keyword"] = True
            merged[item["id"]] = item
        else:
            existing["keyword"] = True
            existing["score"] = max(existing["score"], item["score"])

    ranked = sorted(merged.values(), key=lambda item: item["score"], reverse=True)
    return [item for item in ranked if item["score"] >= MIN_VECTOR_SCORE][:4]


def _merge_hits(current: list[dict], extra: list[dict]) -> list[dict]:
    merged = {item["id"]: dict(item) for item in current}
    for item in extra:
        existing = merged.get(item["id"])
        if existing is None:
            merged[item["id"]] = dict(item)
            continue
        if item["score"] > existing["score"]:
            keyword = bool(existing.get("keyword") or item.get("keyword"))
            merged[item["id"]] = dict(item)
            merged[item["id"]]["keyword"] = keyword
        else:
            existing["keyword"] = bool(existing.get("keyword") or item.get("keyword"))
    ranked = sorted(merged.values(), key=lambda item: item["score"], reverse=True)
    return ranked[:4]


def _followup_content_tokens(question: str) -> list[str]:
    skip = _CATALOG_FILLER | {
        "clear", "clearly", "distinction", "difference", "differences", "distinguish",
        "compare", "comparison", "versus", "vs", "clarify", "clarification", "clearer",
        "separately", "separate", "elaborate", "expand", "detail", "details", "again",
        "between", "both", "other", "instead", "give", "want", "need", "like", "also",
        "plus", "just", "more",
    }
    return [token for token in _tokens(question) if token not in skip and len(token) > 2]


def _looks_like_followup(question: str) -> bool:
    """True when the message depends on an earlier turn instead of naming a new topic."""
    content = _followup_content_tokens(question)
    if _FOLLOWUP_CUE.search(question) and len(content) <= 4:
        return True
    # "what about that" / "explain both" — a pronoun with almost no new topic.
    if _FOLLOWUP_PRONOUN.search(question) and len(content) <= 1:
        return True
    if not content and 0 < len(_tokens(question)) <= 16:
        return True
    if len(content) <= 2 and re.match(r"^(and|also|plus)\b", question.strip(), re.IGNORECASE):
        return True
    return False


def _topic_anchor(history: list[dict]) -> str:
    """Last user question that can stand on its own, so a follow-up still searches that topic."""
    questions = [
        str(turn.get("content") or "").strip()
        for turn in history
        if turn.get("role") == "user" and str(turn.get("content") or "").strip()
    ]
    for candidate in reversed(questions):
        if not _looks_like_followup(candidate):
            return candidate
    return questions[-1] if questions else ""


def _search_with_memory(location_ids: list[str], question: str, history: list[dict]) -> list[dict]:
    """Search the current question. Follow-ups also search the earlier topic they refer to."""
    if not history or not _looks_like_followup(question):
        return _search(location_ids, question)

    anchor = _topic_anchor(history)
    if not anchor:
        return _search(location_ids, question)
    # No new topic words: reuse the earlier question so retrieval stays on that guideline.
    found = _search(location_ids, anchor)
    if _followup_content_tokens(question):
        contextual = f"{anchor}. {question}".strip()
        if contextual.lower() != anchor.lower():
            found = _merge_hits(found, _search(location_ids, contextual))
    if found:
        return found
    return _search(location_ids, question)


def _source_payload(chunk: dict) -> dict:
    metadata = chunk.get("metadata") or {}
    excerpt = relevant_excerpt("", chunk["chunkText"], limit=280)
    source_type = chunk.get("sourceType") or metadata.get("sourceType") or "sop"
    is_common = bool(metadata.get("common")) or (
        source_type == "document" and chunk.get("locationId") is None
    )
    location_name = metadata.get("locationName") or ("All locations" if is_common else "Location")
    return {
        "sopId": chunk["sourceId"],
        "sourceId": chunk["sourceId"],
        "sourceType": source_type,
        "title": chunk["title"],
        "fileName": metadata.get("fileName") if source_type == "document" else None,
        "common": is_common,
        "locationId": chunk["locationId"],
        "locationName": location_name,
        "category": metadata.get("category"),
        "excerpt": excerpt,
        "score": round(float(chunk["score"]), 3),
    }


def _tokens(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()


def _location_forms(name: str) -> tuple[str, str]:
    parts = _tokens(name)
    return " ".join(parts), "".join(parts)


def _strip_location_tokens(tokens: list[str], location_names: list[str]) -> list[str]:
    text = " ".join(tokens)
    phrases = []
    compact_names = set()
    for name in location_names:
        phrase, compact = _location_forms(name)
        if phrase:
            phrases.append(phrase)
        if len(compact) >= 4:
            compact_names.add(compact)
    for phrase in sorted(set(phrases), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    tokens = [token for token in text.split() if token]

    stripped = []
    index = 0
    while index < len(tokens):
        removed = False
        for end in range(min(len(tokens), index + 4), index, -1):
            if "".join(tokens[index:end]) in compact_names:
                index = end
                removed = True
                break
        if not removed:
            stripped.append(tokens[index])
            index += 1
    return stripped


def _is_catalog_question(question: str, location_names: list[str]) -> bool:
    """True when the question asks for the guidelines at a location, not one topic."""
    if not _GUIDELINE_WORD.search(question):
        return False

    tokens = _strip_location_tokens(_tokens(question), location_names)
    leftover = [
        token
        for token in tokens
        if token not in _CATALOG_FILLER and len(token) > 2 and not _GUIDELINE_WORD.fullmatch(token)
    ]
    return not leftover


def _locations_named_in_question(question: str, locations: list[dict]) -> list[dict]:
    question_tokens = _tokens(question)
    question_text = " ".join(question_tokens)
    question_compact = "".join(question_tokens)
    matched = []
    for location in locations:
        phrase, compact = _location_forms(location.get("name") or "")
        if phrase and re.search(rf"\b{re.escape(phrase)}\b", question_text):
            matched.append(location)
            continue
        if len(compact) >= 4 and compact in question_compact:
            matched.append(location)
    return matched


def _locations_for_ids(location_ids: list[str]) -> list[dict]:
    if not location_ids:
        return []
    with connection() as conn:
        return conn.execute(
            """
            SELECT id, name
            FROM "Location"
            WHERE id = ANY(%s)
            ORDER BY name ASC
            """,
            (location_ids,),
        ).fetchall()


def _load_location_guidelines(location_ids: list[str]) -> list[dict]:
    if not location_ids:
        return []
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.content, s.category, s."locationId", l.name AS "locationName"
            FROM "SOP" s
            JOIN "Location" l ON l.id = s."locationId"
            WHERE s."isActive" = true AND s."locationId" = ANY(%s)
            ORDER BY l.name ASC, s.title ASC
            """,
            (location_ids,),
        ).fetchall()

    guidelines = []
    for row in rows:
        guidelines.append(
            {
                "sourceId": row["id"],
                "sourceType": "sop",
                "locationId": row["locationId"],
                "title": row["title"],
                "chunkText": row["content"] or "",
                "score": 1.0,
                "metadata": {
                    "category": row["category"],
                    "locationName": row["locationName"],
                    "sourceType": "sop",
                },
            }
        )
    return guidelines


_SPELLING = (
    (re.compile(r"\bwheather\b", re.IGNORECASE), "whether"),
    (re.compile(r"\bwaviers\b", re.IGNORECASE), "waivers"),
    (re.compile(r"\bwavier\b", re.IGNORECASE), "waiver"),
    (re.compile(r"\baccomidate\b", re.IGNORECASE), "accommodate"),
    (re.compile(r"\bender\b", re.IGNORECASE), "enter"),
    (re.compile(r"\bmust of\b", re.IGNORECASE), "must have"),
)

_generation_unavailable = False


def _clean_guideline_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def _fix_spelling(text: str) -> str:
    for pattern, replacement in _SPELLING:
        text = pattern.sub(replacement, text)
    return text


def _soften_wording(text: str) -> str:
    text = re.sub(r"(?:(?<=^)|(?<=[.!?]\s))Required for ", "This applies to ", text)
    text = re.sub(r"\bIf they are going to\b", "When a guest is going to", text)
    text = re.sub(r"\bAll parents need to\b", "parents need to", text)
    text = re.sub(r"\bgo under the parents information\b", "are included on the parent's information", text)
    return text


def _strip_list_markers(text: str) -> str:
    text = re.sub(r"(?m)^[ \t]*(?:[•●▪◦]|\d+[.)])[ \t]+", "", text)
    text = re.sub(r"(?m)^[ \t]*[-*][ \t]+", "", text)
    return text.replace("•", " ")


def _unwrap_grouping_brackets(text: str) -> str:
    """Drop parentheses and brackets that only wrap a sentence, not a short aside."""

    def replace(match: re.Match) -> str:
        inner = match.group(1).strip()
        if not inner:
            return ""
        groups_sentences = re.search(r"[.!?]\s+\S", inner) is not None
        is_full_sentence = inner[-1] in ".!?"
        is_long_clause = len(inner) > 40 and inner[0].isupper()
        if groups_sentences or is_full_sentence or is_long_clause:
            return inner
        return match.group(0)

    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\(([^()]*)\)", replace, text)
        text = re.sub(r"\[([^\[\]]*)\]", replace, text)
    return text


def _drop_unmatched_brackets(text: str) -> str:
    chars = list(text)
    drop: set[int] = set()
    stacks = {"(": [], "[": []}
    closer = {")": "(", "]": "["}
    for index, char in enumerate(chars):
        if char in stacks:
            stacks[char].append(index)
        elif char in closer:
            stack = stacks[closer[char]]
            if stack:
                stack.pop()
            else:
                drop.add(index)
    for stack in stacks.values():
        drop.update(stack)
    return "".join(char for index, char in enumerate(chars) if index not in drop)


def _tidy_punctuation(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\s+([,.;!?])", r"\1", text)
    text = re.sub(r"([.!?])\1+", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _as_paragraphs(text: str) -> str:
    cleaned = _fix_spelling(_clean_guideline_text(text))
    cleaned = _tidy_punctuation(
        _drop_unmatched_brackets(_unwrap_grouping_brackets(_strip_list_markers(cleaned)))
    )
    paragraphs = []
    for block in re.split(r"\n{2,}", cleaned):
        line = " ".join(part.strip() for part in block.splitlines() if part.strip())
        if not line:
            continue
        if line[-1] not in ".!?":
            line = f"{line}."
        if line[0].islower():
            line = line[0].upper() + line[1:]
        paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _with_full_guideline_text(chunks: list[dict]) -> list[dict]:
    """Use each matched guideline's full text so an answer is not built from one sentence."""
    ordered: list[dict] = []
    index_by_source: dict[str, int] = {}
    for chunk in chunks:
        source_id = chunk.get("sourceId") or ""
        existing_index = index_by_source.get(source_id)
        if existing_index is None:
            index_by_source[source_id] = len(ordered)
            ordered.append(dict(chunk))
            continue
        if (chunk.get("sourceType") or "sop") == "sop":
            continue
        current = ordered[existing_index]
        extra = (chunk.get("chunkText") or "").strip()
        if extra:
            current["chunkText"] = _clean_guideline_text(f"{current.get('chunkText') or ''}\n\n{extra}")

    sop_ids = [
        item["sourceId"]
        for item in ordered
        if (item.get("sourceType") or "sop") == "sop" and item.get("sourceId")
    ]
    if not sop_ids:
        return ordered

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.content, s.category, s."locationId", l.name AS "locationName"
            FROM "SOP" s
            JOIN "Location" l ON l.id = s."locationId"
            WHERE s."isActive" = true AND s.id = ANY(%s)
            """,
            (sop_ids,),
        ).fetchall()
    by_id = {row["id"]: row for row in rows}
    expanded = []
    for item in ordered:
        row = by_id.get(item.get("sourceId"))
        if row is None:
            expanded.append(item)
            continue
        metadata = dict(item.get("metadata") or {})
        metadata.update(
            {
                "category": row["category"],
                "locationName": row["locationName"],
                "sourceType": "sop",
            }
        )
        expanded.append(
            {
                **item,
                "title": row["title"],
                "chunkText": row["content"] or "",
                "sourceType": "sop",
                "locationId": row["locationId"],
                "metadata": metadata,
            }
        )
    return expanded


def _presented_answer(chunks: list[dict], catalog: bool) -> str:
    """Clear fallback when a rewritten answer cannot be generated."""
    if catalog:
        grouped: dict[str, list[dict]] = {}
        for item in chunks:
            location_name = (item.get("metadata") or {}).get("locationName") or "this location"
            grouped.setdefault(location_name, []).append(item)
        blocks = []
        for location_name, items in grouped.items():
            sections = [f"Here are the guidelines staff should follow at {location_name}.", ""]
            for item in items:
                body = _as_paragraphs(_soften_wording(item.get("chunkText") or ""))
                sections.append(item["title"])
                sections.append("")
                sections.append(body or "No written content yet.")
                sections.append("")
            blocks.append("\n".join(sections).strip())
        return "\n\n".join(blocks)

    sections = []
    locations = []
    for item in chunks:
        metadata = item.get("metadata") or {}
        location_name = metadata.get("locationName") or "this location"
        if location_name not in locations:
            locations.append(location_name)
        body = _as_paragraphs(_soften_wording(item.get("chunkText") or ""))
        if not body:
            continue
        if len(chunks) == 1:
            sections.append(body)
            continue
        sections.append(f"{item.get('title') or 'Guideline'}\n\n{body}")
    if not sections:
        return "I could not find this in the guidelines for the locations you can access."
    where = locations[0] if len(locations) == 1 else "these locations"
    lead = f"At {where}, this is what staff should follow."
    return lead + "\n\n" + "\n\n".join(sections)


_FIGURE = re.compile(
    r"(?:\$\s*\d+(?:,\d{3})*(?:\.\d+)?)|(?:\d+(?:\.\d+)?\s*%)|(?:\bx\s*\d+\b)|(?:\b\d+(?:\.\d+)?\b)",
    re.IGNORECASE,
)
_DAY_WORDS = {
    "mon", "monday", "tue", "tues", "tuesday", "wed", "wednesday", "thu", "thur",
    "thurs", "thursday", "fri", "friday", "sat", "saturday", "sun", "sunday",
}


def _guideline_fact_lines(text: str) -> list[str]:
    """Separate facts in a short guideline that states several rules together."""
    if not text or len(text) > 1600:
        return []
    lines = []
    seen: set[str] = set()
    for raw in re.split(r"\n+", text):
        line = " ".join(raw.replace("•", " ").replace("*", " ").split()).strip(" .-")
        if len(line) < 8 or not re.search(r"\d", line):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(line)
    if len(lines) < 2:
        return []
    return lines


def _facts_for_chunks(chunks: list[dict]) -> list[str]:
    facts = []
    for chunk in chunks:
        title = chunk.get("title") or "Guideline"
        for line in _guideline_fact_lines(chunk.get("chunkText") or ""):
            facts.append(f"{title}: {line}")
    return facts


def _normalized_figures(text: str) -> list[str]:
    found = []
    for match in _FIGURE.finditer(text):
        figure = re.sub(r"\s+", "", match.group(0).lower())
        if figure not in found:
            found.append(figure)
    return found


def _answer_has_figure(answer: str, figure: str) -> bool:
    if figure.endswith("%"):
        number = re.escape(figure[:-1])
        if re.search(rf"(?<!\d){number}\s*%", answer):
            return True
        return re.search(rf"(?<!\d){number}\s*percent\b", answer, re.IGNORECASE) is not None
    if figure.startswith("x") and figure[1:].isdigit():
        number = re.escape(figure[1:])
        return re.search(
            rf"\bx\s*{number}\b|\b{number}\s+hosts?\b",
            answer,
            re.IGNORECASE,
        ) is not None
    number = figure[1:] if figure.startswith("$") else figure
    compact = re.sub(r"[\s$,]", "", answer.lower())
    return re.search(rf"(?<!\d){re.escape(number)}(?!\d)", compact) is not None


def _case_label(line: str) -> str:
    skip = _CATALOG_FILLER | _DAY_WORDS | {
        "all", "add", "adds", "added", "per", "each", "item", "items", "room", "rooms",
        "hour", "hours", "additional", "effective", "only", "must", "should", "half",
        "party", "parties", "gratuity", "host", "hosts",
    }
    for token in _tokens(line):
        if token in skip or len(token) < 4 or token.isdigit():
            continue
        return token
    return ""


def _line_covered(answer: str, line: str) -> bool:
    for figure in _normalized_figures(line):
        if not _answer_has_figure(answer, figure):
            return False
    label = _case_label(line)
    if label and label not in _tokens(answer):
        return False
    return True


def _uncovered_facts(answer: str, chunks: list[dict]) -> list[str]:
    missing = []
    for fact in _facts_for_chunks(chunks):
        line = fact.split(": ", 1)[-1]
        if not _line_covered(answer, line):
            missing.append(fact)
    return missing


def _chunk_tokens(chunk: dict) -> set[str]:
    return set(_tokens(f"{chunk.get('title') or ''} {chunk.get('chunkText') or ''}"))


def _focus_chunks(question: str, chunks: list[dict]) -> list[dict]:
    """Keep the guideline that contains the question's specific topic when others only share generic words."""
    if len(chunks) < 2:
        return chunks
    tokens = [token for token in _followup_content_tokens(question) if len(token) > 3]
    groups = []
    for token in tokens:
        hits = [chunk for chunk in chunks if token in _chunk_tokens(chunk)]
        if hits and len(hits) < len(chunks):
            groups.append(hits)
    if not groups:
        return chunks
    signatures = {tuple(chunk.get("sourceId") for chunk in hits) for hits in groups}
    if len(signatures) == 1:
        return groups[0]
    return chunks


def _copies_source(answer: str, chunks: list[dict]) -> bool:
    normalized_answer = " ".join(answer.lower().split())
    for chunk in chunks:
        words = re.findall(r"[a-z0-9']+", (chunk.get("chunkText") or "").lower())
        if len(words) < 12:
            continue
        for start in range(0, len(words) - 11):
            if " ".join(words[start : start + 12]) in normalized_answer:
                return True
    return False


def _generated_answer(
    question: str,
    chunks: list[dict],
    history: list[dict],
    catalog: bool = False,
    rewrite: bool = False,
    required_facts: list[str] | None = None,
) -> str | None:
    if not OPENAI_API_KEY:
        return None

    materials = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata") or {}
        category = metadata.get("category") or "Uncategorized"
        location_name = metadata.get("locationName") or "Unknown location"
        source_type = chunk.get("sourceType") or "sop"
        kind = "Document" if source_type == "document" else "Guideline"
        materials.append(
            f"[{index}] Location: {location_name}\n{kind}: {chunk['title']}\nCategory: {category}\n{chunk['chunkText']}"
        )
    if catalog:
        instruction = (
            "You are the Ease My Work assistant for HyperKidz staff. "
            "The user wants the location guidelines explained clearly. "
            "Cover every guideline listed. Start each rule with its title and a colon. "
            "Explain that rule either as a short paragraph or as bullet points. Use a paragraph when the rule is one idea, and bullets when it has several facts. Either form is acceptable. "
            "Do not use numbered lists, markdown headings, or bold. "
            "Do not wrap a sentence in parentheses or brackets. Parentheses are only for a short aside inside a sentence, such as an age or a price. "
            "Do not copy or paste the guideline text. "
            "Keep exact ages, prices, times, phone numbers, and other figures. "
            "Correct obvious spelling when you restate a rule, without changing the rule. "
            "Do not invent policies."
        )
    else:
        instruction = (
            "You are the Ease My Work assistant for HyperKidz staff. "
            "Write a clear answer a staff member can use right away. "
            "Use either a short paragraph or bullet points. Use a paragraph when the answer is one idea, and bullets when it has several facts. Either form is acceptable. "
            "Do not use numbered lists, markdown headings, or bold. "
            "Do not wrap a sentence in parentheses or brackets. Parentheses are only for a short aside inside a sentence, such as an age or a price. "
            "Use the guideline material only as the source of facts, and explain those facts in your own words. "
            "Do not quote, copy, or paste sentences from the guidelines. "
            "Do not start with 'From guideline' and do not present the reply as an excerpt. "
            "Include every point that answers the question, including details from the same guideline. "
            "When a guideline states several facts together, include every fact. "
            "Do not keep only the one case named in the question. "
            "Keep exact ages, prices, times, phone numbers, and other figures as written. "
            "Correct obvious spelling when you restate a rule, without changing the rule. "
            "Name the location. If several guidelines apply, combine them into one answer. "
            "The conversation is part of the question. A follow-up about a distinction, comparison, clarification, or 'that' refers to the earlier topic. "
            "Answer the follow-up from the guideline material, including cases the previous reply left out. "
            "If the material does not cover the question, say so plainly. "
            "Do not invent steps, prices, or policies."
        )
    messages = [{"role": "system", "content": instruction}]
    for turn in history[-6:]:
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:1000]})
    user_lines = [
        f"Guideline material:\n\n" + "\n\n".join(materials),
        "",
        f"Question: {question}",
    ]
    facts = required_facts if required_facts is not None else _facts_for_chunks(chunks)
    if len(facts) >= 2:
        user_lines.extend(
            [
                "",
                "This guideline states the following facts together. "
                "Include every fact in the answer, as its own sentence or its own bullet, and keep each figure exact:",
                *[f"- {fact}" for fact in facts],
            ]
        )
    if required_facts:
        user_lines.extend(
            [
                "",
                "The previous draft left these facts out. Add each of them.",
            ]
        )
    if history and _looks_like_followup(question):
        user_lines.extend(
            [
                "",
                "This question continues the conversation. Resolve it against the earlier topic. "
                "If it asks for a distinction or for cases separately, state each case in its own sentence or bullet, "
                "including cases the previous reply left out.",
            ]
        )
    if rewrite:
        user_lines.extend(
            [
                "",
                "Rewrite the answer in your own words. Do not reuse sentences from the guideline material.",
            ]
        )
    messages.append({"role": "user", "content": "\n".join(user_lines)})
    response = httpx.post(
        f"{OPENAI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json={
            "model": OPENAI_MODEL,
            "temperature": 0.2,
            "max_tokens": 2500 if catalog else 700,
            "messages": messages,
        },
        timeout=45,
    )
    response.raise_for_status()
    payload = response.json()
    text = str(payload["choices"][0]["message"]["content"] or "").strip()
    return _as_paragraphs(text) or None


def _answer_text(question: str, chunks: list[dict], history: list[dict], catalog: bool = False) -> tuple[str, str]:
    global _generation_unavailable
    if OPENAI_API_KEY and not _generation_unavailable:
        try:
            text = _generated_answer(question, chunks, history, catalog=catalog)
            if text and _copies_source(text, chunks):
                rewritten = _generated_answer(question, chunks, history, catalog=catalog, rewrite=True)
                if rewritten:
                    text = rewritten
            if text and not catalog:
                missing = _uncovered_facts(text, chunks)
                if missing:
                    completed = _generated_answer(
                        question,
                        chunks,
                        history,
                        catalog=catalog,
                        required_facts=missing,
                    )
                    if completed:
                        text = completed
            if text:
                return text, "generated"
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {401, 403}:
                _generation_unavailable = True
            print(f"Guideline answer generation failed: HTTP {exc.response.status_code}", flush=True)
        except Exception as exc:
            print(f"Guideline answer generation failed: {type(exc).__name__}", flush=True)
    return _presented_answer(chunks, catalog), "excerpt"


def answer_question(question: str, location_ids: list[str], history: list[dict]) -> dict:
    if not location_ids:
        return {
            "answer": "Your account does not have a location to search.",
            "mode": "excerpt",
            "needsIndex": False,
            "sources": [],
        }

    with connection() as conn:
        indexed = conn.execute(
            """
            SELECT count(*)::int AS chunks
            FROM "KnowledgeChunk"
            WHERE "locationId" = ANY(%s)
               OR ("sourceType" = 'document' AND "locationId" IS NULL)
            """,
            (location_ids,),
        ).fetchone()
    locations = _locations_for_ids(location_ids)
    if _is_catalog_question(question, [location["name"] for location in locations]):
        named = _locations_named_in_question(question, locations)
        target_ids = [location["id"] for location in named] if named else location_ids
        guidelines = _load_location_guidelines(target_ids)
        if guidelines:
            text, mode = _answer_text(question, guidelines, history, catalog=True)
            return {
                "answer": text,
                "mode": mode,
                "needsIndex": False,
                "sources": [_source_payload(item) for item in guidelines],
            }
        return {
            "answer": "There are no active location guidelines for the locations you can access.",
            "mode": "excerpt",
            "needsIndex": False,
            "sources": [],
        }

    if indexed["chunks"] == 0:
        return {
            "answer": "Location guidelines are not indexed yet. Use Update index, then ask again.",
            "mode": "excerpt",
            "needsIndex": True,
            "sources": [],
        }

    chunks = _search_with_memory(location_ids, question, history)
    if not chunks:
        return {
            "answer": "I could not find this in the guidelines or knowledge base for the locations you can access.",
            "mode": "excerpt",
            "needsIndex": False,
            "sources": [],
        }

    chunks = _with_full_guideline_text(chunks)
    focus_on = question
    if history and _looks_like_followup(question):
        anchor = _topic_anchor(history)
        if anchor:
            focus_on = anchor
    chunks = _focus_chunks(focus_on, chunks)
    text, mode = _answer_text(question, chunks, history)

    sources = []
    seen_sources: set[str] = set()
    for chunk in chunks:
        if chunk["sourceId"] in seen_sources:
            continue
        seen_sources.add(chunk["sourceId"])
        sources.append(_source_payload(chunk))

    return {
        "answer": text,
        "mode": mode,
        "needsIndex": False,
        "sources": sources,
    }
