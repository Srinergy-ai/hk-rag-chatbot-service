from psycopg.types.json import Json

from app.chunking import chunk_guideline, document_hash
from app.db import connection
from app.embeddings import embed_passages, vector_literal
from app.extract import extract_document_text


def _fetch_sop(conn, sop_id: str):
    return conn.execute(
        """
        SELECT s.id, s.title, s.content, s.category, s."locationId", s."isActive", l.name AS "locationName"
        FROM "SOP" s
        JOIN "Location" l ON l.id = s."locationId"
        WHERE s.id = %s
        """,
        (sop_id,),
    ).fetchone()


def _fetch_document(conn, document_id: str):
    return conn.execute(
        """
        SELECT
          d.id,
          d."fileName",
          d."mimeType",
          d."locationId",
          d."uploadedById",
          l.name AS "locationName"
        FROM "KnowledgeDocument" d
        LEFT JOIN "Location" l ON l.id = d."locationId"
        WHERE d.id = %s
        """,
        (document_id,),
    ).fetchone()


def _replace_chunks(conn, sop: dict, chunks: list[str], vectors: list[list[float]], content_hash: str) -> int:
    conn.execute(
        'DELETE FROM "KnowledgeChunk" WHERE "sourceType" = %s AND "sourceId" = %s',
        ("sop", sop["id"]),
    )
    if not chunks:
        return 0

    metadata = Json(
        {
            "category": sop["category"],
            "locationName": sop["locationName"],
            "sourceType": "sop",
        }
    )
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        conn.execute(
            """
            INSERT INTO "KnowledgeChunk" (
                id, "sourceType", "sourceId", "locationId", title, "chunkText",
                embedding, "contentHash", metadata, "updatedAt", "sopId", "documentId"
            )
            VALUES (
                %s, 'sop', %s, %s, %s, %s,
                %s::extensions.vector, %s, %s, CURRENT_TIMESTAMP, %s, NULL
            )
            """,
            (
                f"{sop['id']}:{index}",
                sop["id"],
                sop["locationId"],
                sop["title"],
                chunk,
                vector_literal(vector),
                content_hash,
                metadata,
                sop["id"],
            ),
        )
    return len(chunks)


def _replace_document_chunks(
    conn,
    document: dict,
    chunks: list[str],
    vectors: list[list[float]],
    content_hash: str,
) -> int:
    conn.execute(
        'DELETE FROM "KnowledgeChunk" WHERE "sourceType" = %s AND "sourceId" = %s',
        ("document", document["id"]),
    )
    if not chunks:
        return 0

    location_name = document["locationName"] or "All locations"
    is_common = document["locationId"] is None
    metadata = Json(
        {
            "locationName": location_name,
            "fileName": document["fileName"],
            "uploadedById": document["uploadedById"],
            "sourceType": "document",
            "common": is_common,
        }
    )
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        conn.execute(
            """
            INSERT INTO "KnowledgeChunk" (
                id, "sourceType", "sourceId", "locationId", title, "chunkText",
                embedding, "contentHash", metadata, "updatedAt", "sopId", "documentId"
            )
            VALUES (
                %s, 'document', %s, %s, %s, %s,
                %s::extensions.vector, %s, %s, CURRENT_TIMESTAMP, NULL, %s
            )
            """,
            (
                f"{document['id']}:{index}",
                document["id"],
                document["locationId"],
                document["fileName"],
                chunk,
                vector_literal(vector),
                content_hash,
                metadata,
                document["id"],
            ),
        )
    return len(chunks)


def _passage_text(sop: dict, chunk: str) -> str:
    lines = [
        f"Location: {sop['locationName']}",
        f"Guideline: {sop['title']}",
    ]
    if sop["category"]:
        lines.append(f"Category: {sop['category']}")
    lines.extend(["", chunk])
    return "\n".join(lines)


def _embed_chunks(sop: dict, chunks: list[str]) -> list[list[float]]:
    return embed_passages([_passage_text(sop, chunk) for chunk in chunks])


def reindex_locations(location_ids: list[str]) -> dict:
    if not location_ids:
        return {"guidelines": 0, "chunks": 0, "updated": 0, "skipped": 0}

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT s.id, s.title, s.content, s.category, s."locationId", s."isActive",
                   l.name AS "locationName"
            FROM "SOP" s
            JOIN "Location" l ON l.id = s."locationId"
            WHERE s."isActive" = true AND s."locationId" = ANY(%s)
            """,
            (location_ids,),
        ).fetchall()
        existing_rows = conn.execute(
            """
            SELECT "sourceId", "contentHash", count(*)::int AS chunks
            FROM "KnowledgeChunk"
            WHERE "sourceType" = 'sop' AND "locationId" = ANY(%s)
            GROUP BY "sourceId", "contentHash"
            """,
            (location_ids,),
        ).fetchall()

    existing: dict[str, list[dict]] = {}
    for row in existing_rows:
        existing.setdefault(row["sourceId"], []).append(row)

    pending = []
    embed_inputs: list[str] = []
    skipped = 0
    for sop in rows:
        content_hash = document_hash(sop["title"], sop["category"], sop["content"] or "")
        known = existing.get(sop["id"], [])
        if len(known) == 1 and known[0]["contentHash"] == content_hash and known[0]["chunks"] > 0:
            skipped += 1
            continue
        chunks = chunk_guideline(sop["content"] or "")
        pending.append((sop, content_hash, chunks))
        embed_inputs.extend(_passage_text(sop, chunk) for chunk in chunks)

    vectors: list[list[float]] = []
    for start in range(0, len(embed_inputs), 64):
        vectors.extend(embed_passages(embed_inputs[start : start + 64]))

    cursor = 0
    written = 0
    with connection() as conn:
        for sop, content_hash, chunks in pending:
            sop_vectors = vectors[cursor : cursor + len(chunks)]
            cursor += len(chunks)
            written += _replace_chunks(conn, sop, chunks, sop_vectors, content_hash)
        conn.execute(
            """
            DELETE FROM "KnowledgeChunk" kc
            WHERE kc."sourceType" = 'sop'
              AND kc."locationId" = ANY(%s)
              AND NOT EXISTS (
                SELECT 1 FROM "SOP" s
                WHERE s.id = kc."sourceId" AND s."isActive" = true
              )
            """,
            (location_ids,),
        )

    return {
        "guidelines": len(rows),
        "chunks": written,
        "updated": len(pending),
        "skipped": skipped,
    }


def ingest_sop(sop_id: str) -> dict:
    with connection() as conn:
        sop = _fetch_sop(conn, sop_id)
        if sop is None or not sop["isActive"]:
            deleted = conn.execute(
                'DELETE FROM "KnowledgeChunk" WHERE "sourceType" = %s AND "sourceId" = %s',
                ("sop", sop_id),
            )
            return {"sopId": sop_id, "chunks": 0, "removed": deleted.rowcount}

        content_hash = document_hash(sop["title"], sop["category"], sop["content"] or "")
        existing = conn.execute(
            """
            SELECT "contentHash", count(*)::int AS chunks
            FROM "KnowledgeChunk"
            WHERE "sourceType" = 'sop' AND "sourceId" = %s
            GROUP BY "contentHash"
            """,
            (sop_id,),
        ).fetchall()
        if len(existing) == 1 and existing[0]["contentHash"] == content_hash and existing[0]["chunks"] > 0:
            return {"sopId": sop_id, "chunks": existing[0]["chunks"], "skipped": True}

    chunks = chunk_guideline((sop["content"] or ""))
    vectors = _embed_chunks(sop, chunks) if chunks else []
    with connection() as conn:
        written = _replace_chunks(conn, sop, chunks, vectors, content_hash)
    return {"sopId": sop_id, "chunks": written, "skipped": False}


def index_status(location_ids: list[str]) -> dict:
    if not location_ids:
        return {"chunks": 0, "guidelines": 0}
    with connection() as conn:
        row = conn.execute(
            """
            SELECT
              (
                SELECT count(*)::int FROM "KnowledgeChunk"
                WHERE "locationId" = ANY(%s)
                   OR ("sourceType" = 'document' AND "locationId" IS NULL)
              ) AS chunks,
              (SELECT count(*)::int FROM "SOP" WHERE "isActive" = true AND "locationId" = ANY(%s)) AS guidelines
            """,
            (location_ids, location_ids),
        ).fetchone()
    return {"chunks": row["chunks"], "guidelines": row["guidelines"]}


def _document_passage_text(document: dict, chunk: str) -> str:
    location_label = document["locationName"] or "All locations"
    return "\n".join(
        [
            f"Location: {location_label}",
            f"Document: {document['fileName']}",
            "",
            chunk,
        ]
    )


def ingest_document(document_id: str, file_name: str, mime_type: str, data: bytes) -> dict:
    with connection() as conn:
        document = _fetch_document(conn, document_id)
        if document is None:
            return {
                "documentId": document_id,
                "chunks": 0,
                "failed": True,
                "error": "Document not found",
            }

    try:
        text = extract_document_text(file_name or document["fileName"], mime_type or document["mimeType"], data)
    except Exception as exc:
        return {
            "documentId": document_id,
            "chunks": 0,
            "failed": True,
            "error": str(exc),
        }

    if not text.strip():
        with connection() as conn:
            conn.execute(
                'DELETE FROM "KnowledgeChunk" WHERE "sourceType" = %s AND "sourceId" = %s',
                ("document", document_id),
            )
        return {
            "documentId": document_id,
            "chunks": 0,
            "failed": True,
            "error": "No extractable text found in this file",
        }

    content_hash = document_hash(document["fileName"], None, text)
    with connection() as conn:
        existing = conn.execute(
            """
            SELECT "contentHash", count(*)::int AS chunks
            FROM "KnowledgeChunk"
            WHERE "sourceType" = 'document' AND "sourceId" = %s
            GROUP BY "contentHash"
            """,
            (document_id,),
        ).fetchall()
        if len(existing) == 1 and existing[0]["contentHash"] == content_hash and existing[0]["chunks"] > 0:
            return {
                "documentId": document_id,
                "chunks": existing[0]["chunks"],
                "skipped": True,
                "contentHash": content_hash,
            }

    chunks = chunk_guideline(text)
    vectors = embed_passages([_document_passage_text(document, chunk) for chunk in chunks]) if chunks else []
    with connection() as conn:
        written = _replace_document_chunks(conn, document, chunks, vectors, content_hash)
    return {
        "documentId": document_id,
        "chunks": written,
        "skipped": False,
        "contentHash": content_hash,
    }
