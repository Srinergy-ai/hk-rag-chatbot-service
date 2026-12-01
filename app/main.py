from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.config import SERVICE_SECRET
from app.answer import answer_question
from app.ingest import index_status, ingest_document, ingest_sop, reindex_locations

app = FastAPI(title="Ease My Work guideline assistant")


class IngestIn(BaseModel):
    sopId: str = Field(min_length=1, max_length=200)


class LocationsIn(BaseModel):
    locationIds: list[str] = Field(default_factory=list)


class HistoryTurn(BaseModel):
    role: str
    content: str = ""


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    locationIds: list[str] = Field(default_factory=list)
    history: list[HistoryTurn] = Field(default_factory=list)


def require_service_key(x_service_key: str | None) -> None:
    if not x_service_key or x_service_key != SERVICE_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/v1/ingest")
def ingest(body: IngestIn, x_service_key: str | None = Header(default=None)):
    require_service_key(x_service_key)
    return ingest_sop(body.sopId)


@app.post("/v1/ingest-document")
async def ingest_document_route(
    documentId: str = Form(...),
    file: UploadFile = File(...),
    x_service_key: str | None = Header(default=None),
):
    require_service_key(x_service_key)
    if not documentId.strip():
        raise HTTPException(status_code=400, detail="documentId is required")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    return ingest_document(
        documentId.strip(),
        file.filename or "document",
        file.content_type or "application/octet-stream",
        data,
    )


@app.post("/v1/reindex")
def reindex(body: LocationsIn, x_service_key: str | None = Header(default=None)):
    require_service_key(x_service_key)
    return reindex_locations(body.locationIds)


@app.post("/v1/status")
def status(body: LocationsIn, x_service_key: str | None = Header(default=None)):
    require_service_key(x_service_key)
    return index_status(body.locationIds)


@app.post("/v1/chat")
def chat(body: ChatIn, x_service_key: str | None = Header(default=None)):
    require_service_key(x_service_key)
    history = [{"role": turn.role, "content": turn.content} for turn in body.history]
    return answer_question(body.message.strip(), body.locationIds, history)
