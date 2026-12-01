import os
from pathlib import Path

from dotenv import load_dotenv

APP_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(APP_ROOT / ".env")

# The deployment directory is read-only on Vercel; /tmp is the only writable path there.
if os.environ.get("VERCEL"):
    os.environ["FASTEMBED_CACHE_PATH"] = "/tmp/fastembed"
else:
    os.environ.setdefault("FASTEMBED_CACHE_PATH", str(APP_ROOT / ".cache" / "fastembed"))

# The Next.js app queries through the transaction pooler. Use that same URL so the
# assistant stays on the connection that is already working. Fall back to DATABASE_URL
# when a session connection is the only one configured.
DATABASE_URL = (
    os.environ.get("DATABASE_TRANSACTION_POOLER_URL", "").strip()
    or os.environ.get("DATABASE_URL", "").strip()
)
SERVICE_SECRET = os.environ.get("RAG_SERVICE_SECRET", "").strip()
def _env_file_value(path: Path, key: str) -> str:
    if not path.is_file():
        return ""
    prefix = f"{key}="
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or not line.startswith(prefix):
            continue
        value = line[len(prefix) :].strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        return value.strip()
    return ""


OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    # The chat key lives with the Next.js app. Use it when this service has none of its own.
    OPENAI_API_KEY = _env_file_value(
        APP_ROOT.parent / "hyperkidz-ease-my-work" / ".env",
        "OPENAI_API_KEY",
    )
OPENAI_MODEL = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
# Shipped with the deployment so serverless cold starts never download the model.
EMBEDDING_MODEL_DIR = APP_ROOT / "models" / "bge-small-en-v1.5-onnx-q"

if not DATABASE_URL:
    raise RuntimeError("DATABASE_TRANSACTION_POOLER_URL or DATABASE_URL must be set.")
if not SERVICE_SECRET:
    raise RuntimeError("RAG_SERVICE_SECRET is not set.")
