from contextlib import asynccontextmanager
from datetime import date

from fastapi import Depends, FastAPI
from pydantic import BaseModel, ConfigDict, Field

from app.agent import run_agent
from app.case_rules import Case
from app.loader import load_chunks
from app.observability import setup_logging, trace_id
from app.review_queue import connect, list_pending, process_case
from app.search import SearchEngine
import secrets
from contextlib import asynccontextmanager
from datetime import date

from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from app.config import settings


resources = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    resources["engine"] = SearchEngine(load_chunks())
    yield
    resources.clear()


app = FastAPI(title="OpsIntel API", lifespan=lifespan)

def get_conn():
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()

def get_engine():
    return resources["engine"]

def get_agent():
    return run_agent

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(api_key_header)) -> None:
    expected = settings.api_key
    if expected is None:
        # Fail closed: a missing setting must never mean "open to everyone".
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API key is not configured on the server")
    if key is None or not secrets.compare_digest(key, expected.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key",
                            headers={"WWW-Authenticate": "ApiKey"})




class CaseRequest(BaseModel):

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    notice_date: date
    service: str = Field(min_length=1)
    denial_reason: str = Field(min_length=1)
    details: str = ""
    in_transition_period: bool = False
    health_in_jeopardy: bool = False

class CaseResponse(BaseModel):
    trace_id: str          # lets support find every log line for this request
    escalated: bool
    item_id: int | None
    answer: str


class QueueItem(BaseModel):
    id: int
    created_at: str
    service: str
    reason: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/cases", response_model=CaseResponse, dependencies=[Depends(require_api_key)])
def review(req: CaseRequest, conn=Depends(get_conn), engine=Depends(get_engine), agent=Depends(get_agent)):
    case = Case(**req.model_dump(), today=date.today())
    answer, item_id = process_case(engine, case, agent, conn)
    return CaseResponse(trace_id=trace_id.get(), escalated=item_id is not None,
                        item_id=item_id, answer=answer)


@app.get("/queue", response_model=list[QueueItem], dependencies=[Depends(require_api_key)])
def queue(conn=Depends(get_conn)):
    return [QueueItem(id=i.id, created_at=i.created_at, service=i.case.service, reason=i.reason)
            for i in list_pending(conn)]
