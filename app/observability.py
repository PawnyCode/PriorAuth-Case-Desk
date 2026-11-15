import json
import logging
import uuid
from contextvars import ContextVar
from pathlib import Path
from app.config import settings

LOG_DIR = settings.log_dir
trace_id: ContextVar[str] = ContextVar("trace_id", default="-")


class JsonFormatter(logging.Formatter):
    # Turns every log record into one line of JSON.
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "trace_id": trace_id.get(),
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(entry, default=str)


def setup_logging() -> None:
    root = logging.getLogger("opsintel")
    if root.handlers:          # Streamlit reruns the script: don't add handlers twice
        return
    root.setLevel(logging.INFO)

    LOG_DIR.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(LOG_DIR / "opsintel.jsonl", encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(JsonFormatter())

    root.addHandler(file_handler)
    root.addHandler(console_handler)


def start_trace() -> str:
    # Call once at the start of each case. Every log line after this carries the ID.
    new_id = uuid.uuid4().hex[:8]
    trace_id.set(new_id)
    return new_id
