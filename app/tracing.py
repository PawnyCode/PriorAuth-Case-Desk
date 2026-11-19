from functools import lru_cache

from langfuse import Langfuse

from app.config import settings

from contextlib import nullcontext
from functools import lru_cache

from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler

from app.config import settings
from app.observability import trace_id
from langfuse import Langfuse, observe, propagate_attributes




@lru_cache(maxsize=1)            # create the client ONCE, then reuse it
def init_tracing() -> Langfuse | None:
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None              # no keys (tests, CI) → tracing OFF, the app still works
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
    )

def langgraph_callbacks() -> list:
    # Attach ONLY at the top-level invoke. Nested graphs inherit it (no duplicate traces).
    if init_tracing() is None:
        return []
    return [CallbackHandler(public_key=settings.langfuse_public_key)]


def trace_attributes(name: str):
    # Names the Langfuse trace and links it to OUR trace_id, so logs ↔ Langfuse can be matched.
    if init_tracing() is None:
        return nullcontext()          # a "do nothing" with-block when tracing is off
    return propagate_attributes(trace_name=name, tags=[name],
                                metadata={"opsintel_trace_id": trace_id.get()})


def flush_tracing() -> None:
    # Spans are sent in the background. Short scripts (the eval) must flush before exiting.
    client = init_tracing()
    if client is not None:
        client.flush()

def traced(**kwargs):
    # @observe when tracing is ON; a do-nothing decorator when OFF (no warning spam in tests/CI).
    if init_tracing() is None:
        return lambda fn: fn
    return observe(**kwargs)


def update_span(**fields) -> None:
    client = init_tracing()
    if client is not None:
        client.update_current_span(**fields)


def update_generation(**fields) -> None:
    client = init_tracing()
    if client is not None:
        client.update_current_generation(**fields)




if __name__ == "__main__":
    client = init_tracing()
    if client is None:
        print("Langfuse keys not set: tracing is OFF")
    else:
        print("Langfuse auth OK:", client.auth_check())
