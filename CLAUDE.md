# OpsIntel — PriorAuth Case Desk

A copilot for healthcare operations staff that reviews Medicare Advantage prior-authorization denials. It finds the
reconsideration deadline, lists the action items and decides whether to escalate. All data is synthetic, and the corpus is
`data/corpus/*.md`.

Repo: github.com/PawnyCode/PriorAuth-Case-Desk (private). Work on `master`.

## Working with the user
The user is learning production AI engineering. By default, **teach**: explain each concept briefly, show complete code,
and let the user type it. Edit the files yourself only when they say "do it / fix it for me", then explain what changed.

## Architecture

```
Case (Pydantic) ─► compute_case_facts (CODE: deadline, days left, escalation rules)
                ─► agent(engine, case_text)       (LLM; any of the 4 implementations below)
                ─► enforce_escalation (CODE guardrail: a fired rule forces ESCALATE: yes)
```
`app/case_rules.py::review_case` is that pipeline. Safety-critical rules live in **code**, never only in a prompt:
- deadline = notice + 65 days
- escalate if ≤ 10 days are left or the deadline has passed
- escalate if `in_transition_period`
- escalate if `health_in_jeopardy`

### Agent implementations (all have the signature `(engine, case) -> str`, so they are interchangeable)
| Eval key | Function | File | Log labels |
|---|---|---|---|
| `single` | `run_agent` | `app/agent.py` (plain OpenAI SDK, `app/agent_loop.py::run_loop`) | `single` |
| `multi` | `run_supervisor` | `app/multi_agent.py` (supervisor + policy/workflow specialists as tools) | `supervisor`, `policy`, `workflow` |
| `langgraph` | `run_langgraph_agent` | `app/graph_agent.py` | `langgraph` |
| `langgraph_multi` | `run_langgraph_supervisor` | `app/graph_supervisor.py` | `lg_supervisor`, `lg_policy`, `lg_workflow` |

- `graph_agent.py::build_agent_graph(label, tools)` is the LangGraph factory (agent ⇄ ToolNode). `run_graph(...)` is the
  twin of `run_loop`: it returns a step-limit message instead of raising.
- Specialist graphs run **inside** the supervisor's tools (agents-as-tools). ToolNode runs parallel tool calls in threads.
  The trace_id still reaches them through a `ContextVar`.
- The LangGraph versions **import the prompts** from `agent.py` / `multi_agent.py`, so evals compare frameworks, not
  prompts. Change a prompt in one place only.
- The `doc_type` tool description exists twice, in `app/tools.py` (`TOOLS`) and in the `graph_agent.py` docstring. Keep
  them identical, and check the generated schema with `langchain_core.utils.function_calling.convert_to_openai_tool`.
- Retrieval: `app/search.py::SearchEngine` (BM25 + embeddings `all-MiniLM-L6-v2` + cross-encoder reranker).
- Surfaces: FastAPI `app/api.py` (`/health`, `POST /cases`, `GET /queue`; DI via `Depends`) and `streamlit_app.py`.
  Escalated cases go into a SQLite review queue (`app/review_queue.py`).
- Config: `app/config.py::Settings` (pydantic-settings, prefix `OPSINTEL_`, `OPENAI_API_KEY` as a `SecretStr`). Copy
  `.env.example` to `.env` to start.
- Observability: JSON logs in `logs/opsintel.jsonl` (`llm_call`, `tool_call`, `guardrail_override`, each with a trace_id).
  `python -m app.trace_report` summarizes tokens, latency and tool usage **by system**.

## Commands (Windows; always use the project venv, not Anaconda)
```powershell
.venv\Scripts\python -m pytest -q                                              # free: fake agents, no OpenAI calls
.venv\Scripts\python -m app.agent_eval --agents single langgraph               # costs OpenAI money
.venv\Scripts\python -m app.agent_eval --agents single --min-pass-rate 0.75    # the CI gate
.venv\Scripts\python -m app.trace_report
.venv\Scripts\python -m uvicorn app.api:app --reload
docker build -t opsintel-api .
docker run --rm --name opsintel -p 127.0.0.1:8000:8000 --env-file .env -v opsintel-data:/data opsintel-api
```

## Evaluation (`app/agent_eval.py`)
- 4 cases × `RUNS=3`. LLM agents are non-deterministic, so always ask whether a gap is **bigger than the noise** before
  concluding that one system is better.
- `check()` verifies:
  - the expected deadline is present
  - the ESCALATE line is correct
  - the required sources are cited
  - a **negative check**: no dates in the DEADLINE section other than the deadline, the notice date and today. It fails
    closed: a missing DEADLINE section is a failure.
- `tests/test_eval_check.py` tests the checker itself (free).
- Debugging order: eval FAIL lines → logs (tool args) → replay the logged queries through `search_policies` (no LLM) →
  prompt → model. Change **one knob at a time**, then re-measure.

## CI (GitHub Actions)
- `.github/workflows/ci.yml`: on every push and PR, runs `pytest -q` (CPU torch), then `docker build` (`needs: test`).
  Free.
- `.github/workflows/eval.yml`: on PRs and via the manual "Run workflow" button, runs the agent eval gate
  (`single`, ≥ 75%) using the `OPENAI_API_KEY` GitHub Secret, plus a trace report (`if: always()`). Costs about 2 cents
  per run.
- `pytest.ini` sets `pythonpath = .` so `app` can be imported.
- There is **no CD yet**. Deploying (ACR → Azure Container Apps) is a roadmap item.

## Docker
`python:3.13-slim`, CPU-only torch, HF models baked in (`HF_HUB_OFFLINE=1`), non-root `appuser`, SQLite and logs on the
`/data` volume, HEALTHCHECK on `/health`. Secrets come in at runtime (`--env-file`) and are never baked into the image.

## Security rules (must follow)
- The OpenAI key goes only in `.env` (gitignored), GitHub Secrets or the runtime env. Never put it in code, YAML, images,
  logs or chat.
- Never log PHI-like content (case text, answers, reviewer notes). Logs hold metadata and tool args only.
- Keep `.env`, `logs/`, `data/*.db` and `scratch*.py` out of git; `.dockerignore` keeps them out of the image.
- Commit with the GitHub noreply email. Never edit files in `site-packages`.

## Roadmap
1. API tests ✅
2. Config ✅
3. Docker ✅
4. CI + eval gate ✅
5. LangGraph rebuild:
   - 5a: single agent ✅ (on par with `single` within noise)
   - 5b: supervisor, built; next run `--agents multi langgraph_multi` and compare
6. Langfuse tracing (synthetic data only)
7. Azure: ACR + Container Apps, Key Vault + managed identity, Azure Files or PostgreSQL for the DB, budget alert, CD
   from Actions, and API-key auth on the API first
