# PriorAuth Case Desk

**An AI copilot for Medicare Advantage prior-authorization denial reviews: measured, guarded, and shipped.**

Healthcare operations staff must appeal a denied prior authorization within **65 days**, and urgent cases need a human
fast. The rules are spread across federal regulations and internal procedures. This system reads a denial, finds the
reconsideration deadline, recommends the documentation to add, cites its sources, and decides whether a human reviewer
must take over.

> **All data is synthetic.** Policy documents are summaries grounded in public CMS/eCFR rules (42 CFR 422, CMS-0057-F,
> CMS-4201-F) plus sample internal SOPs written for this project. No real patient information is used.

**It makes no coverage decisions.** It prepares the appeal, and people decide.

---

## Key design decision: code decides what must be right

An LLM can read and summarize policy, but it is not reliable enough for deadlines and safety decisions. So the
pipeline puts deterministic code on both sides of the model:

```mermaid
flowchart LR
    A[Denial case] --> B["CODE: verified facts<br/>deadline = notice + 65 days<br/>days left, escalation rules"]
    B --> C["LLM agent<br/>searches policy, writes<br/>action items + sources"]
    C --> D["CODE guardrail<br/>a fired rule forces<br/>ESCALATE: yes"]
    D --> E{Escalate?}
    E -- yes / unclear --> F[Human review queue]
    E -- explicit no --> G[Routine]
```

- **4 escalation rules live in code**, not in the prompt: the deadline has passed, ≤ 10 days are left, a new enrollee
  is in the 90-day transition period, or the physician indicates the patient's health is in jeopardy. If any rule
  fires, the guardrail overrides the LLM.
- **Fail-safe routing:** unclear or failed agent answers go to human review. Only an explicit "no" skips the queue.
- **The Q&A pipeline** escalates answers with low self-rated confidence **and answers that cite no evidence** (a
  grounding rule, because self-rated confidence proved unreliable).

## Architecture

| Layer | What |
|---|---|
| **Retrieval** | Hybrid search (BM25 + `all-MiniLM-L6-v2` embeddings, reciprocal rank fusion), a cross-encoder reranker, LLM query rewriting with **multi-query reranking** (each candidate keeps its best score across query variants) |
| **Agents** | The same task built **4 ways** and compared with one eval: a single agent and a supervisor with 2 specialists (agents-as-tools), each as **plain OpenAI SDK** and as **LangGraph** |
| **API** | FastAPI with Pydantic validation, dependency injection, API-key auth (constant-time compare, fails closed), a SQLite review queue |
| **UI** | Streamlit: ask policy questions, review a case, work the review queue (with similar past reviewer decisions) |
| **Observability** | Structured JSON logs with trace IDs, plus **Langfuse** traces (every LLM and tool call, tokens, cost, timeline) |
| **Delivery** | Docker, GitHub Actions CI/CD, Azure Container Apps, Key Vault, Azure Files |

## Evaluation

Three separate evals, each measuring a different layer.

**1. Retrieval:** 12 labeled questions.

| Method | Recall@3 | MRR |
|---|---|---|
| BM25 | 0.75 | 0.69 |
| Embeddings | 0.83 | 0.61 |
| Hybrid (fusion) | 0.83 | 0.66 |
| **Hybrid + cross-encoder reranker** | **0.92** | **0.88** |

Fusion alone *lowered* MRR below BM25; the reranker fixed it. Adding LLM query rewriting reached Recall@3 = 1.00, but
its MRR varies between runs (the rewrite step is non-deterministic), so I report it separately.

**2. Answer-level (RAG):** 8 questions, including 2 out-of-scope ones that must go to a human. **8 of 8 across 3 runs
(24/24)**, after adding the grounding rule (it was 23/24 before).

**3. Agent-level:** 4 realistic cases × 3 runs. Each answer is checked for the correct deadline, the correct
escalation decision, the required sources, and **no invented dates** (a negative check that fails closed).

| System | Pass | Avg time per case |
|---|---|---|
| Single agent (plain SDK) | 12/12 | ~6s |
| Single agent (LangGraph) | 12/12 | ~6s |
| Supervisor (plain SDK) | 12/12 | ~18s |
| Supervisor (LangGraph) | 12/12 | ~12s |

Langfuse timelines showed why the LangGraph supervisor is about 33% faster: it runs the specialist calls in parallel.
The trade-off is more specialist calls, so more tokens. A multi-agent case costs about $0.003. LLM agents are
non-deterministic, so every result is measured over multiple runs, and differences smaller than the run-to-run noise
are not treated as real.

## What went wrong, and how I fixed it

| Symptom | Root cause | Fix |
|---|---|---|
| The eval passed an answer containing an invented second deadline | The eval only checked that the right date was *present* | A negative check: no other dates allowed; it fails closed; unit tests for the checker |
| "Health in jeopardy" escalated only 1–3 times out of 3 | The only escalation left to LLM judgment | A structured intake field plus a code rule, so it is always 3/3 |
| The agent computed dates like "today + 65" | An outdated prompt line ("use the date tool for every date"), written before code owned the deadline | Rewrote the prompt; date-tool calls dropped to 0 |
| An out-of-scope question sometimes wasn't escalated | The model rated "high confidence" while saying the documents don't cover it | A grounding rule: no citations means human review (23/24 → 24/24) |
| Deployed, healthy, auth working, but the first real case returned a 500 error | The cloud region was one where the LLM provider rejects requests; the smoke tests never hit the LLM | Moved the app to a supported region, and smoke tests now cover the critical path |
| CD login to Azure was rejected | GitHub's OIDC token now includes immutable owner and repo IDs in its subject | Matched the trust rule to the exact claim (safer against repo-name takeover) |

## Deployment and CI/CD

```mermaid
flowchart LR
    P[git push master] --> T[pytest]
    T --> B[docker build]
    T --> D["deploy: OIDC login → build →<br/>push image:SHA to ACR →<br/>update Container App → smoke test"]
    PR[pull request] --> T2[pytest] & EV[LLM eval gate ≥ 75%]
```

- **Azure Container Apps:** HTTPS, scales to zero, max 1 replica (SQLite is single-writer).
- **Keyless CD:** GitHub Actions logs in with **OIDC** to a managed identity that has only push rights to the
  registry and update rights to this one app. Images are tagged with the **git commit SHA**, so every deployment is
  traceable and rollback means redeploying an older SHA.
- **Secrets in Key Vault**, read by the app's managed identity (read-only role). No secret values are stored in the
  app configuration or the image.
- **Persistent queue on Azure Files**, mounted at `/data`; it survives restarts and scale-to-zero.
- **Eval gate on pull requests:** a PR fails if the agent scores below 75%.
- **Docker:** CPU-only torch, models baked in (offline at runtime), non-root user, health check.

## Run it locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
cp .env.example .env               # then add your OPENAI_API_KEY and an OPSINTEL_API_KEY
```

```bash
pytest -q                                          # free: fake agents, no OpenAI calls
uvicorn app.api:app --reload                       # API docs at http://127.0.0.1:8000/docs
streamlit run streamlit_app.py                     # UI
python -m app.evaluate                             # retrieval eval
python -m app.answer_eval                          # answer-level eval (uses OpenAI)
python -m app.agent_eval --agents single langgraph # agent eval (uses OpenAI)
python -m app.trace_report                         # tokens, latency and tool usage by system
```

Langfuse tracing is optional: set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` to enable it.

Or with Docker:

```bash
docker build -t opsintel-api .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env -v opsintel-data:/data opsintel-api
```

## Project layout

```
app/
  case_rules.py        verified facts, escalation rules, guardrail (the review_case pipeline)
  agent.py, agent_loop.py              single agent + shared tool-calling loop (plain OpenAI SDK)
  multi_agent.py                       supervisor + policy/workflow specialists (agents-as-tools)
  graph_agent.py, graph_supervisor.py  the same two designs in LangGraph
  search.py, bm25.py, embeddings.py, hybrid.py, reranker.py   retrieval stack
  llm.py               grounded Q&A answers, query rewriting, escalation rules
  api.py               FastAPI service       review_queue.py   human review queue
  tracing.py           Langfuse (optional)   observability.py  JSON logs + trace IDs
  evaluate.py, answer_eval.py, agent_eval.py                  the three evals
data/corpus/           policy summaries + sample SOPs (markdown)
tests/                 pytest suite (no LLM calls)
.github/workflows/     ci.yml (test, build, deploy), eval.yml (LLM eval gate)
```

## Limitations and next steps

- The agent eval is small (4 cases) and saturated at 100%. Next: harder cases (missed deadlines, ambiguous wording,
  boundary cases).
- Self-rated LLM confidence is not calibrated. Next: self-consistency across runs as a real signal, and a retrieval
  relevance threshold as a second layer.
- SQLite limits the deployment to one replica. PostgreSQL would allow horizontal scaling.
- Real users would need Microsoft Entra ID sign-in and per-user audit. Real patient data would need a HIPAA BAA with
  vendors, PII masking in traces, and compliance review.
