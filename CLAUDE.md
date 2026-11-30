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
- Surfaces: FastAPI `app/api.py` and `streamlit_app.py`. Escalated cases go into a SQLite review queue
  (`app/review_queue.py`). Routing is fail-safe: only an explicit "ESCALATE: no" skips human review, and unclear or
  failed answers are queued. The system makes no coverage decisions and has no confidence score.
- API auth: `POST /cases` and `GET /queue` need the `X-API-Key` header, compared with `secrets.compare_digest`. A missing
  key returns 401. When the server has no key configured, it fails closed with 503. `/health` stays open for probes.
- Config: `app/config.py::Settings` (pydantic-settings, prefix `OPSINTEL_`). Settings include `OPENAI_API_KEY`,
  `OPSINTEL_API_KEY` and `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`/`LANGFUSE_BASE_URL`; the secrets are `SecretStr`.
  Copy `.env.example` to `.env` to start. Secret values may use only `A-Za-z0-9-_`, because `<>&|` break Windows
  `az.cmd`.
- Observability:
  - JSON logs in `logs/opsintel.jsonl` (`llm_call`, `tool_call`, `guardrail_override`, each with a trace_id).
    `python -m app.trace_report` summarizes tokens, latency and tool usage **by system**.
  - Langfuse (`app/tracing.py`) is optional. With no keys, tracing is OFF and there is no warning spam.
  - LangGraph: one `CallbackHandler`, attached ONLY at the top-level invoke; nested graphs inherit it.
  - Plain loop: `@traced` / `update_span` / `update_generation` in `agent_loop.py`.
  - `trace_attributes(name)` names the trace and stores `opsintel_trace_id` in the metadata.
  - The eval calls `flush_tracing()`.
  - Langfuse stores full prompts. That is fine for synthetic data only.

## Commands (Windows; always use the project venv, not Anaconda)
```powershell
.venv\Scripts\python -m pytest -q                                              # free: fake agents, no OpenAI calls
.venv\Scripts\python -m app.agent_eval --agents single langgraph               # costs OpenAI money
.venv\Scripts\python -m app.agent_eval --agents single --min-pass-rate 0.75    # the CI gate
.venv\Scripts\python -m app.trace_report
.venv\Scripts\python -m uvicorn app.api:app --reload
docker build -t opsintel-api .
docker run --rm --name opsintel -p 127.0.0.1:8000:8000 --env-file .env -v opsintel-data:/data opsintel-api
.venv\Scripts\python -m app.tracing                                            # Langfuse auth check
az containerapp logs show -g rg-opsintel -n opsintel-api --tail 50             # live app logs
az containerapp show -g rg-opsintel -n opsintel-api --query "properties.template.containers[0].image" -o tsv
```
In PowerShell, variable names are case-insensitive (`$h` and `$H` are the same variable), so use distinct names.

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

## CI/CD (GitHub Actions)
- `.github/workflows/ci.yml`:
  - `test`: `pytest -q` with CPU torch.
  - `docker`: a build check.
  - `deploy`: runs only for a push to `master` and `needs: test`. It logs in to Azure via **OIDC** (no stored secret),
    builds the image on the runner, pushes `opsintelacr32266.azurecr.io/opsintel-api:<git sha>`, runs
    `az containerapp update --image`, then a `/health` smoke test.
  - `az containerapp update --image` changes only the image; secrets, the volume and scaling are kept. Never redeploy
    from an old `--yaml` export.
- The deploy identity is the user-assigned identity `id-opsintel-github`, with **AcrPush** on the registry and
  **Contributor** on the app only. Its federated credential subject must use GitHub's ID format:
  `repo:PawnyCode@166350585/PriorAuth-Case-Desk@1458613037:ref:refs/heads/master`.
- `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_SUBSCRIPTION_ID` are repo Variables; Secrets are accepted too. A check
  step prints yes/no for each.
- `.github/workflows/eval.yml`: runs on PRs and via the manual button. It is the agent eval gate (`single`, ≥ 75%) using
  the `OPENAI_API_KEY` GitHub Secret, plus a trace report (`if: always()`). About 2 cents per run.
- `pytest.ini` sets `pythonpath = .` so `app` can be imported.
- Known waste: on `master` the image is built twice (the `docker` and `deploy` jobs).

## Docker
`python:3.13-slim`, CPU-only torch, HF models baked in (`HF_HUB_OFFLINE=1`), non-root `appuser` (uid 1000), SQLite and
logs on `/data`, HEALTHCHECK on `/health`. Secrets come in at runtime and are never baked into the image.

## Azure ("Azure for Students" subscription in a school tenant)
| Resource | Name | Region |
|---|---|---|
| Resource group | `rg-opsintel` | |
| Container Registry (Basic) | `opsintelacr32266` | eastasia |
| Key Vault (RBAC) | `kv-opsintel-4448` | eastasia |
| Container Apps environment | `opsintel-env` (WorkloadProfiles) | australiaeast |
| Container App | `opsintel-api`, URL `opsintel-api.icysea-7519a5a0.australiaeast.azurecontainerapps.io` | australiaeast |
| Storage account + file share | `stopsintel82430` / `opsintel-data` (1 GiB) | australiaeast |
| Deploy identity | `id-opsintel-github` | australiaeast |

- **App identity:** system-assigned. It has **AcrPull** on the registry and **Key Vault Secrets User** on the vault; the
  user has Key Vault Secrets Officer.
- **App secrets:** Key Vault references (`keyvaultref:<uri>,identityref:system`, no version, so the latest is used). The
  env vars use `secretref:`.
- **Storage:** Azure Files is mounted at `/data` with
  `mountOptions: uid=1000,gid=1000,dir_mode=0750,file_mode=0640,nobrl` (owner = appuser; `nobrl` for SQLite on SMB).
- **Scaling:** 1 CPU / 2Gi, `min-replicas 0` (cold starts), `max-replicas 1`, which is REQUIRED because SQLite has a
  single writer.
- **Constraints and lessons:**
  - Only these regions are allowed: australiaeast, japanwest, indonesiacentral, eastasia, malaysiawest.
  - **eastasia (Hong Kong) can't run the app: OpenAI returns 403 for that region.**
  - The subscription allows only **1 Container Apps environment**, so a region move means delete first, then create.
  - ACR Tasks (`az acr build`) are blocked, so images are built on the CI runner or locally.
  - Management actions require MFA. If `az` asks for a claims challenge, run `az login` again.
  - The preview `containerapp` extension defaults to the **Express** mode, so always pass
    `--environment-mode WorkloadProfiles`.
  - Deletes are asynchronous (`ScheduledForDelete`). Check that a resource is gone, and check `created` timestamps.
  - Smoke-test the critical path (`POST /cases`), not just `/health`.

## Security rules (must follow)
- Secrets (OpenAI, the API key, Langfuse) go only in `.env` (gitignored), Azure Key Vault or GitHub Secrets. Never put
  them in code, YAML, images, logs, command output or chat. Use `-o none` with `az keyvault secret set`, and never
  print `.env` values.
- Never log PHI-like content (case text, answers, reviewer notes). Logs hold metadata and tool args only.
- Keep `.env`, `logs/`, `data/*.db` and `scratch*.py` out of git; `.dockerignore` keeps them out of the image.
- Commit with the GitHub noreply email. Never edit files in `site-packages`.

## Roadmap
1. API tests ✅
2. Config ✅
3. Docker ✅
4. CI + eval gate ✅
5. LangGraph rebuild ✅
   - The single agent is at parity with `single` within noise.
   - Supervisor: 12/12 for both versions. The LangGraph version is about 33% faster (18s → 12s) because ToolNode runs
     the specialist calls in parallel, which also means more calls and tokens.
6. Langfuse tracing ✅
7. Azure ✅
   - API-key auth
   - Container Apps with managed identity
   - Key Vault
   - Azure Files
   - budget alert
   - CD via OIDC

Possible next steps:
- harder eval cases (the eval is saturated at 100%)
- self-consistency (several runs) as a confidence signal
- merge the `docker` and `deploy` jobs
- PostgreSQL to allow more than one replica
- Entra ID sign-in for real users
- timeouts for tail latency
