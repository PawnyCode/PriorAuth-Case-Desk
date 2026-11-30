from datetime import date

import streamlit as st

from app.agent import run_agent
from app.case_rules import Case
from app.llm import generate_answer, rewrite_query
from app.loader import load_chunks
from app.review_queue import connect, list_pending, process_case, resolve
from app.search import SearchEngine
from app.case_memory import find_similar_decisions
from app.observability import setup_logging


st.set_page_config(page_title="PriorAuth Case Desk", page_icon="🩺", layout="wide")
setup_logging()


@st.cache_resource
def get_search_engine():
    return SearchEngine(load_chunks())


FILTERS = {
    "All documents": None,
    "Regulations only": ["regulation_summary"],
    "SOPs only": ["sop"],
}


# ---------- Page 1: ask a policy question (Phase 3) ----------
def page_ask(engine):
    choice = st.sidebar.radio("Search in", list(FILTERS.keys()))
    question = st.text_input("Ask a question",
                             placeholder="How many days does a member have to file an appeal?")
    if not question:
        return

    with st.spinner("Searching the policies and writing an answer..."):
        rewrites = rewrite_query(question)
        results = engine.search(question, top_k=5, doc_types=FILTERS[choice], extra_queries=rewrites)
        answer = generate_answer(question, results)

    if answer.escalate:
        st.error(f"⚠️ Escalate to a human reviewer: {answer.escalation_reason}")

    st.subheader("Answer")
    st.write(answer.answer)
    badge = {"high": "🟢", "medium": "🟡", "low": "🔴"}[answer.confidence]
    st.caption(f"{badge} Confidence: {answer.confidence}")

    st.subheader("Sources")
    if not answer.citations:
        st.write("No sources cited.")
    for n in answer.citations:
        if 1 <= n <= len(results):                     # never trust the LLM's numbers blindly
            r = results[n - 1]
            with st.expander(f"[{n}] {r.chunk.citation}", expanded=True):
                for sentence in r.evidence:
                    st.markdown(f"> {sentence}")

    with st.expander("How PriorAuth Case Desk searched"):
        st.write("**Also searched for:**", rewrites)
        for r in results:
            st.write(f"{r.rank}. {r.chunk.citation}  (score {r.score:.2f})")


def show_similar_decisions(engine, conn, case):
    similar = find_similar_decisions(engine.embeddings.model, conn, case)
    if not similar:
        return
    st.markdown("**🧠 Similar past decisions** (for context only; policy still comes from the documents):")
    for d in similar:
        icon = "✅" if d.status == "approved" else "❌"
        st.info(f"{icon} #{d.item_id} · {d.service}: {d.denial_reason} · **{d.status}** by {d.reviewer} "
                f"(similarity {d.similarity})\n\nNote: {d.reviewer_note or '(none)'}")


# ---------- Page 2: review a denial case (Phase 4 agent + Phase 5 queue) ----------
def page_review_case(engine, conn):
    st.subheader("Review a denial case")
    with st.form("case_form"):
        notice_date = st.date_input("Denial notice date")
        service = st.text_input("Service", placeholder="knee replacement")
        denial_reason = st.text_input("Denial reason", placeholder="missing recent clinical notes")
        details = st.text_area("Details (optional)")
        in_transition = st.checkbox("New enrollee in an active course of treatment (90-day transition period)")
        in_jeopardy = st.checkbox("Physician says a standard timeframe could seriously jeopardize the patient's health")
        submitted = st.form_submit_button("Review case")

    if not submitted:
        return
    if not service.strip() or not denial_reason.strip():
        st.error("Service and denial reason are required.")
        return

    case = Case(notice_date=notice_date, today=date.today(), service=service,
                denial_reason=denial_reason, details=details, in_transition_period=in_transition,
                health_in_jeopardy=in_jeopardy)

    with st.spinner("The agent is reviewing the case..."):
        answer, item_id = process_case(engine, case, run_agent, conn)

    if item_id is None:
        st.success("✅ Routine case: no escalation needed.")
    else:
        st.warning(f"⚠️ Escalated: sent to the review queue as item #{item_id}.")
    st.markdown(answer)

    show_similar_decisions(engine, conn, case)



# ---------- Page 3: the human review queue ----------
def page_queue(engine, conn):
    pending = list_pending(conn)
    st.subheader(f"Review queue ({len(pending)} pending)")
    st.caption("Approve = the agent's plan is correct, proceed. Reject = the plan is wrong, handle manually.")
    if not pending:
        st.info("No cases waiting for review.")
        return

    for item in pending:
        c = item.case
        with st.expander(f"#{item.id} · {c.service} · notice {c.notice_date} · queued {item.created_at}"):
            st.error(f"Why it's here: {item.reason}")
            st.write(f"**Denial reason:** {c.denial_reason}")
            if c.details:
                st.write(f"**Details:** {c.details}")
            st.markdown("**Agent's answer:**")
            st.markdown(item.agent_answer)
            show_similar_decisions(engine, conn, c)


            reviewer = st.text_input("Your name", key=f"reviewer_{item.id}")
            note = st.text_area("Decision note", key=f"note_{item.id}")
            col1, col2 = st.columns(2)
            decision = None
            if col1.button("✅ Approve", key=f"approve_{item.id}"):
                decision = "approved"
            if col2.button("❌ Reject", key=f"reject_{item.id}"):
                decision = "rejected"

            if decision:
                try:
                    resolve(conn, item.id, decision, reviewer, note)
                except ValueError as e:
                    st.error(str(e))          # e.g. a missing reviewer name
                else:
                    st.rerun()                # refresh: the item leaves the queue


# ---------- Main ----------
st.title("🩺 PriorAuth Case Desk")
st.caption("Evidence-grounded answers for Medicare Advantage prior-authorization denials")

engine = get_search_engine()
conn = connect()      # a new connection each rerun (SQLite connections can't be shared across threads)

page = st.sidebar.radio("Page", ["Ask a question", "Review a case", "Review queue"])
if page == "Ask a question":
    page_ask(engine)
elif page == "Review a case":
    page_review_case(engine, conn)
else:
    page_queue(engine, conn)
