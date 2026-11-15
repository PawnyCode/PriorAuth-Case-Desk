import streamlit as st

from app.llm import generate_answer, rewrite_query
from app.loader import load_chunks
from app.search import SearchEngine

st.set_page_config(page_title="OpsIntel", page_icon=":🩺:", layout="wide")

@st.cache_resource
def get_search_engine():
    return SearchEngine(load_chunks())

FILTERS = {
    'All documents': None,
    'Regulations only': ['regulation_summary'],
    'SOPs only': ['sop'],
}
choice = st.sidebar.radio("Search in", list(FILTERS.keys()))

# ---------- Header ----------
st.title("🩺 OpsIntel")
st.caption("Evidence-grounded answers for Medicare Advantage prior-authorization denials")

engine = get_search_engine()
question = st.text_input("Ask a question",
                         placeholder="How many days does a member have to file an appeal?")

# ---------- Answer ----------
if question:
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

    # ---------- Behind the scenes (great for demos) ----------
    with st.expander("How OpsIntel searched"):
        st.write("**Also searched for:**", rewrites)
        st.write("**Top results after reranking:**")
        for r in results:
            st.write(f"{r.rank}. {r.chunk.citation}  (score {r.score:.2f})")