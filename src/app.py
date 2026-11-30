"""
src/app.py — Streamlit multi-turn chat UI for the RAG pipeline (STM + LTM).

Run from the PROJECT ROOT (the chroma_store/, data/, and memory_store/ paths are relative):

    .\\.venv\\Scripts\\streamlit.exe run src/app.py
"""

import sys
import time
from pathlib import Path

# streamlit puts src/ on sys.path, not the project root — add the root so that
# `from src.rag_pipeline import ...` resolves the same way it does in the evals.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.memory import LongTermMemoryStore
from src.rag_pipeline import RagPipeline

ABSTENTION = "I don't have enough information in the course material to answer that."

st.set_page_config(page_title="LLM Evals TA", page_icon="🎓", layout="centered")


# the pipeline loads the vector store + downloads/loads the cross-encoder, so
# build it once per (fetch_k, top_k) combo instead of on every rerun
@st.cache_resource(show_spinner="Loading retriever and reranker…")
def get_pipeline(fetch_k: int, top_k: int) -> RagPipeline:
    return RagPipeline(fetch_k=fetch_k, top_k=top_k)


ltm_store = LongTermMemoryStore()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Retrieval settings")
    fetch_k = st.slider(
        "fetch_k — candidates from the vector store",
        min_value=5,
        max_value=30,
        value=10,
        help="How many chunks the bi-encoder over-retrieves before reranking.",
    )
    top_k = st.slider(
        "top_k — chunks kept after reranking",
        min_value=1,
        max_value=10,
        value=5,
        help="How many chunks the cross-encoder keeps and feeds to the generator.",
    )
    if top_k > fetch_k:
        st.warning("top_k is larger than fetch_k — you'll get at most fetch_k chunks.")

    st.divider()
    st.header("Memory (STM + LTM)")
    enable_stm = st.toggle("Short-Term Memory (STM)", value=True, help="Include recent turns and rewrite follow-up queries.")
    enable_ltm = st.toggle("Long-Term Memory (LTM)", value=True, help="Load PII-safe learning profile across sessions.")
    profile_id = st.text_input("Profile ID", value="default", help="Local profile name in memory_store/.")

    if enable_ltm:
        profile_data = ltm_store.load(profile_id)
        with st.expander("Saved LTM profile", expanded=False):
            if profile_data["updated_at"]:
                st.caption(f"Updated: {profile_data['updated_at']}")
            if profile_data["preferences"]:
                st.markdown("**Preferences:** " + "; ".join(profile_data["preferences"]))
            if profile_data["topics_explored"]:
                st.markdown("**Topics:** " + ", ".join(profile_data["topics_explored"]))
            if profile_data["weak_areas"]:
                st.markdown("**To reinforce:** " + ", ".join(profile_data["weak_areas"]))
            if profile_data["session_summaries"]:
                st.markdown("**Latest summary:** " + profile_data["session_summaries"][-1]["summary"])
            if not any([
                profile_data["preferences"],
                profile_data["topics_explored"],
                profile_data["weak_areas"],
                profile_data["session_summaries"],
            ]):
                st.caption("No saved memory for this profile yet.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Save to LTM", use_container_width=True, disabled=not st.session_state.messages):
                with st.spinner("Summarizing session (PII-safe)…"):
                    ltm_store.update_from_history(profile_id, st.session_state.messages)
                st.success("Saved!")
                st.rerun()
        with col2:
            if st.button("Clear LTM", use_container_width=True):
                ltm_store.clear(profile_id)
                st.rerun()

    st.divider()
    stream_responses = st.toggle("Stream responses", value=True)
    show_context = st.toggle("Show retrieved context", value=True)
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "Answers are grounded only in the course transcripts. If the material "
        "doesn't cover it, the assistant abstains."
    )


st.title("🎓 LLM Evals — Course TA")
st.caption("Ask anything about the course transcripts. Supports multi-turn follow-ups and cross-session learning memory.")


def render_context(
    context: list[str],
    latency: float | None = None,
    ttft: float | None = None,
    rewritten_query: str | None = None,
    original_query: str | None = None,
) -> None:
    """Show the retrieved chunks behind an answer in a collapsed expander."""
    label = f"📚 {len(context)} retrieved chunk{'s' if len(context) != 1 else ''}"
    if latency is not None:
        label += f" · {latency:.1f}s"
    if ttft is not None:
        label += f" (TTFT {ttft:.1f}s)"
    with st.expander(label):
        if rewritten_query and original_query and rewritten_query.strip() != original_query.strip():
            st.caption(f"Rewritten retrieval query: `{rewritten_query}`")
        for i, chunk in enumerate(context, start=1):
            st.markdown(f"**Chunk {i}**")
            st.text(chunk)
            if i != len(context):
                st.divider()


# replay the conversation so far
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and show_context and message.get("context"):
            render_context(
                message["context"],
                message.get("latency"),
                message.get("ttft"),
                message.get("rewritten_query"),
                message.get("original_query"),
            )


query = st.chat_input("e.g. What is the difference between online and offline eval?")

if query:
    prior_history = list(st.session_state.messages) if enable_stm else None
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            rag = get_pipeline(fetch_k, top_k)
            started = time.perf_counter()
            ttft: float | None = None
            rewritten_query: str | None = None

            if stream_responses:
                with st.spinner("Retrieving relevant course chunks…"):
                    prepared, token_iter = rag.stream(
                        query,
                        history=prior_history,
                        user_id=profile_id,
                        use_ltm=enable_ltm,
                    )
                context = prepared["context"]
                rewritten_query = prepared.get("rewritten_query")
                ttft_holder: list[float | None] = [None]

                def _timed_tokens():
                    for piece in token_iter:
                        if ttft_holder[0] is None:
                            ttft_holder[0] = time.perf_counter() - started
                        yield piece

                answer = st.write_stream(_timed_tokens())
                ttft = ttft_holder[0]
                latency = time.perf_counter() - started
            else:
                with st.spinner("Retrieving and generating…"):
                    result = rag.invoke(
                        query,
                        history=prior_history,
                        user_id=profile_id,
                        use_ltm=enable_ltm,
                    )
                latency = time.perf_counter() - started
                answer = result["answer"]
                context = result["context"]
                rewritten_query = result.get("rewritten_query")
                st.markdown(answer)
        except Exception as exc:  # missing store, Ollama offline, …
            st.error(f"Something went wrong: {exc}")
            st.session_state.messages.pop()  # drop the unanswered turn
        else:
            if answer.strip() == ABSTENTION:
                st.info("The assistant abstained — this isn't covered in the transcripts.")
            if show_context:
                render_context(context, latency, ttft, rewritten_query, query)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "context": context,
                    "latency": latency,
                    "ttft": ttft,
                    "rewritten_query": rewritten_query,
                    "original_query": query,
                }
            )
