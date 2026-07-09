"""
AI PDF Chat Assistant — Streamlit entry point.

Run from the project root with:
    streamlit run src/pdf_assistant/app.py
"""

import sys
import os
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from pdf_assistant.config import settings
from pdf_assistant.rag_chain import RAGPipeline

# ---------------------------------------------------------------------------
st.set_page_config(page_title=settings.app_title, page_icon=settings.app_icon, layout="wide")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Gemini API Key", value=settings.gemini_api_key, type="password",
                             help="Get a free key at https://aistudio.google.com/app/apikey")
    chunk_size = st.number_input("Chunk size", 200, 2000, settings.chunk_size, step=50)
    chunk_overlap = st.number_input("Chunk overlap", 0, 500, settings.chunk_overlap, step=25)
    top_k = st.slider("Top-K retrieved chunks", 1, 10, settings.top_k)

    st.divider()
    st.subheader("📁 Upload PDF(s)")
    uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
    process_clicked = st.button("🔄 Process Document(s)", use_container_width=True)

    st.divider()
    if st.button("🗑️ Reset Everything", use_container_width=True):
        for key in ["pipeline", "chat_history", "chat_session", "processed_files"]:
            st.session_state.pop(key, None)
        st.rerun()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chat_session" not in st.session_state:
    st.session_state.chat_session = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

st.title(f"{settings.app_icon} {settings.app_title}")
st.caption("Upload PDFs, then chat, summarize, quiz, or get explanations — powered by Gemini + FAISS RAG.")

if not api_key:
    st.info("👈 Enter your free Gemini API key in the sidebar to begin.")
    st.stop()

# ---------------------------------------------------------------------------
# Process uploaded PDFs
# ---------------------------------------------------------------------------
if process_clicked:
    if not uploaded_files:
        st.warning("Please upload at least one PDF first.")
    else:
        with st.spinner("Extracting, chunking, and embedding document(s)..."):
            pipeline = RAGPipeline(api_key=api_key, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            processed_names = []
            for uploaded_file in uploaded_files:
                file_bytes = uploaded_file.read()
                pipeline.add_pdf_from_bytes(file_bytes, uploaded_file.name)
                processed_names.append(uploaded_file.name)

            st.session_state.pipeline = pipeline
            st.session_state.processed_files = processed_names
            st.session_state.chat_history = []
            st.session_state.chat_session = pipeline.start_chat_session()
        st.success(f"Processed: {', '.join(processed_names)} "
                   f"({len(pipeline.vector_store.chunks)} chunks indexed)")

pipeline: RAGPipeline = st.session_state.pipeline

if pipeline is None or not pipeline.vector_store.is_ready():
    st.info("👈 Upload PDF(s) and click **Process Document(s)** to get started.")
    st.stop()

st.caption(f"📄 Loaded: {', '.join(st.session_state.processed_files)}")

# ---------------------------------------------------------------------------
# Tabs for each feature
# ---------------------------------------------------------------------------
tab_chat, tab_summary, tab_quiz, tab_mcq, tab_explain = st.tabs(
    ["💬 Chat", "📝 Summary", "❓ Quiz", "🔘 MCQs", "💡 Explain"]
)

# --- Chat tab ---------------------------------------------------------------
with tab_chat:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a question about the document...")
    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("_Thinking..._")
            try:
                retrieved = pipeline.retrieve_chunks_with_metadata(user_prompt, k=top_k)
                answer = pipeline.generate_answer(user_prompt, retrieved)
                sources = ", ".join(sorted(set(f"{c['source']} p.{c['page']}" for c in retrieved)))
                full_answer = f"{answer}\n\n*Sources: {sources}*"
            except Exception as e:
                full_answer = f"⚠️ Error: {e}"
            placeholder.markdown(full_answer)

        st.session_state.chat_history.append({"role": "assistant", "content": full_answer})

# --- Summary tab -------------------------------------------------------------
with tab_summary:
    col1, col2 = st.columns(2)
    with col1:
        style = st.selectbox("Format", ["bullet points", "a short paragraph", "numbered list"])
    with col2:
        length = st.selectbox("Length", ["short", "medium", "long"])
    section_query = st.text_input("Optional: summarize a specific section/topic only")

    if st.button("Generate Summary"):
        with st.spinner("Generating summary..."):
            summary_text = pipeline.summarize(style, length, section_query or None)
        st.session_state["last_summary"] = summary_text

    if "last_summary" in st.session_state:
        st.markdown(st.session_state["last_summary"])
        st.download_button(
            "⬇️ Download Summary (.txt)",
            data=st.session_state["last_summary"],
            file_name="summary.txt",
            mime="text/plain",
        )

# --- Quiz tab -----------------------------------------------------------------
with tab_quiz:
    n_quiz = st.slider("Number of questions", 3, 15, 5, key="n_quiz")
    difficulty = st.selectbox("Difficulty", ["easy", "medium", "hard"])
    if st.button("Generate Quiz"):
        with st.spinner("Generating quiz questions..."):
            quiz_text = pipeline.generate_quiz(n_quiz, difficulty)
        st.session_state["last_quiz"] = quiz_text

    if "last_quiz" in st.session_state:
        st.markdown(st.session_state["last_quiz"])

# --- MCQ tab -------------------------------------------------------------------
with tab_mcq:
    n_mcq = st.slider("Number of MCQs", 3, 15, 5, key="n_mcq")
    if st.button("Generate MCQs"):
        with st.spinner("Generating MCQs..."):
            raw_json = pipeline.generate_mcqs(n_mcq)
        st.session_state["last_mcq_raw"] = raw_json

    if "last_mcq_raw" in st.session_state:
        raw = st.session_state["last_mcq_raw"].strip()
        # Defensive cleanup in case the model wraps output in markdown fences
        if raw.startswith("```"):
            raw = raw.strip("`")
            raw = raw.replace("json\n", "", 1)
        try:
            mcqs = json.loads(raw)
            for i, q in enumerate(mcqs, start=1):
                st.markdown(f"**Q{i}. {q['question']}**")
                for opt in q["options"]:
                    st.markdown(f"- {opt}")
                with st.expander("Show answer"):
                    st.markdown(f"✅ {q['answer']}")
        except Exception:
            st.warning("Could not parse MCQs as JSON — showing raw output instead.")
            st.text(raw)

# --- Explain tab ----------------------------------------------------------------
with tab_explain:
    topic = st.text_input("Optional: a specific topic/term to explain (leave blank for auto-detect)")
    if st.button("Explain"):
        with st.spinner("Generating explanation..."):
            explanation = pipeline.explain(topic or None)
        st.session_state["last_explanation"] = explanation

    if "last_explanation" in st.session_state:
        st.markdown(st.session_state["last_explanation"])