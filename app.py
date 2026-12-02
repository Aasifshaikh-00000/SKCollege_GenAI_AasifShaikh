"""ClaimCheck - a lightweight, document-grounded insurance policy assistant.

Run with: streamlit run app.py
"""

import hashlib
import os
import re
import time
from typing import Any

import faiss
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

APP_NAME = "ClaimCheck"
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 160
TOP_K = 4

SYSTEM_INSTRUCTION = """You are ClaimCheck, a careful insurance policy document assistant. Answer strictly and exclusively from the supplied SOURCE EXCERPTS. Do not use outside knowledge, assumptions, or general insurance practices. Do not make up policy terms, dates, figures, exclusions, or citations. Never state or imply that a claim is approved. If the excerpts do not clearly answer the question, reply with exactly: I cannot find the answer to this question in the uploaded document. Otherwise give a concise, plain-English answer. It is fine to say the policy needs more information when that is what the excerpts show. Do not add source labels in the answer; the application shows the source evidence separately."""


def initialise_state() -> None:
    """Create persistent session keys once so chat does not re-index a file."""
    defaults: dict[str, Any] = {"file_hash": None, "index": None, "chunks": [], "messages": [], "document_name": None, "page_count": 0}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def make_chunks(pdf_bytes: bytes) -> tuple[list[dict[str, Any]], int]:
    """Extract PDF text and split it into overlapping, page-aware chunks."""
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    chunks: list[dict[str, Any]] = []
    for page_number, page in enumerate(document, start=1):
        text = re.sub(r"\s+", " ", page.get_text("text")).strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            piece = text[start : start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"text": piece, "page": page_number})
            if start + CHUNK_SIZE >= len(text):
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
    page_count = len(document)
    document.close()
    return chunks, page_count


def embed_texts(client: genai.Client, texts: list[str]) -> np.ndarray:
    """Embed in small batches to make longer policies friendly to API limits."""
    vectors: list[list[float]] = []
    batch_size = 100
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        while True:
            try:
                response = client.models.embed_content(model=EMBEDDING_MODEL, contents=batch, config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"))
                break
            except Exception as error:
                message = str(error)
                if "429" in message or "RESOURCE_EXHAUSTED" in message:
                    time.sleep(15)
                    continue
                raise
        vectors.extend(item.values for item in response.embeddings)
        if offset + batch_size < len(texts):
            time.sleep(1)
    matrix = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    return matrix


def build_index(client: genai.Client, chunks: list[dict[str, Any]]) -> faiss.Index:
    vectors = embed_texts(client, [chunk["text"] for chunk in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(client: genai.Client, question: str) -> list[dict[str, Any]]:
    """Return the most relevant evidence chunks and their similarity scores."""
    response = client.models.embed_content(model=EMBEDDING_MODEL, contents=question, config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"))
    query = np.asarray([response.embeddings[0].values], dtype="float32")
    faiss.normalize_L2(query)
    limit = min(TOP_K, len(st.session_state.chunks))
    scores, positions = st.session_state.index.search(query, limit)
    return [{**st.session_state.chunks[position], "score": float(score)} for score, position in zip(scores[0], positions[0]) if position >= 0]


def answer_question(client: genai.Client, question: str, sources: list[dict[str, Any]]) -> str:
    context = "\n\n".join(f"SOURCE EXCERPT {number} | PAGE {source['page']}\n{source['text']}" for number, source in enumerate(sources, start=1))
    prompt = f"SOURCE EXCERPTS:\n{context}\n\nUSER QUESTION:\n{question}"
    response = client.models.generate_content(model=CHAT_MODEL, contents=prompt, config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION, temperature=0))
    return (response.text or "I cannot find the answer to this question in the uploaded document.").strip()


def reset_document() -> None:
    for key in ("file_hash", "index", "chunks", "document_name", "page_count"):
        st.session_state[key] = [] if key == "chunks" else None
    st.session_state.messages = []


def snippet(text: str, length: int = 300) -> str:
    return text if len(text) <= length else text[:length].rstrip() + "..."


def apply_style() -> None:
    st.markdown("""<style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
      :root { --ink:#14231d; --muted:#63736b; --line:#dbe6dd; --lime:#c7f36b; --cream:#fbfcf8; }
      .stApp { background:var(--cream); color:var(--ink); font-family:'DM Sans',sans-serif; }
      [data-testid='stSidebar'] { background:#f1f6f0; border-right:1px solid var(--line); }
      [data-testid='stSidebar'] * { font-family:'DM Sans',sans-serif; }
      .hero { padding:1.2rem 0 .8rem; animation:rise .45s ease-out; }
      .eyebrow { color:#4d6d58; font-size:.74rem; letter-spacing:.13em; font-weight:700; text-transform:uppercase; }
      .hero h1 { font-family:'Playfair Display',Georgia,serif; font-size:3rem; margin:.15rem 0 .4rem; line-height:1; letter-spacing:-.04em; }
      .hero p { color:var(--muted); max-width:600px; margin:0; font-size:1rem; }
      .trust-strip { display:flex; gap:.55rem; flex-wrap:wrap; margin:1.15rem 0 1.3rem; }
      .trust-pill { background:#fff; border:1px solid var(--line); border-radius:999px; padding:.35rem .68rem; font-size:.76rem; color:#446150; }
      .evidence-card { background:#fff; border:1px solid var(--line); border-left:4px solid var(--lime); border-radius:10px; padding:.75rem .9rem; margin:.45rem 0; color:#4b5b53; font-size:.88rem; }
      .evidence-label { color:#2f6542; font-weight:700; font-size:.73rem; text-transform:uppercase; letter-spacing:.06em; margin-bottom:.25rem; }
      .stButton>button { background:var(--ink); color:white; border:0; border-radius:9px; font-weight:600; transition:transform .18s ease,background .18s ease; }
      .stButton>button:hover { background:#274638; transform:translateY(-1px); color:white; }
      [data-testid='stChatMessage'] { border:1px solid var(--line); border-radius:14px; padding:.3rem .2rem; background:rgba(255,255,255,.72); }
      @keyframes rise { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
    </style>""", unsafe_allow_html=True)


def render_sources(sources: list[dict[str, Any]]) -> None:
    with st.expander("View source evidence", expanded=False):
        for source in sources:
            st.markdown(f"<div class='evidence-card'><div class='evidence-label'>Page {source['page']}</div>{snippet(source['text'])}</div>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="ClaimCheck | Policy answers", page_icon="✦", layout="wide")
    initialise_state()
    apply_style()
    api_key = os.getenv("GEMINI_API_KEY")
    with st.sidebar:
        st.markdown("## ✦ ClaimCheck")
        st.caption("Document-grounded policy clarity")
        st.divider()
        uploaded_file = st.file_uploader("Upload policy PDF", type="pdf")
        if uploaded_file:
            st.caption(f"Selected: {uploaded_file.name}")
        if st.session_state.document_name:
            st.success(f"Ready: {st.session_state.document_name}")
            st.caption(f"{st.session_state.page_count} pages · {len(st.session_state.chunks)} evidence passages")
        if st.button("Clear document & chat", use_container_width=True, disabled=not st.session_state.document_name):
            reset_document()
            st.rerun()
        st.divider()
        st.markdown("**How ClaimCheck answers**")
        st.caption("It finds the closest policy passages first, then answers only from those passages. Every reply includes inspectable evidence.")
        st.caption("Not a claim decision or legal advice.")
    st.markdown("""<section class="hero"><div class="eyebrow">Your policy, made readable</div><h1>Answers with receipts.</h1><p>Ask about cover, exclusions, limits or waiting periods. ClaimCheck keeps every answer tied to the policy you uploaded.</p></section><div class="trust-strip"><span class="trust-pill">PDF-only evidence</span><span class="trust-pill">Page-level citations</span><span class="trust-pill">No document saved</span></div>""", unsafe_allow_html=True)
    if not api_key:
        st.warning("Add your GEMINI_API_KEY to a local .env file before indexing a document. See .env.example.")
        return
    client = genai.Client(api_key=api_key)
    if uploaded_file:
        pdf_bytes = uploaded_file.getvalue()
        current_hash = hashlib.sha256(pdf_bytes).hexdigest()
        if current_hash != st.session_state.file_hash:
            try:
                with st.spinner("Reading your policy and preparing its evidence map..."):
                    chunks, page_count = make_chunks(pdf_bytes)
                    if not chunks:
                        st.error("No readable text was found in this PDF. Try a text-based PDF rather than a scan.")
                        return
                    st.session_state.index = build_index(client, chunks)
                    st.session_state.chunks = chunks
                    st.session_state.file_hash = current_hash
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.page_count = page_count
                    st.session_state.messages = []
                st.success("Policy indexed. Ask your first question below.")
            except Exception as error:
                st.error(f"Could not index this document: {error}")
                return
    if st.session_state.index is None:
        st.info("Start by uploading a policy PDF from the sidebar.")
        return
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message["sources"])
    question = st.chat_input("Ask a question about this policy...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Checking the policy evidence..."):
                try:
                    sources = retrieve(client, question)
                    answer = answer_question(client, question, sources)
                    st.markdown(answer)
                    render_sources(sources)
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                except Exception as error:
                    st.error(f"I could not answer that question: {error}")


if __name__ == "__main__":
    main()
