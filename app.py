import os
import streamlit as st
import chromadb
from pypdf import PdfReader
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="PDF Study Buddy (RAG)", page_icon="📚")
st.title("📚 PDF Study Buddy (True RAG)")
st.caption("Powered by ChromaDB vector search and Google Gemini.")

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
    )
    if st.button("🗑️ Clear Chat"):
        st.session_state["messages"] = []
        st.rerun()


def chunk_pdf(uploaded_file, chunk_size=800, overlap=100):
    """Extracts text page-by-page and splits it into overlapping chunks."""
    reader = PdfReader(uploaded_file)
    chunks, metadatas, ids = [], [], []
    chunk_id = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        start = 0
        while start < len(text):
            chunk = text[start : start + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
                metadatas.append({"page": page_num})
                ids.append(f"chunk_{chunk_id}")
                chunk_id += 1
            start += chunk_size - overlap

    return chunks, metadatas, ids


@st.cache_resource
def get_chroma_client():
    return chromadb.Client()


if "messages" not in st.session_state:
    st.session_state["messages"] = []

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file:
    if st.session_state.get("indexed_file") != uploaded_file.name:
        with st.spinner("Chunking and indexing PDF into ChromaDB..."):
            chunks, metadatas, ids = chunk_pdf(uploaded_file)

            if not chunks:
                st.error(
                    "No selectable text was found in this PDF. "
                    "It may be a scanned/image-only PDF."
                )
                st.stop()

            chroma_client = get_chroma_client()

            try:
                chroma_client.delete_collection("pdf_chunks")
            except Exception:
                pass

            collection = chroma_client.create_collection(name="pdf_chunks")
            collection.add(documents=chunks, metadatas=metadatas, ids=ids)

            st.session_state["collection"] = collection
            st.session_state["indexed_file"] = uploaded_file.name
            st.session_state["chunk_count"] = len(chunks)
            st.session_state["messages"] = []

    st.success(
        f"Indexed **{uploaded_file.name}** into **{st.session_state['chunk_count']} searchable chunks**!"
    )

    # Display existing chat messages
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("🔍 View retrieved PDF chunks (Sources)"):
                    for doc, meta in msg["sources"]:
                        st.markdown(f"**Page {meta['page']}**")
                        st.caption(doc)

    # Chat input at the bottom
    if user_question := st.chat_input("Ask a question about your PDF..."):
        if not api_key:
            st.error("Please enter your Gemini API key in the sidebar.")
            st.stop()

        st.session_state["messages"].append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching vector database & generating answer..."):
                collection = st.session_state["collection"]
                results = collection.query(query_texts=[user_question], n_results=4)

                retrieved_docs = results["documents"][0]
                retrieved_metas = results["metadatas"][0]
                sources = list(zip(retrieved_docs, retrieved_metas))

                context = "\n\n".join(
                    f"[Page {meta['page']}]\n{doc}" for doc, meta in sources
                )

                # Include the last 6 messages for conversational context
                recent_history = "\n".join(
                    f"{m['role'].capitalize()}: {m['content']}"
                    for m in st.session_state["messages"][-6:-1]
                )

                prompt = (
                    f"Recent Conversation:\n{recent_history}\n\n"
                    f"Document Context:\n{context}\n\n"
                    f"Current Question: {user_question}"
                )

                try:
                    client = genai.Client(api_key=api_key)
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=(
                                "Answer strictly using the provided Document Context. "
                                "Use Recent Conversation only to understand follow-up references. "
                                "Cite page numbers (e.g., Page 3). If the answer is not in the "
                                "context, say 'I cannot find that in the uploaded PDF.'"
                            ),
                            temperature=0.3,
                        ),
                    )
                    answer = response.text
                    st.markdown(answer)

                    with st.expander("🔍 View retrieved PDF chunks (Sources)"):
                        for doc, meta in sources:
                            st.markdown(f"**Page {meta['page']}**")
                            st.caption(doc)

                    st.session_state["messages"].append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except Exception as e:
                    st.error(f"Error: {e}")