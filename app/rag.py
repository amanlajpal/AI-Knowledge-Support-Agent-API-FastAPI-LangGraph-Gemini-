"""RAG helper: splits documents into chunks and stores/searches them in FAISS."""

import os
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

INDEX_DIR = Path("data/faiss_index")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Create the Gemini embeddings client using GOOGLE_API_KEY."""
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def ingest_text(title: str, content: str) -> int:
    """Split text into chunks, embed them with Gemini, and save to local FAISS index.

    Returns the number of chunks added.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.create_documents(
        texts=[content],
        metadatas=[{"title": title}],
    )

    embeddings = _get_embeddings()

    if INDEX_DIR.exists():
        vector_store = FAISS.load_local(
            str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
        )
        vector_store.add_documents(chunks)
    else:
        INDEX_DIR.parent.mkdir(parents=True, exist_ok=True)
        vector_store = FAISS.from_documents(chunks, embeddings)

    vector_store.save_local(str(INDEX_DIR))
    return len(chunks)


def search_docs(query: str, k: int = 3) -> str:
    """Search the FAISS vector store and return the top-k matching chunks."""
    if not INDEX_DIR.exists():
        return "Knowledge base is empty. No documents have been ingested yet."

    embeddings = _get_embeddings()
    vector_store = FAISS.load_local(
        str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )
    results = vector_store.similarity_search(query, k=k)
    if not results:
        return "No relevant information found in the knowledge base."

    formatted = []
    for doc in results:
        source = doc.metadata.get("title", "Unknown")
        formatted.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)
