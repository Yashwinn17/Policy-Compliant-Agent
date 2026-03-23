"""
Advanced Vector Store — Day 5 Core Concept.

DAY 4 vs DAY 5 RAG:

Day 4 (Basic RAG):
- 20 short documents (one recall each)
- Simple similarity search
- One query → top K results
- No chunking needed (each doc was small)

Day 5 (Advanced RAG):
- One LARGE document (50+ page handbook)
- TEXT SPLITTING into overlapping chunks
- MULTI-QUERY retrieval (generate multiple search queries from one question)
- METADATA ENRICHMENT (section headers, policy numbers)
- CONTEXTUAL RETRIEVAL (each chunk knows its parent section)

WHY ADVANCED RAG MATTERS:
Basic RAG on a large document fails because:
1. A 50-page doc as one embedding = too vague, matches everything poorly
2. A naive split at 500 chars = breaks context mid-sentence
3. One search query = misses relevant sections phrased differently

Advanced RAG solves all three.
"""

import re
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.llm_provider import get_embeddings


def load_policy_document(path: str = "data/employee_handbook.md") -> str:
    """Load the raw policy document."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Policy document not found at {path}")
    return p.read_text(encoding="utf-8")


def split_into_chunks(text: str) -> list[Document]:
    """
    Split the document into overlapping chunks with metadata.

    DAY 5 KEY CONCEPT: TEXT SPLITTING

    Why RecursiveCharacterTextSplitter?
    It tries to split at natural boundaries in this priority:
    1. Double newlines (paragraph breaks)
    2. Single newlines (line breaks)
    3. Sentences (periods)
    4. Words (spaces)
    
    This keeps paragraphs together when possible.

    Why overlap?
    If a question spans two chunks, the overlap ensures
    the answer isn't lost at the boundary. 100 char overlap
    means the last 100 chars of chunk N appear at the start
    of chunk N+1.

    Why 800 chars?
    - Too small (200): loses context, retrieves fragments
    - Too large (2000): too vague, matches too broadly
    - 800: sweet spot for policy sections (~1-2 paragraphs)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    section_pattern = re.compile(r"^#\s+SECTION\b")
    subsection_pattern = re.compile(r"^##\s+(\d+\.\d+)\s+")

    documents = []
    current_section = "General"
    current_subsection = ""
    current_lines: list[str] = []
    chunk_id = 0

    def flush_current_block() -> None:
        nonlocal chunk_id
        if not current_lines or not current_subsection:
            return

        block_text = "\n".join(current_lines).strip()
        if not block_text:
            return

        for chunk in splitter.split_text(block_text):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "chunk_id": chunk_id,
                        "section": current_section,
                        "subsection": current_subsection,
                        "chunk_size": len(chunk),
                        "source": "employee_handbook.md",
                    },
                )
            )
            chunk_id += 1

    for line in text.splitlines():
        stripped = line.strip()

        if section_pattern.match(stripped):
            flush_current_block()
            current_lines = []
            current_section = stripped.replace("#", "").strip()
            continue

        if subsection_pattern.match(stripped):
            flush_current_block()
            current_subsection = stripped.replace("##", "").strip()
            current_lines = [stripped]
            continue

        if current_subsection:
            current_lines.append(line)

    flush_current_block()
    return documents


def build_vectorstore(
    documents: list[Document],
    save_path: str = "data/vectorstore",
) -> FAISS:
    """Embed chunks and store in FAISS."""
    embeddings = get_embeddings()
    print(f"Embedding {len(documents)} chunks...")
    vectorstore = FAISS.from_documents(documents, embeddings)

    save_dir = Path(save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_dir))
    print(f"Vector store saved to {save_path}")
    return vectorstore


def load_vectorstore(save_path: str = "data/vectorstore") -> FAISS:
    embeddings = get_embeddings()
    return FAISS.load_local(save_path, embeddings, allow_dangerous_deserialization=True)


def get_or_build_vectorstore(
    doc_path: str = "data/employee_handbook.md",
    save_path: str = "data/vectorstore",
) -> FAISS:
    save_dir = Path(save_path)
    if save_dir.exists() and (save_dir / "index.faiss").exists():
        print("Loading existing vector store...")
        return load_vectorstore(save_path)
    else:
        print("Building new vector store...")
        text = load_policy_document(doc_path)
        documents = split_into_chunks(text)
        return build_vectorstore(documents, save_path)


def multi_query_retrieve(
    vectorstore: FAISS,
    original_query: str,
    llm,
    k: int = 4,
) -> list[Document]:
    """
    DAY 5 KEY CONCEPT: MULTI-QUERY RETRIEVAL

    Problem: One query might miss relevant chunks phrased differently.
    "How much PTO do I get?" might miss a chunk titled "Vacation Policy."

    Solution: Generate 3 alternative queries from the original,
    search with ALL of them, and combine the results.

    "How much PTO do I get?" generates:
    → "paid time off accrual rate"
    → "vacation days per year"
    → "annual leave policy"

    Each query retrieves different (but relevant) chunks.
    Union of all results = much better coverage.
    """
    from langchain_core.messages import HumanMessage

    # Generate alternative queries
    alt_query_prompt = (
        f"Generate 3 alternative search queries for finding information about: '{original_query}'\n"
        f"These queries will be used to search an employee handbook/policy document.\n"
        f"Make each query use different keywords and phrasing.\n"
        f"Return ONLY the 3 queries, one per line. No numbering, no explanation."
    )

    try:
        response = llm.invoke([HumanMessage(content=alt_query_prompt)])
        alt_queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()][:3]
    except Exception:
        alt_queries = []

    # Search with original + alternatives
    all_queries = [original_query] + alt_queries
    seen_ids = set()
    unique_docs = []

    for query in all_queries:
        results = vectorstore.similarity_search_with_score(query, k=k)
        for doc, score in results:
            chunk_id = doc.metadata.get("chunk_id", id(doc))
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                doc.metadata["relevance_score"] = float(score)
                doc.metadata["matched_query"] = query
                unique_docs.append(doc)

    # Sort by relevance (lower score = more relevant in FAISS)
    unique_docs.sort(key=lambda d: d.metadata.get("relevance_score", 999))

    return unique_docs[:k * 2]  # Return top results across all queries


# Quick test
if __name__ == "__main__":
    text = load_policy_document()
    print(f"Document length: {len(text)} characters")

    chunks = split_into_chunks(text)
    print(f"Split into {len(chunks)} chunks")

    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i}: section='{chunk.metadata['section']}' | "
              f"subsection='{chunk.metadata['subsection']}' | "
              f"size={chunk.metadata['chunk_size']}")
        print(chunk.page_content[:100] + "...")

    vectorstore = build_vectorstore(chunks)
    print(f"\n✅ Vector store built with {len(chunks)} chunks")

    # Test basic search
    results = vectorstore.similarity_search_with_score("How much PTO do I get?", k=3)
    print("\n--- Test: 'How much PTO do I get?' ---")
    for doc, score in results:
        print(f"Score: {score:.4f} | Section: {doc.metadata['subsection']}")
