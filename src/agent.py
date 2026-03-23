"""
Policy Compliance Agent — Advanced RAG.

DAY 5 ARCHITECTURE:

    User question
         │
         ▼
    Generate 3 alternative queries (Multi-Query)
         │
         ▼
    Search FAISS with ALL 4 queries (original + 3 alternatives)
         │
         ▼
    Deduplicate and rank results
         │
         ▼
    Format top chunks as context (with section metadata)
         │
         ▼
    LLM generates cited answer
         │
         ▼
    Response with section references

DAY 4 vs DAY 5:
- Day 4: 1 query → top K chunks → LLM
- Day 5: 4 queries → deduplicated results → ranked → LLM with citations

The multi-query approach retrieves 40-60% more relevant chunks
because different phrasings match different parts of the document.
"""

import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm_provider import get_llm
from src.vectorstore import get_or_build_vectorstore, multi_query_retrieve
from src.prompts import POLICY_ADVISOR_PROMPT

load_dotenv()


class PolicyComplianceAgent:
    """
    Answers HR policy questions using Advanced RAG.

    Advanced over Day 4:
    - Multi-query retrieval (4 queries instead of 1)
    - Text splitting with overlap (handles large documents)
    - Section-level citations (references specific policy sections)
    - Metadata-enriched chunks (know which section they came from)
    """

    def __init__(self, provider: str | None = None, model: str | None = None):
        self.provider = provider or os.getenv("LLM_PROVIDER", "gemini")
        self.llm = get_llm(provider=self.provider, model=model, temperature=0.1)
        self.vectorstore = get_or_build_vectorstore()

    def _retrieve_advanced(self, query: str) -> list[dict]:
        """Multi-query retrieval with metadata."""
        docs = multi_query_retrieve(
            vectorstore=self.vectorstore,
            original_query=query,
            llm=self.llm,
            k=4,
        )

        retrieved = []
        for doc in docs:
            retrieved.append({
                "content": doc.page_content,
                "section": doc.metadata.get("section", "Unknown"),
                "subsection": doc.metadata.get("subsection", "Unknown"),
                "score": doc.metadata.get("relevance_score", 0),
                "matched_query": doc.metadata.get("matched_query", query),
                "chunk_id": doc.metadata.get("chunk_id", -1),
            })

        return retrieved

    def _format_context(self, retrieved: list[dict]) -> str:
        """Format retrieved chunks with section references."""
        if not retrieved:
            return "No relevant policy sections found."

        parts = []
        for i, item in enumerate(retrieved, 1):
            parts.append(
                f"--- Policy Section {i} ---\n"
                f"Section: {item['section']}\n"
                f"Subsection: {item['subsection']}\n"
                f"Content:\n{item['content']}\n"
            )
        return "\n".join(parts)

    def __call__(self, query: str) -> dict:
        """Run the advanced RAG pipeline."""
        # Step 1: Multi-query retrieval
        retrieved = self._retrieve_advanced(query)

        # Step 2: Format context
        context = self._format_context(retrieved)
        system_prompt = POLICY_ADVISOR_PROMPT.format(context=context)

        # Step 3: Generate cited answer
        try:
            response = self.llm.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=query),
            ])

            # Collect unique queries used
            queries_used = list(set(r["matched_query"] for r in retrieved))

            return {
                "query": query,
                "answer": response.content,
                "chunks_retrieved": len(retrieved),
                "sections_referenced": list(set(r["subsection"] for r in retrieved if r["subsection"])),
                "queries_used": queries_used,
                "retrieved_details": retrieved,
                "provider": self.provider,
            }

        except Exception as e:
            return {"query": query, "error": str(e), "provider": self.provider}


def create_agent(provider=None, model=None):
    return PolicyComplianceAgent(provider=provider, model=model)


if __name__ == "__main__":
    import sys
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "How much PTO do I get and can I carry it over?"

    print(f"Query: {query}\n")
    agent = create_agent()
    result = agent(query)

    if "error" in result:
        print(f"❌ {result['error']}")
    else:
        print(f"Chunks retrieved: {result['chunks_retrieved']}")
        print(f"Sections: {result['sections_referenced']}")
        print(f"Queries used: {result['queries_used']}")
        print("-" * 60)
        print(result["answer"])
