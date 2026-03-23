"""
Streamlit UI — Policy Compliance Agent (Advanced RAG)
Run: streamlit run app.py
"""

import streamlit as st
from src.agent import create_agent
from src.vectorstore import get_or_build_vectorstore, load_policy_document, split_into_chunks

st.set_page_config(page_title="Policy Compliance Agent", page_icon="📋", layout="wide")

st.markdown("# 📋 Policy Compliance Agent")
st.markdown("Ask any question about company policies. Powered by Advanced RAG with multi-query retrieval and section-level citations.")
st.divider()

with st.sidebar:
    st.header("AI Settings")
    provider = st.selectbox("LLM Provider", ["gemini", "ollama"], index=0)
    if provider == "ollama":
        model = st.selectbox("Model", ["llama3.1:8b", "qwen2.5:7b"])
    else:
        model = st.selectbox("Model", ["gemini-3.1-flash-lite-preview", "gemini-2.5-flash-lite"])

    st.divider()
    st.header("Advanced RAG Pipeline")
    st.markdown(
        "1. Your question generates **4 search queries**\n"
        "2. All 4 search the vector store\n"
        "3. Results are **deduplicated and ranked**\n"
        "4. Top chunks + section metadata → LLM\n"
        "5. LLM answers with **section citations**"
    )
    st.divider()

    try:
        text = load_policy_document()
        chunks = split_into_chunks(text)
        st.metric("Document size", f"{len(text):,} chars")
        st.metric("Chunks indexed", len(chunks))
        sections = set(c.metadata["section"] for c in chunks)
        st.caption(f"Sections: {len(sections)}")
    except Exception:
        pass

    st.divider()
    st.caption("Built by Yashwin Vasanth | Day 5 of 84")

if "vs_built" not in st.session_state:
    with st.spinner("Building vector store (first time only)..."):
        try:
            get_or_build_vectorstore()
            st.session_state.vs_built = True
        except Exception as e:
            st.error(f"Failed: {e}")
            st.stop()

query = st.text_input("Ask about company policies", placeholder="e.g., How much PTO do I get after 3 years?")
ask_btn = st.button("🔍 Ask Policy Agent", type="primary", use_container_width=True)

with st.expander("💡 Try these questions"):
    cols = st.columns(2)
    with cols[0]:
        st.code("How much PTO do I get after 3 years?")
        st.code("What is the overtime policy?")
        st.code("Can I work remotely?")
    with cols[1]:
        st.code("How do I report harassment?")
        st.code("What happens if I fail my performance review?")
        st.code("How does the 401k matching work?")

if ask_btn and query:
    with st.spinner("Searching policies with multi-query retrieval..."):
        agent = create_agent(provider=provider, model=model)
        result = agent(query)

    if "error" in result:
        st.error(result["error"])
    else:
        st.divider()
        cols = st.columns(3)
        with cols[0]:
            st.metric("Chunks Retrieved", result["chunks_retrieved"])
        with cols[1]:
            st.metric("Sections Found", len(result["sections_referenced"]))
        with cols[2]:
            st.metric("Search Queries Used", len(result["queries_used"]))

        st.divider()

        tab_answer, tab_queries, tab_chunks = st.tabs(["📋 Answer", "🔍 Queries Generated", "📚 Retrieved Chunks"])

        with tab_answer:
            st.markdown(result["answer"])
            if result["sections_referenced"]:
                st.markdown("**Sections referenced:** " + ", ".join(result["sections_referenced"]))

        with tab_queries:
            st.markdown("### Multi-query retrieval")
            st.markdown("The agent generated these search queries from your question:")
            for i, q in enumerate(result["queries_used"], 1):
                st.markdown(f"**Query {i}:** {q}")

        with tab_chunks:
            for i, item in enumerate(result["retrieved_details"], 1):
                score = item["score"]
                label = "🟢 HIGH" if score < 0.5 else "🟡 MEDIUM" if score < 1.0 else "🔴 LOW"
                with st.expander(f"Chunk {i}: {item['subsection']} | {label} (score: {score:.4f})"):
                    st.caption(f"Matched by query: {item['matched_query']}")
                    st.text(item["content"])

elif ask_btn:
    st.warning("Enter a question.")

st.divider()
st.caption("⚠️ This agent searches a sample employee handbook. Not legal advice.")
