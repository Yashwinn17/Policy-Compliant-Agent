# 📋 Policy Compliance Agent (Advanced RAG)

**Ask any question about company policies in plain English. Get cited answers referencing specific policy sections.**

Advanced RAG with multi-query retrieval — generates 4 search queries from your question to find answers that basic RAG misses.

> **Day 5 of 84** — Building one AI agent every day. [Follow the journey](https://www.linkedin.com/in/yashwin-vasanth/)

---

## Day 4 vs Day 5 RAG

| | Day 4 (Basic RAG) | Day 5 (Advanced RAG) |
|---|---|---|
| Document type | 20 short recalls | 1 large handbook (50+ sections) |
| Chunking | None needed | RecursiveCharacterTextSplitter (800 chars, 100 overlap) |
| Search queries | 1 query | 4 queries (original + 3 AI-generated alternatives) |
| Metadata | Basic (recall ID) | Rich (section, subsection, chunk ID) |
| Citations | Recall IDs | Section numbers (e.g., "Section 2.5 - PTO") |

## Quick Start

```bash
git clone https://github.com/Yashwinn17/policy-compliance-agent.git
cd policy-compliance-agent
pip install -r requirements.txt
cp .env.example .env
python -m src.vectorstore   # Build vector store
streamlit run app.py
```

## License
MIT
