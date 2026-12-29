# RAG Document Assistant

A beginner-friendly project to build a Retrieval-Augmented Generation (RAG) system that answers questions from PDF documents using semantic search and LLM-generated responses.

## Goals
- Extract text from PDF documents
- Split text into chunks
- Convert chunks into embeddings
- Store and search embeddings with FAISS
- Generate grounded answers with citations
## Agent mode

`src/agent.py` turns the pipeline into a small **tool-using agent**. Instead of always running one fixed search, the model decides when to call `search_documents`, what to search for, and whether to search again with different wording before it answers.

Guardrails:
- **Only one allowed tool.** Any other tool name is refused.
- **Step limit.** At most 4 tool calls per question, so it can't loop forever.
- **Bounded search.** `top_k` is clamped between 1 and 8.
- **Grounded answers.** If the documents don't contain the answer, it says so instead of guessing.

The default `top_k` was raised from 3 to 5 after testing showed a relevant section on evaluation being missed.

## Web demo

`app.py` is a Streamlit chat page. It shows each answer along with the searches the agent made, so you can see how it reached it.

```bash
pip install -r requirements.txt
echo 'OPENAI_API_KEY=sk-...' > .env
streamlit run app.py
```

## Tests

`tests/test_agent.py` covers the agent loop with a fake model, so no API key is needed: direct answers, single and repeated searches, the step limit, refused tools, and input limits. GitHub Actions runs them on every push.
