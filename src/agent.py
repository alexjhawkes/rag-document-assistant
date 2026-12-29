"""A small tool-using agent on top of the RAG pipeline.

Instead of always running one fixed search, the model decides when to search
the documents, what to search for, and whether to search again before answering.
Every tool call is recorded so the user can see what the agent did.
"""
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

MODEL = "gpt-4o-mini"
MAX_STEPS = 4      # hard limit on tool calls, so the agent can't loop forever
DEFAULT_TOP_K = 5  # raised from 3 after a retrieval miss in testing

SYSTEM_PROMPT = """You are a document assistant. Answer questions using ONLY the documents.
Use the search_documents tool to find relevant passages. You may search more than once
with different wording if the first results don't contain the answer.
If the documents don't contain the answer, reply exactly:
"I don't have enough information to answer that."
Keep answers short and plain."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Semantic search over the loaded documents. Returns the most relevant passages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for, in plain words."},
                    "top_k": {"type": "integer", "description": "How many passages to return (1-8).", "default": DEFAULT_TOP_K},
                },
                "required": ["query"],
            },
        },
    }
]


def default_search(query: str, top_k: int = DEFAULT_TOP_K) -> list:
    from retrieve import retrieve_chunks
    return [r["chunk"] for r in retrieve_chunks(query, top_k=top_k)]


def run_tool(name: str, args: dict, search_fn) -> str:
    """Run one tool call. Only known tools are allowed (a permission boundary)."""
    if name != "search_documents":
        return json.dumps({"error": f"Unknown tool: {name}"})
    query = str(args.get("query", "")).strip()
    if not query:
        return json.dumps({"error": "query is required"})
    top_k = max(1, min(int(args.get("top_k", DEFAULT_TOP_K)), 8))
    return json.dumps({"passages": search_fn(query, top_k)})


def answer(question: str, client=None, search_fn=default_search) -> dict:
    """Run the agent loop. Returns the answer and a trace of every tool call."""
    if client is None:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    trace = []

    for _ in range(MAX_STEPS):
        reply = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=0
        ).choices[0].message

        if not reply.tool_calls:
            return {"answer": reply.content, "trace": trace}

        messages.append({"role": "assistant", "content": reply.content,
                         "tool_calls": [tc.model_dump() for tc in reply.tool_calls]})
        for tc in reply.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result = run_tool(tc.function.name, args, search_fn)
            trace.append({"tool": tc.function.name, "args": args})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return {"answer": "I couldn't finish within the step limit. Please try rephrasing.", "trace": trace}
