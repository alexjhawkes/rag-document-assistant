"""Tests for the agent loop, using a fake model so no API key is needed."""
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import agent  # noqa: E402


class FakeToolCall:
    def __init__(self, id, name, args):
        self.id = id
        self.function = SimpleNamespace(name=name, arguments=json.dumps(args))

    def model_dump(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


class FakeClient:
    """Plays back a scripted list of model replies."""
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        msg = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def msg(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def fake_search(query, top_k):
    return [f"passage about {query}"]


def test_answers_directly_without_tools():
    client = FakeClient([msg("Hello!")])
    out = agent.answer("hi", client=client, search_fn=fake_search)
    assert out == {"answer": "Hello!", "trace": []}


def test_searches_then_answers():
    client = FakeClient([
        msg(tool_calls=[FakeToolCall("1", "search_documents", {"query": "chunk overlap"})]),
        msg("Overlap keeps sentences whole."),
    ])
    out = agent.answer("Why overlap?", client=client, search_fn=fake_search)
    assert out["answer"] == "Overlap keeps sentences whole."
    assert out["trace"] == [{"tool": "search_documents", "args": {"query": "chunk overlap"}}]
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert "passage about chunk overlap" in tool_msg["content"]


def test_can_search_more_than_once():
    client = FakeClient([
        msg(tool_calls=[FakeToolCall("1", "search_documents", {"query": "evaluation"})]),
        msg(tool_calls=[FakeToolCall("2", "search_documents", {"query": "recall metrics"})]),
        msg("Use recall@k and faithfulness."),
    ])
    out = agent.answer("How do you evaluate RAG?", client=client, search_fn=fake_search)
    assert len(out["trace"]) == 2


def test_step_limit_stops_endless_loop():
    loop = [msg(tool_calls=[FakeToolCall(str(i), "search_documents", {"query": "x"})])
            for i in range(agent.MAX_STEPS)]
    out = agent.answer("loop", client=FakeClient(loop), search_fn=fake_search)
    assert "step limit" in out["answer"]
    assert len(out["trace"]) == agent.MAX_STEPS


def test_unknown_tool_is_refused():
    assert "Unknown tool" in agent.run_tool("delete_files", {}, fake_search)


def test_top_k_is_clamped():
    seen = {}
    def spy(q, k):
        seen["k"] = k
        return []
    agent.run_tool("search_documents", {"query": "x", "top_k": 50}, spy)
    assert seen["k"] == 8


def test_empty_query_is_rejected():
    assert "required" in agent.run_tool("search_documents", {"query": "  "}, fake_search)
