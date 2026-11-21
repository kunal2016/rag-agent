"""Integration test: needs an ingested index and a valid OPENAI_API_KEY.
Run `python -m app.ingest` first, then `pytest`."""
from langchain_core.messages import HumanMessage
from app.graph import app_graph


def test_graph_returns_answer():
    out = app_graph.invoke(
        {"messages": [HumanMessage(content="What is this project about?")]}
    )
    answer = out["messages"][-1].content
    assert isinstance(answer, str) and len(answer) > 0
