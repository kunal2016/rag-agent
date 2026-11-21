from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.config import get_llm
from app.tools import retrieve_docs, web_search


class State(TypedDict):
    messages: Annotated[list, add_messages]


_tools = [retrieve_docs, web_search]
_llm = get_llm().bind_tools(_tools)
_judge = get_llm()  # no tools bound: used only for the groundedness check

SYSTEM = SystemMessage(content=(
    "You answer questions grounded in retrieved context. "
    "First call retrieve_docs to search the internal documents. "
    "If the internal documents do not contain the answer, call web_search. "
    "Cite internal sources inline as [1], [2]; cite web sources as [W1], [W2]. "
    "If neither source answers the question, say you don't know. Never invent facts."
))


def agent(state: State):
    """LLM node. Its reply may contain tool calls or a final answer."""
    return {"messages": [_llm.invoke([SYSTEM] + state["messages"])]}


def route_after_agent(state: State) -> Literal["tools", "guardrail"]:
    """If the agent asked for a tool, run it; otherwise send the answer to the guardrail."""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "guardrail"


def guardrail(state: State):
    """Output groundedness check: verify the answer is supported by retrieved context."""
    answer = state["messages"][-1].content
    context = "\n".join(
        m.content for m in state["messages"] if isinstance(m, ToolMessage)
    )
    # Nothing was retrieved, or the model already declined -> let it pass.
    if not context or "don't know" in answer.lower():
        return {}
    verdict = _judge.invoke(
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}\n\n"
        "Is every factual claim in ANSWER supported by CONTEXT? "
        "Reply with exactly one word: YES or NO."
    ).content.strip().upper()
    if verdict.startswith("NO"):
        return {"messages": [AIMessage(
            content="I couldn't find enough support in the available sources "
                    "to answer that confidently."
        )]}
    return {}  # grounded: no change, the agent's answer stands


def build_graph():
    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(_tools))
    g.add_node("guardrail", guardrail)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent)  # -> "tools" or "guardrail"
    g.add_edge("tools", "agent")
    g.add_edge("guardrail", END)
    return g.compile()


app_graph = build_graph()
