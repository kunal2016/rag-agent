from langchain_core.tools import tool
from app.vectorstore import get_vectorstore

_store = None


def _get_store():
    global _store
    if _store is None:
        _store = get_vectorstore()
    return _store


@tool
def retrieve_docs(query: str) -> str:
    """Search the internal document corpus for relevant context. Use this FIRST."""
    hits = _get_store().similarity_search(query, k=4)
    if not hits:
        return "No relevant internal documents found."
    return "\n\n".join(
        f"[{i + 1}] (source: {d.metadata.get('source', '?')})\n{d.page_content}"
        for i, d in enumerate(hits)
    )


@tool
def web_search(query: str) -> str:
    """Search the public web. Use ONLY when the internal documents do not contain the answer."""
    try:
        try:
            from ddgs import DDGS              # current package name
        except ImportError:
            from duckduckgo_search import DDGS  # older package name
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=4))
    except Exception as e:  # network/package issues must not crash the agent
        return f"Web search unavailable ({e}). Answer from internal documents only."
    if not results:
        return "No web results found."
    return "\n\n".join(
        f"[W{i + 1}] {r.get('title', '')}\n{r.get('body', '')}\n(source: {r.get('href', '')})"
        for i, r in enumerate(results)
    )
