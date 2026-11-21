from fastapi import FastAPI
from langchain_core.messages import HumanMessage

from app.graph import app_graph
from app.ingest import build_index
from app.schemas import ChatIn, ChatOut

api = FastAPI(title="RAG Agent")


@api.get("/health")
def health():
    return {"ok": True}


@api.post("/ingest")
def ingest():
    return {"chunks": build_index()}


@api.post("/chat", response_model=ChatOut)
def chat(body: ChatIn):
    result = app_graph.invoke({"messages": [HumanMessage(content=body.question)]})
    return ChatOut(answer=result["messages"][-1].content)
