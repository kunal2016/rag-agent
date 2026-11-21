import json
import time

from langchain_core.messages import HumanMessage
from app.graph import app_graph


def run(path: str = "eval/dataset.jsonl"):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    latencies = []
    cited_count = 0
    for r in rows:
        t0 = time.time()
        out = app_graph.invoke({"messages": [HumanMessage(content=r["question"])]})
        dt = time.time() - t0
        answer = out["messages"][-1].content
        cited = ("[1]" in answer) or ("[2]" in answer)
        cited_count += int(cited)
        latencies.append(dt)
        print(f"Q: {r['question'][:45]:45}  {dt:5.2f}s  cited={cited}")
    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    print(f"\nn={len(rows)}  p50 latency={p50:.2f}s  cited={cited_count}/{len(rows)}")


if __name__ == "__main__":
    run()
