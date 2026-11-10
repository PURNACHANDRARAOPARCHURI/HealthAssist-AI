"""LangGraph topology.

    START -> coordinator --(parallel fan-out)--> document_analysis --+
                          |                    -> retriever ---------+--> reasoning -> validator
                          |                    -> imaging -----------+        ^            |
                          +---- (chit-chat) ----------------------------------+   retry <--+--> END
"""

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.agents import nodes
from app.agents.state import AgentState


@lru_cache
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("coordinator", nodes.coordinator)
    g.add_node("document_analysis", nodes.document_analysis)
    g.add_node("retriever", nodes.retriever)
    g.add_node("imaging", nodes.imaging)
    g.add_node("reasoning", nodes.reasoning)
    g.add_node("validator", nodes.validator)

    g.add_edge(START, "coordinator")
    g.add_conditional_edges("coordinator", nodes.fan_out,
                            ["document_analysis", "retriever", "imaging", "reasoning"])
    for specialist in ("document_analysis", "retriever", "imaging"):
        g.add_edge(specialist, "reasoning")  # join: reasoning waits for every active branch
    g.add_edge("reasoning", "validator")
    g.add_conditional_edges("validator", nodes.after_validation, {"retry": "reasoning", "done": END})
    return g.compile()
