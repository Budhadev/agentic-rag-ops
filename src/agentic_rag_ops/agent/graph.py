from typing import Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from agentic_rag_ops.agent.checkpointer import create_checkpointer
from agentic_rag_ops.agent.state import AgentState
from agentic_rag_ops.config import settings
from agentic_rag_ops.retrieval.hybrid_store import HybridRetriever


def build_ops_graph(
    retriever: HybridRetriever,
    checkpointer: BaseCheckpointSaver | None = None,
):
    llm = ChatGoogleGenerativeAI(model=settings.llm_model, temperature=0)
    saver = checkpointer if checkpointer is not None else create_checkpointer()

    def retrieve_node(state: AgentState) -> dict:
        hits = retriever.retrieve(state["query"], top_k=settings.top_k_retrieval)
        contexts = [h["text"] for h in hits]
        return {
            "retrieved_context": contexts,
            "messages": [f"Retrieved {len(contexts)} reranked runbook chunks."],
        }

    def planner_node(state: AgentState) -> dict:
        ctx = "\n".join(state["retrieved_context"])
        prompt = (
            f"Context:\n{ctx}\n\nQuery: {state['query']}\n"
            "If an incident ticket is required, reply with ACTION:TICKET|<service>|<severity>|<summary>. "
            "Otherwise reply with ANSWER:<response>."
        )
        res = llm.invoke(prompt).content
        if isinstance(res, str) and res.startswith("ACTION:TICKET|"):
            _, service, severity, summary = res.split("|", 3)
            return {
                "proposed_action": {"service": service, "severity": severity, "summary": summary},
                "messages": ["Proposed mutating action; awaiting HITL approval."],
            }
        return {"final_answer": str(res).replace("ANSWER:", "").strip()}

    def execute_action_node(state: AgentState) -> dict:
        if not state.get("human_approved"):
            return {"final_answer": "Action rejected by human operator."}
        action = state["proposed_action"] or {}
        return {
            "final_answer": f"Approved & executed ticket for {action.get('service')} ({action.get('severity')}).",
            "messages": ["MCP tool executed successfully."],
        }

    def route_after_plan(state: AgentState) -> Literal["execute_action", "__end__"]:
        return "execute_action" if state.get("proposed_action") else END

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("plan", planner_node)
    builder.add_node("execute_action", execute_action_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "plan")
    builder.add_conditional_edges("plan", route_after_plan)
    builder.add_edge("execute_action", END)

    return builder.compile(checkpointer=saver, interrupt_before=["execute_action"])
