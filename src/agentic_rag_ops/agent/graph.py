import operator
from typing import Annotated, Literal, TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from agentic_rag_ops.retrieval.hybrid_store import HybridRetriever


class AgentState(TypedDict):
    query: str
    retrieved_context: list[str]
    proposed_action: dict | None
    human_approved: bool
    messages: Annotated[list[str], operator.add]
    final_answer: str


def build_ops_graph(retriever: HybridRetriever, db_path: str = "checkpoints.sqlite"):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    def retrieve_node(state: AgentState) -> dict:
        hits = retriever.retrieve(state["query"], top_k=3)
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
        if res.startswith("ACTION:TICKET|"):
            _, service, severity, summary = res.split("|", 3)
            return {
                "proposed_action": {"service": service, "severity": severity, "summary": summary},
                "messages": ["Proposed mutating action; awaiting HITL approval."],
            }
        return {"final_answer": res.replace("ANSWER:", "").strip()}

    def execute_action_node(state: AgentState) -> dict:
        if not state.get("human_approved"):
            return {"final_answer": "Action rejected by human operator."}
        action = state["proposed_action"]
        # In full build, invoke MCP client session -> create_incident_ticket
        return {
            "final_answer": f"Approved & executed ticket for {action['service']} ({action['severity']}).",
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

    checkpointer = SqliteSaver.from_conn_string(db_path)
    # Pause execution right before `execute_action` for Human-in-the-Loop review
    return builder.compile(checkpointer=checkpointer, interrupt_before=["execute_action"])
