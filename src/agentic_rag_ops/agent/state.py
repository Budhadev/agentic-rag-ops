import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict):
    query: str
    retrieved_context: list[str]
    proposed_action: dict | None
    human_approved: bool
    messages: Annotated[list[str], operator.add]
    final_answer: str
