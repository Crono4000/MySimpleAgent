from typing import TypedDict, Any
import json
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, BaseMessage


class AgentState(TypedDict):
    response: Annotated[list[BaseMessage], add_messages]
    internal: Annotated[list[BaseMessage], add_messages]
    classification: str
    prompt: str
    final_answer: str
    system_prompt: BaseMessage


def get_response_json(state: AgentState) -> HumanMessage:
    jsonr: str = json.dumps(state, ensure_ascii=False)

    return HumanMessage(content=jsonr)
