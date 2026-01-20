from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """
    Represents the state of our financial analyst agent.
    """
    # 'messages' stores the conversation history.
    # 'add_messages' is a reducer that appends new messages to the existing list.
    messages: Annotated[Sequence[BaseMessage], add_messages]
    
    # 'context' can store additional data we gather during the process
    # (e.g., specific data extracted from PDFs or calculations).
    context: str
