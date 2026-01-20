from langgraph.prebuilt import ToolNode
from src.llm import get_llm
from src.tools.market_data import get_stock_price
from src.tools.web_search import search_web
from src.tools.rag_tool import query_documents
from src.agent.state import AgentState

# 1. Initialize our tools
tools = [get_stock_price, search_web, query_documents]

# 2. Create the Tools Node
# This is a pre-built LangGraph node that automatically executes tool calls
# found in the last message of the state.
tools_node = ToolNode(tools)

# 3. Define the Chatbot Node
def chatbot_node(state: AgentState):
    """
    The brain of the agent. It takes the current messages, 
    passes them to Qwen3, and returns the model's response.
    """
    llm = get_llm()
    # Bind the tools so the model knows what it can use
    llm_with_tools = llm.bind_tools(tools)
    
    # Get the response from the LLM
    response = llm_with_tools.invoke(state["messages"])
    
    # We return a list because the reducer 'add_messages' 
    # will append this to the existing message history.
    return {"messages": [response]}
