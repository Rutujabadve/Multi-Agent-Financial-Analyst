from langgraph.graph import StateGraph, START, END
from src.agent.state import AgentState
from src.agent.nodes import chatbot_node, tools_node

def should_continue(state: AgentState):
    """
    Decides whether to continue to the tools node or end the process.
    If the last message in the state contains tool calls, we continue.
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # If the LLM made any tool calls, then we route to the "tools" node
    if last_message.tool_calls:
        return "tools"
    
    # Otherwise, we stop (reply directly to the user)
    return END

def create_agent():
    """
    Builds the LangGraph state machine.
    """
    # 1. Initialize the Graph with our state schema
    workflow = StateGraph(AgentState)

    # 2. Add our Nodes
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("tools", tools_node)

    # 3. Define the Edges (Connections)
    # The process always starts at the chatbot
    workflow.add_edge(START, "chatbot")

    # From the chatbot, we have a conditional decision:
    workflow.add_conditional_edges(
        "chatbot",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )

    # After the tools are executed, we MUST go back to the chatbot
    # This allows the model to see the tool output and decide its next step.
    workflow.add_edge("tools", "chatbot")

    # 4. Compile the graph into a runnable component
    return workflow.compile()

# Generate the app instance
app = create_agent()
