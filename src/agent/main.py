import os
import sys
from dotenv import load_dotenv

# Ensure project root is in path
sys.path.append(os.getcwd())

from langchain_core.messages import HumanMessage
from src.agent.graph import app

def run_analyst(query: str):
    """
    Runs the LangGraph agent with the provided user query.
    """
    print(f"\n🚀 Starting Analyst for query: '{query}'")
    print("-" * 50)
    
    # Initialize the state with the user's message
    inputs = {"messages": [HumanMessage(content=query)], "context": ""}
    
    # Run the graph! 
    # 'stream' allows us to see the progress through each node
    for output in app.stream(inputs):
        # Each 'output' is a dictionary keyed by the node name
        for node_name, state in output.items():
            print(f"\n[Node: {node_name}]")
            # We print the content of the most recent message from that node
            last_msg = state["messages"][-1]
            if last_msg.content:
                print(f"Content: {last_msg.content}")
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                print(f"Tool Calls: {[tc['name'] for tc in last_msg.tool_calls]}")

    print("-" * 50)
    print("✅ Analysis Complete.")

if __name__ == "__main__":
    load_dotenv()
    
    # Test Question that requires ALL tools: Price, News, and Internal Documents
    test_query = "What is the current price of Nvidia (NVDA), what's the latest news, and what was their reported revenue in Q3 2023 according to internal files?"
    
    run_analyst(test_query)
