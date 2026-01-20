import os
import sys
from dotenv import load_dotenv

# Add the project root (Current Working Directory) to sys.path
# This allows us to import from 'src' correctly
sys.path.append(os.getcwd())

from src.llm import get_llm
from src.tools.market_data import get_stock_price
from src.tools.web_search import search_web

# Load environment variables
load_dotenv()

def test_tool_binding():
    print("Initializing Qwen3 with Tool Binding...")
    llm = get_llm()
    
    # 1. Define the tools we want to give the model
    tools = [get_stock_price, search_web]
    
    # 2. "Bind" the tools to the LLM
    # This teaches the model about the functions' names, arguments, and descriptions
    llm_with_tools = llm.bind_tools(tools)
    
    # 3. Ask a question that requires a tool
    user_query = "What is the current stock price of Apple (AAPL) and what is the latest news about it?"
    
    print(f"\nUser Query: {user_query}")
    print("\n--- Invoking LLM with Tools ---")
    
    # We call the model just like before
    response = llm_with_tools.invoke(user_query)
    
    # Print the raw response to see the "Tool Calls"
    print("\nRaw LLM Response Object:")
    print(response)
    
    print("\n--- Insight ---")
    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"✅ Success! The model decided to use {len(response.tool_calls)} tools.")
        for tool_call in response.tool_calls:
            print(f"Tool to call: {tool_call['name']}")
            print(f"Arguments: {tool_call['args']}")
    else:
        print("❌ The model did not request any tools. Ensure your query triggers a tool usage.")

if __name__ == "__main__":
    test_tool_binding()
