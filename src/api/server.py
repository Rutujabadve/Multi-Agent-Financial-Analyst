import os
import sys
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# Ensure project root is in path
sys.path.append(os.getcwd())

from langchain_core.messages import HumanMessage
from src.agent.graph import app

# Load environment variables
load_dotenv()

# 1. Initialize FastAPI
server = FastAPI(
    title="Autonomous Financial Analyst API",
    description="A Multi-Agent Platform powered by LangGraph and Qwen3",
    version="1.0.0"
)

# 2. Mount Static Files
# This allows us to serve the dashboard HTML/CSS/JS
static_path = os.path.join(os.path.dirname(__file__), "static")
server.mount("/static", StaticFiles(directory=static_path), name="static")

# 3. Define Request Model
class ChatRequest(BaseModel):
    message: str

# 4. Define Endpoints
@server.get("/")
async def root():
    """
    Serve the main dashboard.
    """
    return FileResponse(os.path.join(static_path, "index.html"))

@server.post("/chat")
async def chat(request: ChatRequest):
    """
    Endpoint to interact with the LangGraph Financial Analyst.
    """
    try:
        # Initialize state
        inputs = {"messages": [HumanMessage(content=request.message)], "context": ""}
        
        # Run the agent (using .invoke for a full response)
        # In a real-world scenario, we might use streaming, 
        # but for this step, we'll return the final answer.
        result = app.invoke(inputs)
        
        # Extract the last message content
        final_answer = result["messages"][-1].content
        
        return {
            "query": request.message,
            "response": final_answer
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Run the server
    uvicorn.run(server, host="0.0.0.0", port=8001)
