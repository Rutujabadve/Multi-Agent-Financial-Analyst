# 🤖 Autonomous Multi-Agent Financial Analyst

An intelligent, multi-agent platform designed to provide comprehensive financial analysis by combining real-time market data, AI-powered web search, and semantic retrieval from internal technical documents.

Built with **LangGraph**, **Qwen3-32B (via Groq)**, and **Pinecone**.

## 🚀 Overview

This project goes beyond simple RAG or linear chains. It implements an **Agentic Loop** where an LLM brain autonomously decides which tools to use to satisfy a complex financial query. It can fetch live prices, find the latest news, or dive into 10-K filings stored in a vector database.

### Key Features
- **Deterministic Orchestration**: Uses LangGraph to manage state and control the agentic flow.
- **Tri-Modal Intelligence**:
  - 💹 **Market Tool**: Real-time stock data via `yfinance`.
  - 🔍 **Search Tool**: AI-optimized web searching via Tavily.
  - 📚 **RAG Tool**: Semantic search over local documents using Pinecone and HuggingFace Embeddings.
- **Modern Dashboard**: Responsive dark-mode web interface built with FastAPI.
- **Micro-service Design**: Full Docker support for easy deployment on any machine.

## 🏗️ Technical Architecture

The agent operates as a **State Machine**:
1. **The Brain (Chatbot Node)**: Qwen3 analyzes the query and determines which tools are necessary.
2. **The Logic (Conditional Routing)**: If tools are needed, the flow routes to the Tools node; otherwise, it provides a final answer.
3. **The Specialists (Tools Node)**: Python functions execute the data gathering and feed results back into the agent's memory (state).
4. **The Response**: Once all data is gathered, the agent synthesizes a professional markdown report.

## 🛠️ Setup & Installation

### Option 1: Docker (Fastest) 🐳
1. Clone the repo.
2. Create a `.env` file with your API keys (see `.env.example`).
3. Run:
   ```bash
   docker-compose up --build
   ```
4. Access the dashboard at `http://localhost:8001`.

### Option 2: Manual Setup 🐍
1. Create a virtual environment: `python -m venv .venv` and source it.
2. Install dependencies: `pip install -r requirements.txt`
3. Ingest documents: `python src/rag/ingest.py`
4. Start the server: `python src/api/server.py`

## 🧠 What I Learned
- **Orchestration > Prompting**: Building an agent isn't just about a good prompt; it's about building a robust state machine that can handle loops and decision-making.
- **Context Management**: Learned how to use LangGraph's reducers to maintain chat history and gather multi-tool outputs into a single "Memory."
- **Dimensions Matter**: Configuring Pinecone with the correct 768-dimensional vectors to match the `all-mpnet-base-v2` embedding model.
- **Latency vs. Accuracy**: Implementing a low-temperature model (Qwen3) for factual financial accuracy.

---
*Created as a deep-dive into Agentic Workflows and Modern RAG Architectures.*
