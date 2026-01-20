import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables from .env file
load_dotenv()

def get_llm():
    """
    Initializes and returns the ChatGroq model (Qwen3).
    """
    model_name = os.getenv("GROQ_MODEL", "qwen3-32b")
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables.")

    # Initialize the ChatGroq model
    llm = ChatGroq(
        model=model_name,
        temperature=0.1,  # Low temperature for more deterministic/factual responses
        groq_api_key=api_key,
    )
    return llm

if __name__ == "__main__":
    # Simple test to verify connection
    try:
        print(f"Testing connection to Groq using model: {os.getenv('GROQ_MODEL', 'qwen-32b-preview')}...")
        llm = get_llm()
        response = llm.invoke("Tell me a brief joke about stock market analysts.")
        print("\n--- Model Response ---")
        print(response.content)
        print("----------------------\n")
        print("✅ Connection Successful!")
    except Exception as e:
        print(f"❌ Connection Failed: {e}")
