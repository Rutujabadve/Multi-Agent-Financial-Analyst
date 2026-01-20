import os
import time
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# Load environment variables
load_dotenv()

def setup_pinecone():
    """
    Initializes Pinecone and creates the index if it doesn't exist.
    """
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME", "financial-analyst")
    
    if not api_key:
        raise ValueError("PINECONE_API_KEY not found in environment variables.")

    # Initialize Pinecone client
    pc = Pinecone(api_key=api_key)

    # Check if index already exists
    existing_indexes = [index.name for index in pc.list_indexes()]
    
    if index_name not in existing_indexes:
        print(f"Index '{index_name}' not found. Creating a new one...")
        
        # Create the index
        # Dimension 768 matches 'sentence-transformers/all-mpnet-base-v2'
        pc.create_index(
            name=index_name,
            dimension=768,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"  # Or your preferred region for free tier
            )
        )
        
        # Wait for index to be ready
        print(f"Waiting for index '{index_name}' to initialize...")
        while not pc.describe_index(index_name).status['ready']:
            time.sleep(1)
            
        print(f"✅ Index '{index_name}' created successfully!")
    else:
        print(f"✅ Index '{index_name}' already exists.")
    
    return pc.Index(index_name)

if __name__ == "__main__":
    try:
        index = setup_pinecone()
        print(f"Index Details: {index}")
    except Exception as e:
        print(f"❌ Error setting up Pinecone: {e}")
