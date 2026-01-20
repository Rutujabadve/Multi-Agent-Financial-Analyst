import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# Load environment variables
load_dotenv()

def query_documents(query: str) -> str:
    """
    Searches the Pinecone index for documents relevant to the query.
    Args:
        query (str): The search query.
    Returns:
        str: A concatenated string of relevant document chunks.
    """
    index_name = os.getenv("PINECONE_INDEX_NAME", "financial-analyst")
    
    try:
        # Load the same embedding model
        # Note: This will be fast now because it's cached!
        embeddings = HuggingFaceEmbeddings(model_name="all-mpnet-base-v2")
        
        # Connect to the existing Pinecone vector store
        vectorstore = PineconeVectorStore(
            index_name=index_name,
            embedding=embeddings
        )
        
        # Perform similarity search
        # k=3 retrieves the top 3 most relevant chunks
        docs = vectorstore.similarity_search(query, k=3)
        
        results = []
        for doc in docs:
            results.append(f"Source: {doc.metadata.get('source', 'Unknown')}\nContent: {doc.page_content}\n")
            
        if not results:
            return f"No relevant information found in documents for: {query}"
            
        return "\n---\n".join(results)
        
    except Exception as e:
        return f"Error retrieving documents: {str(e)}"

if __name__ == "__main__":
    # Test retrieval
    test_query = "What was NVIDIA's revenue in Q3 2023?"
    print(f"Testing Retrieval Tool with query: '{test_query}'...\n")
    search_results = query_documents(test_query)
    print(search_results)
