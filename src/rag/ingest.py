import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# Load environment variables
load_dotenv()

def ingest_document(file_path: str):
    """
    Loads a document, chunks it, embeds it, and saves it to Pinecone.
    """
    index_name = os.getenv("PINECONE_INDEX_NAME", "financial-analyst")
    
    # 1. Load the document
    print(f"Loading document: {file_path}...")
    loader = TextLoader(file_path)
    documents = loader.load()

    # 2. Chunk the document
    # Smaller chunks help the model find exact information more easily.
    print("Chunking document...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)
    print(f"Created {len(docs)} chunks.")

    # 3. Initialize Embeddings
    # This model runs on your CPU (for free) and is highly accurate.
    print("Initializing embedding model (all-mpnet-base-v2)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-mpnet-base-v2")

    # 4. Upload to Pinecone
    print(f"Uploading to Pinecone index: {index_name}...")
    vectorstore = PineconeVectorStore.from_documents(
        docs, 
        embeddings, 
        index_name=index_name
    )
    
    print("✅ Ingestion complete!")
    return vectorstore

if __name__ == "__main__":
    # Ingest our sample report
    sample_file = "data/sample_report.txt"
    if os.path.exists(sample_file):
        ingest_document(sample_file)
    else:
        print(f"❌ Sample file {sample_file} not found. Create it first!")
