import os
import faiss

from fastapi import FastAPI
from pydantic import BaseModel

# Open-Source RAG Components
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
# main.py (NEW/CORRECTED CODE)
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS

# --- 1. RAG Initialization ---

# Define the local model for embeddings
EMBED_MODEL = "all-MiniLM-L6-v2" 
# This model is small, fast, and does not require an API key.

def initialize_retriever():
    """Loads documents, splits them, creates embeddings, and builds the FAISS index."""
    
    # 1. Load Data
    loader = TextLoader("./data/sample_policy.txt")
    documents = loader.load()

    # 2. Split into Chunks
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.split_documents(documents)
    
    # 3. Create Local Embeddings
    print("Initializing local embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    
    # 4. Build and Return FAISS Vector Store
    print("Building FAISS vector store...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    
    # Get the retriever object that we will use in the API endpoint
    return vectorstore.as_retriever()

# Initialize the RAG component once when the application starts
try:
    retriever = initialize_retriever()
    print("RAG Retriever ready!")
except Exception as e:
    print(f"Error during RAG initialization: {e}")
    # In a real app, you would handle this more gracefully

# --- 2. FastAPI Setup ---

app = FastAPI(title="Local RAG Context Retrieval API")

class SearchQuery(BaseModel):
    query: str
    k_results: int = 1 # Number of relevant chunks to retrieve

@app.post("/retrieve_context", response_model=dict)
async def retrieve_context(search_query: SearchQuery):
    """
    Retrieves the most relevant document chunks based on the user's query.
    """
    # Use the initialized retriever object
    # This is an asynchronous call (though FAISS is synchronous, it fits the FastAPI structure)
    relevant_docs = await retriever.ainvoke(
        search_query.query, 
        config={'configurable': {'k': search_query.k_results}}
    )

    # Format the results into a structured list
    contexts = [
        {"chunk_id": i + 1, "content": doc.page_content, "metadata": doc.metadata}
        for i, doc in enumerate(relevant_docs)
    ]

    # Return structured JSON data
    return {
        "query": search_query.query,
        "k_results": len(contexts),
        "relevant_contexts": contexts
    }

# To run: uvicorn main:app --reload