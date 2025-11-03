

# 🔎 Local RAG Context Retrieval API

A high-performance, self-contained API built with **FastAPI** for retrieving relevant context from a local document corpus using **Retrieval-Augmented Generation (RAG)** principles.

This project demonstrates expertise in building **RESTful APIs**, utilizing **open-source embedding models**, and implementing core **Vector Database (FAISS)** functionality without relying on external LLM services or API keys.

## 🚀 Key Technologies

  * **Python 3.11+**: The core language.
  * **FastAPI**: For building the lightning-fast asynchronous RESTful API.
  * **LangChain**: Used for the RAG pipeline (document loading, text splitting).
  * **`all-MiniLM-L6-v2` (HuggingFace)**: A small, efficient, and fully local **Embedding Model** used to vectorize the documents.
  * **FAISS**: An in-memory **Vector Database** used for efficient similarity search and context retrieval.
  * **Pydantic**: Ensures structured data validation for API requests and responses.

-----

## 💻 How to Run Locally

Follow these steps to set up and run the API on your system.

### 1\. Prerequisites

You must have **Python 3.11 or 3.12** installed on your system.

### 2\. Setup the Project

Navigate to your project directory in the terminal.

#### A. Create and Activate Virtual Environment

It is crucial to use a virtual environment to manage dependencies cleanly.

```bash
# Create the environment
python3.12 -m venv venv

# Activate the environment (macOS/Linux)
source venv/bin/activate

# Activate the environment (Windows PowerShell)
# .\venv\Scripts\Activate
```

#### B. Install Dependencies

You need to install all necessary packages, including the core components and the specific LangChain modules.

```bash
pip install fastapi uvicorn[standard] langchain sentence-transformers faiss-cpu langchain-community langchain-text-splitters
```

### 3\. Prepare Data

Create the necessary folder structure and populate the sample data file.

```bash
mkdir data
```

Place your policy text (e.g., the sample data provided previously) inside a file named **`data/sample_policy.txt`**.

### 4\. Start the Server

Run the application using Uvicorn. The `--reload` flag enables automatic restarts when you save file changes.

```bash
uvicorn main:app --reload
```

Once running, you should see output indicating that the server is active:

```
INFO:     Uvicorn running on http://127.0.0.1:8000
...
Initializing local embedding model...
Building FAISS vector store...
RAG Retriever ready!
INFO:     Application startup complete.
```

-----

## 🔎 API Usage and Testing

The API automatically generates interactive documentation using Swagger UI, which is the easiest way to test the endpoint.

### 1\. Access Documentation

Open your web browser and navigate to:

[http://127.0.0.1:8000/docs](https://www.google.com/search?q=http://127.0.0.1:8000/docs)

### 2\. Test the Endpoint

The core functionality is exposed via a single `POST` endpoint:

**`POST /retrieve_context`**

  * Click on the **`/retrieve_context`** endpoint.

  * Click **"Try it out"**.

  * In the **Request body** field, enter a JSON query like this:

    ```json
    {
        "query": "What are the rules for updating my password?",
        "k_results": 2
    }
    ```

  * Click **"Execute"**.

### 3\. Review the Output

The API will return a JSON object containing the `query` and the most **relevant\_contexts** (document chunks) retrieved by the FAISS vector search, proving the RAG retrieval step is successful.