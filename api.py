from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from rag_framework import RAGFramework

# Initialize RAG Framework globally
rag = RAGFramework()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Try to load existing vector store on startup
    try:
        rag.load_existing_vector_store()
    except Exception as e:
        print(f"Could not load vector store at startup: {e}")
    yield
    # Cleanup code can go here if needed

app = FastAPI(title="Local RAG API", lifespan=lifespan)

class IngestRequest(BaseModel):
    directory_path: str
    glob_pattern: str = "**/*.txt"

class QueryRequest(BaseModel):
    query: str

@app.post("/ingest")
async def ingest_documents(request: IngestRequest):
    """
    Ingest a directory of format files to the vector database.
    """
    try:
        rag.ingest_directory(request.directory_path, request.glob_pattern)
        return {"status": "success", "message": f"Successfully ingested documents from {request.directory_path}."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/load")
async def load_vector_store():
    """
    Manually reload the existing vector store from disk.
    """
    try:
        rag.load_existing_vector_store()
        return {"status": "success", "message": "Vector store loaded successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask")
async def ask_question(request: QueryRequest):
    """
    Query the RAG framework for an answer.
    """
    try:
        answer = rag.run_query(request.query)
        return {"answer": answer}
    except ValueError as e:
        # e.g. Retriever not initialized string
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    # Optional programmatic way to start the server
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
