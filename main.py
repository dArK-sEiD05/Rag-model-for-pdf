import nest_asyncio
import PyPDF2
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import uvicorn
from typing import List
import os
import shutil
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Apply nest_asyncio (needed only in notebooks, safe to keep)
nest_asyncio.apply()

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise Exception("Please set GEMINI_API_KEY in your .env file")
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Gemini model
model = genai.GenerativeModel('gemini-1.5-flash')

# Initialize FastAPI app
app = FastAPI(title="PDF RAG Chatbot with Gemini")

# Initialize embedding model and FAISS index
embedder = SentenceTransformer('all-MiniLM-L6-v2')
index = None
chunks = []

# Directory for storing FAISS index and chunks
INDEX_PATH = "./faiss_index"
CHUNKS_PATH = "./chunks.txt"

# Pydantic model for query input
class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

# Function to extract and chunk text from PDF
def process_pdf(file_path: str) -> List[str]:
    with open(file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted
    chunks = [text[i:i+500] for i in range(0, len(text), 500)]
    return [chunk.strip() for chunk in chunks if chunk.strip()]

# Function to create and save FAISS index
def create_faiss_index(chunks: List[str]):
    global index
    embeddings = embedder.encode(chunks, show_progress_bar=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype(np.float32))

    if os.path.exists(INDEX_PATH):
        shutil.rmtree(INDEX_PATH)
    os.makedirs(INDEX_PATH)
    faiss.write_index(index, os.path.join(INDEX_PATH, "index.faiss"))

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk + "\n---\n")

# FastAPI Endpoints
@app.post("/upload_pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        if not file.filename.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed")

        file_path = f"./{file.filename}"
        with open(file_path, "wb") as f:
            f.write(await file.read())

        global chunks
        chunks = process_pdf(file_path)
        if not chunks:
            raise HTTPException(status_code=400, detail="No text extracted from PDF")

        create_faiss_index(chunks)
        return {"message": f"PDF {file.filename} processed successfully", "chunk_count": len(chunks)}

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@app.get("/")
async def home():
    return {"message": "Welcome to the PDF RAG Chatbot with Gemini"}

@app.post("/query/")
async def query_pdf(request: QueryRequest):
    try:
        if index is None or not chunks:
            raise HTTPException(status_code=400, detail="No PDF indexed. Please upload a PDF first.")

        query_embedding = embedder.encode([request.query], show_progress_bar=False)
        distances, indices = index.search(query_embedding.astype(np.float32), request.top_k)
        relevant_chunks = [chunks[idx] for idx in indices[0]]

        context = "\n".join(relevant_chunks)
        prompt = f"Based on the following context, answer the query concisely: {request.query}\n\nContext:\n{context}"
        response = model.generate_content(prompt)

        return {
            "query": request.query,
            "answer": response.text,
            "relevant_chunks": relevant_chunks,
            "distances": distances[0].tolist()
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

# Run FastAPI server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
