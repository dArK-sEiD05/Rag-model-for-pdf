# 📄 PDF RAG Chatbot with Gemini & FastAPI

A **Retrieval-Augmented Generation (RAG) chatbot** built with **Google Gemini**, **FastAPI**, **FAISS**, and **Sentence Transformers**.  
This project allows you to upload PDFs, index their content using FAISS, and query them through a chatbot powered by Gemini.

---

## 🚀 Features
- Upload and process PDF documents
- Chunk PDF text into manageable parts
- Create embeddings with `sentence-transformers` (`all-MiniLM-L6-v2`)
- Store embeddings in a FAISS index
- Query the indexed content and get AI-powered answers using **Gemini**
- Expose API endpoints using **FastAPI**
- Run in **Google Colab** with ngrok public URL support

---

## 🛠️ Tech Stack
- **Python 3.8+**
- [FastAPI](https://fastapi.tiangolo.com/)
- [PyPDF2](https://pypi.org/project/PyPDF2/)
- [SentenceTransformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Google Gemini API](https://ai.google.dev/)
- [ngrok](https://ngrok.com/)
- [Uvicorn](https://www.uvicorn.org/)

---
### Clone repository
```bash
    git clone https://github.com/dArK-sEiD05/Rag-model-for-pdf
    cd Rag-model-for-pdf
```

### Install Dependencies

```bash
    pip install -r requirements.txt
    Configure Environment Variables
    Create a .env file in the project root and add your Gemini API key:
```


▶️ Run the App
Start the FastAPI server:

```bash
    python main.py
    Access the app at: http://127.0.0.1:8000
```


# 📌 API Endpoints

## 🏠 Home
### GET /

Returns: A welcome message.

## 📤 Upload PDF
### POST /upload_pdf/

Description: Upload a .pdf file.

Request Body: Use the file upload form in post man.

Example Response:

```bash

{
  "message": "PDF sample.pdf processed successfully",
  "chunk_count": 42
}

```
![uploading](api_calls/upload_pdf.png)


## 🔎 Query PDF
### POST /query/

Description: Query the processed PDF for an answer.

Request Body:

```bash

{
  "query": "What is the main conclusion?",
  "top_k": 3
}
```
Example Response:

```bash

{
  "query": "What is the main conclusion?",
  "answer": "The paper concludes that...",
  "relevant_chunks": ["chunk 1 text", "chunk 2 text", "chunk 3 text"],
  "distances": [0.25, 0.32, 0.41]
}
```
![querying](api_calls/query.png)
