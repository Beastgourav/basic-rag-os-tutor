# Operating System Tutor (Local RAG Chatbot)

A full-stack local **Retrieval-Augmented Generation (RAG)** web application that answers Operating System questions strictly using custom study notes (`knowledge.txt`).

## Tech Stack
* **Embeddings:** SentenceTransformers (`all-MiniLM-L6-v2`)
* **Vector Database:** ChromaDB (persistent local storage)
* **LLM:** Ollama (`llama3.2`)
* **Backend API:** FastAPI + Uvicorn
* **Frontend:** HTML, CSS, JavaScript (`fetch` API)

---

## Project Structure
```text
basic_rag/
├── chroma_db/         # Local ChromaDB vector store
├── ingest.py          # Chunks knowledge.txt and stores embeddings in ChromaDB
├── retrieve.py        # Standalone retrieval testing script
├── generate.py        # Core RAG pipeline (retrieval + prompt + Ollama generation)
├── server.py          # FastAPI backend exposing the /chat endpoint
├── index.html         # Browser-based chat interface
├── knowledge.txt      # Source Operating System notes
└── requirements.txt   # Python dependencies
```

---

## How to Run Locally

### 1. Prerequisites
* Python 3.9+
* [Ollama](https://ollama.com) installed and running locally with Llama 3.2:
  ```bash
  ollama pull llama3.2
  ```

### 2. Install Dependencies
Create and activate a virtual environment, then install the required packages:
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Ingest Knowledge Base (Optional if `chroma_db/` is already populated)
```bash
python ingest.py
```

### 4. Start the Backend Server
```bash
uvicorn server:app --reload
```
The API will run at `http://localhost:8000`.

### 5. Open the Frontend
Double-click **`index.html`** (or open it in any web browser) and start asking questions!
