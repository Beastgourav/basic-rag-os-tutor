import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from generate import generate_answer
from ingest import ingest_single_file, client

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Auto-index any new files placed manually in data/ when server starts
@app.on_event("startup")
def sync_data_folder():
    os.makedirs("data", exist_ok=True)
    collection = client.get_or_create_collection(name="general_knowledge")
    existing_sources = set()
    if collection.count() > 0:
        all_metas = collection.get(include=["metadatas"])["metadatas"]
        existing_sources = {m["source"] for m in all_metas if "source" in m}

    for filename in os.listdir("data"):
        if filename not in existing_sources and filename.lower().endswith((".pdf", ".txt", ".md")):
            print(f"Auto-indexing new file found in data/: {filename}")
            ingest_single_file(os.path.join("data", filename))

class ChatRequest(BaseModel):
    question: str

@app.get("/files")
def list_files():
    os.makedirs("data", exist_ok=True)
    return {"files": os.listdir("data")}

@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    return generate_answer(request.question)

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        os.makedirs("data", exist_ok=True)
        file_path = os.path.join("data", file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        chunks_added = ingest_single_file(file_path)
        if chunks_added == 0:
            return {
                "message": f"Warning: '{file.filename}' contained no readable text (it may be a scanned image PDF)."
            }

        return {
            "message": f"Uploaded '{file.filename}' and indexed {chunks_added} chunks!"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
