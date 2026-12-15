import os
import chromadb
import wikipedia
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if len(c) > 30]

def extract_text_from_file(filepath: str) -> str:
    filename = os.path.basename(filepath)
    text = ""
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(filepath)
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
    elif filename.lower().endswith((".txt", ".md")):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
    return text

def ingest_single_file(filepath: str) -> int:
    collection = client.get_or_create_collection(name="general_knowledge")
    filename = os.path.basename(filepath)
    text = extract_text_from_file(filepath)

    chunks = chunk_text(text)
    if not chunks:
        return 0

    existing_count = collection.count()
    ids = [f"id_{existing_count + i}_{filename}" for i in range(len(chunks))]
    metadatas = [{"source": filename} for _ in chunks]

    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.add(
            documents=chunks[i : i + batch_size],
            embeddings=model.encode(chunks[i : i + batch_size]).tolist(),
            metadatas=metadatas[i : i + batch_size],
            ids=ids[i : i + batch_size],
        )
    return len(chunks)

def ingest_all(wiki_topics: list[str] = None):
    try:
        client.delete_collection(name="general_knowledge")
    except Exception:
        pass
    collection = client.create_collection(name="general_knowledge")

    all_chunks, all_metadatas, all_ids = [], [], []
    doc_id = 0

    # 1. Read all files in data/
    os.makedirs("data", exist_ok=True)
    for filename in os.listdir("data"):
        filepath = os.path.join("data", filename)
        text = extract_text_from_file(filepath)

        for chunk in chunk_text(text):
            all_chunks.append(chunk)
            all_metadatas.append({"source": filename})
            all_ids.append(f"id_{doc_id}")
            doc_id += 1

    # 2. Fetch Wikipedia articles
    if wiki_topics:
        for topic in wiki_topics:
            try:
                page = wikipedia.page(topic, auto_suggest=False)
                for chunk in chunk_text(page.content):
                    all_chunks.append(chunk)
                    all_metadatas.append({"source": f"Wikipedia: {topic}"})
                    all_ids.append(f"id_{doc_id}")
                    doc_id += 1
                print(f"Loaded Wikipedia: {topic}")
            except Exception as e:
                print(f"Skipped {topic}: {e}")

    # 3. Store in batches
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        collection.add(
            documents=all_chunks[i : i + batch_size],
            embeddings=model.encode(all_chunks[i : i + batch_size]).tolist(),
            metadatas=all_metadatas[i : i + batch_size],
            ids=all_ids[i : i + batch_size],
        )
    print(f"Total chunks stored: {len(all_chunks)}")

if __name__ == "__main__":
    default_topics = [
        "Artificial intelligence",
        "Python (programming language)",
        "Solar System",
        "Indian economy",
        "Operating system"
    ]
    ingest_all(default_topics)
