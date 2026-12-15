
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

# --------------------------------
# STEP 1: Load document
# --------------------------------

BASE_DIR = Path(__file__).parent

file_path = BASE_DIR  / "knowledge.txt"

# Support knowledge.txt directly in project folder too
if not file_path.exists():
    file_path = BASE_DIR / "knowledge.txt"

if not file_path.exists():
    raise FileNotFoundError("knowledge.txt not found!")

text = file_path.read_text(encoding="utf-8")

print("Document loaded successfully!")


# --------------------------------
# STEP 2: Split document into chunks
# --------------------------------

def create_chunks(text, chunk_size=300, overlap=50):

    chunks = []
    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


chunks = create_chunks(text)

print("Total chunks:", len(chunks))


# --------------------------------
# STEP 3: Load embedding model
# --------------------------------

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------
# STEP 4: Generate embeddings
# --------------------------------

embeddings = model.encode(chunks)

print("Embedding shape:", embeddings.shape)


# --------------------------------
# STEP 5: Connect to ChromaDB
# --------------------------------

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)

collection = client.get_or_create_collection(
    name="os_notes",
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------
# STEP 6: Store chunks and embeddings
# --------------------------------

collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],

    documents=chunks,

    embeddings=embeddings.tolist(),

    metadatas=[
        {
            "source": file_path.name,
            "chunk_number": i
        }
        for i in range(len(chunks))
    ]
)


print("\nIngestion completed successfully!")
print("Total stored documents:", collection.count())
