
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

# --------------------------------
# STEP 1: Load embedding model
# --------------------------------

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------
# STEP 2: Connect to ChromaDB
# --------------------------------

BASE_DIR = Path(__file__).parent

client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)

collection = client.get_or_create_collection(
    name="os_notes",
    metadata={"hnsw:space": "cosine"}
)

# Check if documents exist
if collection.count() == 0:
    raise RuntimeError(
        "No documents found! Run python ingest.py first."
    )


# --------------------------------
# STEP 3: Get user question
# --------------------------------

question = input("\nAsk your question: ")


# --------------------------------
# STEP 4: Generate question embedding
# --------------------------------

query_embedding = model.encode(
    question
).tolist()


# --------------------------------
# STEP 5: Search vector database
# --------------------------------

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=min(3, collection.count())
)


# --------------------------------
# STEP 6: Display retrieved chunks
# --------------------------------

print("\n========== RETRIEVED RESULTS ==========")

for i, document in enumerate(results["documents"][0]):

    distance = results["distances"][0][i]

    metadata = results["metadatas"][0][i]

    print(f"\nResult {i + 1}")
    print("Source:", metadata["source"])
    print("Chunk number:", metadata["chunk_number"])
    print("Distance:", round(distance, 4))
    print("Content:", document)

print("\n========== RETRIEVAL COMPLETED ==========")
