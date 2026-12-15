from sentence_transformers import SentenceTransformer
import chromadb
import ollama

# STEP 1: Load embedding model once at startup
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# STEP 2: Connect to vector database once at startup
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="os_notes")

def generate_answer(question: str) -> str:
    # STEP 3: Convert question into embedding
    query_embedding = model.encode(question).tolist()

    # STEP 4: Retrieve relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    retrieved_chunks = results["documents"][0]

    # STEP 5: Combine retrieved context
    context = "\n\n".join(retrieved_chunks)

    # STEP 6: Create prompt
    prompt = f"""
You are a helpful Operating System tutor.

Answer the question using the provided context.

If the answer is not present in the context,
clearly say that you don't have enough information.

Context:
{context}

Question:
{question}

Answer:
"""

    # STEP 7: Send prompt to LLM
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.message.content

# Optional: Still lets you run `python generate.py` in the terminal
if __name__ == "__main__":
    q = input("Ask your question: ")
    print("\nRAG ANSWER:")
    print(generate_answer(q))
