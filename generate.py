import chromadb
import ollama
import wikipedia
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")

def get_collection():
    return client.get_or_create_collection(name="general_knowledge")

def fetch_live_wiki(question: str) -> tuple[str, list[str]]:
    try:
        search_results = wikipedia.search(question, results=2)
        if not search_results:
            return "", []
        snippets = []
        sources = []
        for title in search_results:
            summary = wikipedia.summary(title, sentences=5, auto_suggest=False)
            snippets.append(f"[{title}]: {summary}")
            sources.append(f"Live Wikipedia: {title}")
        return "\n\n".join(snippets), sources
    except Exception:
        return "", []

def generate_answer(question: str) -> dict:
    collection = get_collection()
    query_embedding = model.encode(question).tolist()

    context = ""
    sources = []

    # 1. Search local ChromaDB first
    if collection.count() > 0:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=4,
            include=["documents", "metadatas", "distances"]
        )
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        # Keep only reasonably relevant local chunks (lower distance = better match)
        relevant_docs = []
        for doc, meta, dist in zip(docs, metas, dists):
            if dist < 1.35:
                relevant_docs.append(doc)
                if meta["source"] not in sources:
                    sources.append(meta["source"])

        context = "\n\n".join(relevant_docs)

    # 2. Fallback to Live Wikipedia if local DB lacks good context
    if not context:
        context, sources = fetch_live_wiki(question)

    # 3. Generate grounded response
    prompt = f"""
You are a helpful, knowledgeable AI assistant.
Answer the question using the provided context. If the context is empty or insufficient, state that clearly.

Context:
{context}

Question:
{question}

Answer:
"""
    response = ollama.chat(
        model="llama3.2",
        messages=[{"role": "user", "content": prompt}]
    )

    return {
        "answer": response.message.content,
        "sources": sources
    }
