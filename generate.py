import chromadb
import ollama
import wikipedia
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")

def fetch_live_wiki(question: str) -> tuple[str, list[str]]:
    try:
        search_results = wikipedia.search(question, results=2)
        if not search_results:
            return "", []
        snippets, sources = [], []
        for title in search_results:
            summary = wikipedia.summary(title, sentences=5, auto_suggest=False)
            snippets.append(f"[{title}]: {summary}")
            sources.append(f"Live Wikipedia: {title}")
        return "\n\n".join(snippets), sources
    except Exception:
        return "", []

def generate_answer(question: str) -> dict:
    # Always fetch fresh collection handle so newly uploaded PDFs appear immediately
    collection = client.get_or_create_collection(name="general_knowledge")
    query_embedding = model.encode(question).tolist()

    context = ""
    sources = []

    if collection.count() > 0:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=6,
            include=["documents", "metadatas", "distances"]
        )
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        relevant_docs = []
        for doc, meta, dist in zip(docs, metas, dists):
            if dist < 1.8:
                relevant_docs.append(doc)
                if meta["source"] not in sources:
                    sources.append(meta["source"])

        context = "\n\n".join(relevant_docs)

    # Fallback to Live Wikipedia only if nothing matched locally
    if not context:
        context, sources = fetch_live_wiki(question)

    prompt = f"""
You are a helpful AI assistant.
Answer the user's question using the provided context below. If the context does not contain the answer, say so clearly.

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
