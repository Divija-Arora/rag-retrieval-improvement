import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from collections import defaultdict

# -------- Load PDFs --------
def load_documents(folder_path):
    documents = []
    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(folder_path, file))
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            documents.append({"text": text, "source": file})
    return documents

# -------- Chunking --------
def chunk_text(text, chunk_size=300):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

# -------- Build Index --------
def build_index(chunks, model):
    embeddings = model.encode([c["text"] for c in chunks])
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index, embeddings

# -------- Improved Retrieval --------
def improved_retrieve(query, index, chunks, model, k=15):
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k)

    grouped = defaultdict(list)

    for idx in indices[0]:
        chunk = chunks[idx]
        grouped[chunk["source"]].append(chunk["text"])

    # Sort papers by number of relevant chunks
    ranked_sources = sorted(grouped.items(), key=lambda x: len(x[1]), reverse=True)

    # Pick top 2 papers
    final_context = []
    for source, texts in ranked_sources[:2]:
        final_context.extend(texts[:3])  # max 3 chunks per paper

    return final_context

# -------- MAIN --------
if __name__ == "__main__":
    docs = load_documents("data/papers")

    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        for c in chunks:
            all_chunks.append({"text": c, "source": doc["source"]})

    model = SentenceTransformer("all-MiniLM-L6-v2")
    index, embeddings = build_index(all_chunks, model)

    query = "How do large language models handle hallucination?"
    results = improved_retrieve(query, index, all_chunks, model)

    print("\n--- Retrieved Context (Improved) ---\n")
    for r in results:
        print(r[:500], "\n")
