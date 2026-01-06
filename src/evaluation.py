from baseline_retrieval import retrieve as baseline_retrieve
from improved_retrieval import improved_retrieve
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
from pypdf import PdfReader
from collections import defaultdict

# ---------- Shared Helpers ----------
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

def chunk_text(text, chunk_size=300):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

def build_index(chunks, model):
    embeddings = model.encode([c["text"] for c in chunks])
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index

# ---------- MAIN ----------
if __name__ == "__main__":
    docs = load_documents("data/papers")

    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        for c in chunks:
            all_chunks.append({"text": c, "source": doc["source"]})

    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = build_index(all_chunks, model)

    queries = [
        "How do large language models handle hallucination?",
        "What is RLHF and why is it important?",
        "What role does attention play in transformers?"
    ]

    for q in queries:
        print("\n==============================")
        print(f"QUERY: {q}")

        print("\n--- Baseline Retrieval ---")
        baseline_results = baseline_retrieve(
            q, index, [c["text"] for c in all_chunks], model
        )
        for r in baseline_results:
