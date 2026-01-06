import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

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

# -------- Build Vector Store --------
def build_index(chunks, model):
    embeddings = model.encode(chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return index, embeddings

# -------- Retrieve --------
def retrieve(query, index, chunks, model, k=3):
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k)
    return [chunks[i] for i in indices[0]]

# -------- MAIN --------
if __name__ == "__main__":
    docs = load_documents("data/papers")
    
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        all_chunks.extend(chunks)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    index, embeddings = build_index(all_chunks, model)

    query = "How do large language models handle hallucination?"
    results = retrieve(query, index, all_chunks, model)

    print("\n--- Retrieved Context (Baseline) ---\n")
    for r in results:
        print(r[:500], "\n")
