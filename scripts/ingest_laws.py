import os
import re
import chromadb
import ollama
from pypdf import PdfReader

RAW_LAWS_DIR = os.path.join("data", "raw_laws")
CHROMA_DIR = os.path.join("data", "chroma_db")
COLLECTION_NAME = "dpdp_statutes"
EMBED_MODEL = "nomic-embed-text"

def clean_english_text(raw_text: str) -> str:
    """Drop bilingual header lines containing Hindi, keeping pure English lines."""
    clean_lines = [
        line.strip()
        for line in raw_text.splitlines()
        if not re.search(r"[\u0900-\u097F]", line)
    ]
    return re.sub(r"\s+", " ", " ".join(clean_lines)).strip()

def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Split clean text into overlapping chunks."""
    chunks = []
    step = size - overlap
    for i in range(0, len(text), step):
        piece = text[i : i + size].strip()
        if len(piece) > 100:
            chunks.append(piece)
    return chunks

def extract_chunks(pdf_path: str, source_label: str) -> tuple[list, list, list]:
    """Read an English PDF, drop Hindi header lines, and return chunks."""
    reader = PdfReader(pdf_path)
    docs, metas, ids = [], [], []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        clean_text = clean_english_text(raw_text)
        for idx, chunk in enumerate(chunk_text(clean_text)):
            docs.append(chunk)
            metas.append({"source": source_label, "page": page_num, "chunk": idx})
            ids.append(f"{source_label.replace(' ', '_')}_p{page_num}_c{idx}")

    print(f"{source_label}: Processed {len(reader.pages)} pages into {len(docs)} clean English chunks.")
    return docs, metas, ids

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings locally using Ollama."""
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]

def ingest_all():
    """Embed DPDP Act 2023 and DPDP Rules 2025 into data/chroma_db."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    sources = [
        ("DPDP Act 2023", os.path.join(RAW_LAWS_DIR, "DPDP_Act_2023.pdf")),
        ("DPDP Rules 2025", os.path.join(RAW_LAWS_DIR, "DPDP_Rules_2025.pdf")),
    ]

    all_docs, all_metas, all_ids = [], [], []
    for label, path in sources:
        if not os.path.exists(path):
            print(f"[WARNING] Missing file: {path}")
            continue
        docs, metas, ids = extract_chunks(path, label)
        all_docs.extend(docs)
        all_metas.extend(metas)
        all_ids.extend(ids)

    if not all_docs:
        print(f"No PDFs found in '{RAW_LAWS_DIR}/'. Check filenames and run again.")
        return

    embeddings = embed_texts(all_docs)
    collection.upsert(
        documents=all_docs,
        embeddings=embeddings,
        metadatas=all_metas,
        ids=all_ids,
    )
    print(f"\nSuccess! Saved {len(all_docs)} total chunks to '{CHROMA_DIR}/' using Ollama.")

if __name__ == "__main__":
    ingest_all()
