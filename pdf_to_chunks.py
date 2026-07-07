import os
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
import pypdf

# ==============================
# CONFIGURATION
# ==============================
PDF_PATH = "SECTION A.pdf"          # Your PDF file
QDRANT_PATH = "./qdrant_db"         # Qdrant database folder
COLLECTION_NAME = "lung_cancer_collection"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
CHUNK_SIZE = 500                    # Characters per chunk
CHUNK_OVERLAP = 50                  # Overlap between chunks

# ==============================
# STEP 1: EXTRACT TEXT FROM PDF
# ==============================
def extract_text_from_pdf(pdf_path: str) -> str:
    print(f"📄 Reading PDF: {pdf_path}")
    reader = pypdf.PdfReader(pdf_path)
    full_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            full_text += f"\n{text}"
        print(f"   ✅ Page {i+1}/{len(reader.pages)} extracted")
    print(f"✅ Total text extracted: {len(full_text)} characters")
    return full_text

# ==============================
# STEP 2: SPLIT INTO CHUNKS
# ==============================
def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    print(f"\n✂️  Splitting text into chunks (size={chunk_size}, overlap={overlap})...")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    print(f"✅ Total chunks created: {len(chunks)}")
    return chunks

# ==============================
# STEP 3: SETUP QDRANT
# ==============================
def setup_qdrant(client: QdrantClient, vector_size: int):
    print(f"\n🗄️  Setting up Qdrant collection: {COLLECTION_NAME}")
    
    # Check if collection already exists
    existing = [c.name for c in client.get_collections().collections]
    
    if COLLECTION_NAME in existing:
        print(f"   ⚠️  Collection '{COLLECTION_NAME}' already exists — deleting and recreating...")
        client.delete_collection(COLLECTION_NAME)
    
    # Create fresh collection
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=qdrant_models.VectorParams(
            size=vector_size,
            distance=qdrant_models.Distance.COSINE
        )
    )
    print(f"✅ Collection '{COLLECTION_NAME}' created successfully")

# ==============================
# STEP 4: EMBED AND SAVE
# ==============================
def embed_and_save(chunks: list, model: SentenceTransformer, client: QdrantClient):
    print(f"\n🔢 Embedding {len(chunks)} chunks...")
    
    # Embed all chunks at once (faster)
    embeddings = model.encode(chunks, show_progress_bar=True, batch_size=8)
    
    print(f"\n💾 Saving to Qdrant...")
    
    # Save in batches of 100
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i+batch_size]
        batch_embeddings = embeddings[i:i+batch_size]
        
        points = [
            qdrant_models.PointStruct(
                id=i + j,
                vector=batch_embeddings[j].tolist(),
                payload={"content": batch_chunks[j], "chunk_index": i + j}
            )
            for j in range(len(batch_chunks))
        ]
        
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        print(f"   ✅ Saved chunks {i+1} to {i+len(batch_chunks)}")
    
    print(f"\n✅ All {len(chunks)} chunks saved to Qdrant!")

# ==============================
# STEP 5: SAVE CHUNKS TO JSON
# ==============================
def save_chunks_to_json(chunks: list, output_path: str = "lung_cancer_chunks.json"):
    data = [{"chunk_index": i, "content": chunk} for i, chunk in enumerate(chunks)]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ Chunks saved to {output_path}")

# ==============================
# MAIN
# ==============================
def main():
    print("=" * 50)
    print("🫁 Lung Cancer RAG - PDF Embedding Pipeline")
    print("=" * 50)

    # Check PDF exists
    if not os.path.exists(PDF_PATH):
        print(f"❌ PDF not found: {PDF_PATH}")
        print(f"   Make sure '{PDF_PATH}' is in the same folder as this script.")
        return

    # Step 1: Extract text
    text = extract_text_from_pdf(PDF_PATH)
    if not text.strip():
        print("❌ No text extracted from PDF. It may be a scanned/image PDF.")
        return

    # Step 2: Split into chunks
    chunks = split_into_chunks(text)
    if not chunks:
        print("❌ No chunks created.")
        return

    # Step 3: Save chunks to JSON (backup)
    save_chunks_to_json(chunks)

    # Step 4: Load embedding model
    print(f"\n🤖 Loading embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    vector_size = model.get_sentence_embedding_dimension()
    print(f"✅ Model loaded | Vector size: {vector_size}")

    # Step 5: Setup Qdrant
    client = QdrantClient(path=QDRANT_PATH)
    setup_qdrant(client, vector_size)

    # Step 6: Embed and save
    embed_and_save(chunks, model, client)

    # Done
    print("\n" + "=" * 50)
    print("🎉 Pipeline Complete!")
    print(f"   📄 PDF: {PDF_PATH}")
    print(f"   🔢 Total Chunks: {len(chunks)}")
    print(f"   🗄️  Saved to: {QDRANT_PATH}/{COLLECTION_NAME}")
    print("=" * 50)
    print("\n✅ You can now run: uvicorn lung_rag_system:app --reload")

if __name__ == "__main__":
    main()