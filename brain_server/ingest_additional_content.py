# brain_server/ingest_additional_content.py
#
# Adds the new .txt knowledge files in data_additional/ to the EXISTING
# Chroma vector database, without touching or re-ingesting the original
# 3 PDFs. Run this once from the REPO ROOT (nao_neuro_RAG/), same as
# rag_server.py expects.
#
# IMPORTANT: uses the exact same embedding model as rag_server.py
# ("models/gemini-embedding-001") -- if these ever mismatch, retrieval
# breaks silently (embeddings from different models aren't comparable).

import os
import glob
import time
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

DATA_DIR = "brain_server/data/data_additional"
DB_DIR = "brain_server/neuro_db"

print("Loading new text documents...")
documents = []
for filepath in sorted(glob.glob(os.path.join(DATA_DIR, "*.txt"))):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    documents.append(Document(page_content=text, metadata={"source": filepath}))
print(f"Loaded {len(documents)} new documents.")

print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks.")

print("Connecting to existing Chroma database (additive -- won't wipe existing data)...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_db = Chroma(
    persist_directory=DB_DIR,
    embedding_function=embeddings,
    collection_name="langchain",  # must match rag_server.py exactly
)

# Embed and add in small batches with pauses, since Gemini's free-tier
# embedding endpoint rate-limits aggressively on bursts of requests.
BATCH_SIZE = 5
for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i : i + BATCH_SIZE]
    print(f"Embedding batch {i // BATCH_SIZE + 1} "
          f"({i + 1}-{min(i + BATCH_SIZE, len(chunks))} of {len(chunks)})...")
    vector_db.add_documents(batch)
    if i + BATCH_SIZE < len(chunks):
        time.sleep(65)  # stay under free-tier rate limits between batches

print("Done. New content is now searchable alongside the existing PDFs.")