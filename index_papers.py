
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

# Import the paper-loading configuration and chunking logic
from load_papers import PAPERS, PAPERS_DIR, splitter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

import os

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME", "research-paper-rag"
)

if not API_KEY:
    raise ValueError("PINECONE_API_KEY is missing in .env")

# 1. Load papers and create chunks again
# This keeps the indexing script independent and reproducible.
all_chunks = []

for filename, info in PAPERS.items():
    pdf_path = PAPERS_DIR / filename

    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    from langchain_community.document_loaders import PyPDFLoader

    pages = PyPDFLoader(str(pdf_path)).load()

    for page in pages:
        page.metadata["paper_title"] = info["title"]
        page.metadata["arxiv_id"] = info["arxiv_id"]
        page.metadata["source"] = filename

    chunks = splitter.split_documents(pages)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{info['arxiv_id']}-{i}"

    all_chunks.extend(chunks)

print("Total chunks to index:", len(all_chunks))

# 2. Load the local embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Check the Pinecone index
pc = Pinecone(api_key=API_KEY)
index_names = pc.list_indexes().names()

if INDEX_NAME not in index_names:
    raise ValueError(
        f"Pinecone index '{INDEX_NAME}' not found. "
        "Run basic_rag.py first to create it."
    )

description = pc.describe_index(INDEX_NAME)

if description.dimension != 384:
    raise ValueError(
        f"Index dimension is {description.dimension}, "
        "but the embedding model produces 384 dimensions. "
        "Create a separate index with dimension=384."
    )

# 4. Store chunks in batches
# Use a separate namespace so sample.txt records remain separate.
vector_store = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings,
    namespace="research-papers",
)

BATCH_SIZE = 50

for start in range(0, len(all_chunks), BATCH_SIZE):
    batch = all_chunks[start:start + BATCH_SIZE]
    ids = [doc.metadata["chunk_id"] for doc in batch]

    vector_store.add_documents(batch, ids=ids)

    print(
        f"Indexed {min(start + BATCH_SIZE, len(all_chunks))}"
        f"/{len(all_chunks)} chunks"
    )

print("\nIndexing complete!")
print("Namespace: research-papers")
print("Total chunks submitted:", len(all_chunks))
