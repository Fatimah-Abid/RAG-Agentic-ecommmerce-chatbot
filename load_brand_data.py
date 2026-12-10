
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# 1. Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "brand_chatbot" / "data" / "brand_info.txt"

# 2. Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "research-paper-rag")
NAMESPACE = "melo-brand"

if not os.getenv("PINECONE_API_KEY"):
    raise ValueError("PINECONE_API_KEY .env file mein nahi mili.")

# 3. Read MELO information
if not DATA_FILE.exists():
    raise FileNotFoundError(f"Brand data file nahi mili: {DATA_FILE}")

with open(DATA_FILE, "r", encoding="utf-8") as file:
    brand_text = file.read().strip()

if not brand_text:
    raise ValueError("brand_info.txt empty hai.")

print("MELO brand information loaded successfully.")
print("Characters:", len(brand_text))

# 4. Convert text into a Document
document = Document(
    page_content=brand_text,
    metadata={"source": "brand_info.txt"}
)

# 5. Split the document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
)

chunks = splitter.split_documents([document])

for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = f"melo-{i}"

print("Total chunks created:", len(chunks))

# 6. Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 7. Store chunks in Pinecone
# Separate namespace keeps MELO data apart from research papers.
vector_store = PineconeVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    index_name=INDEX_NAME,
    namespace=NAMESPACE,
    ids=[f"melo-{i}" for i in range(len(chunks))],
)

print("\nMELO knowledge base indexed successfully!")
print("Pinecone index:", INDEX_NAME)
print("Namespace:", NAMESPACE)
print("Chunks indexed:", len(chunks))
