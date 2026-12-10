
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# 1. Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME", "research-paper-rag"
)

if not GOOGLE_API_KEY or not PINECONE_API_KEY:
    raise ValueError(
        "API keys missing. Check your project's .env file."
    )


# 2. Load the source document
data_path = Path(__file__).resolve().parents[1] / "data" / "sample.txt"

loader = TextLoader(str(data_path), encoding="utf-8")
documents = loader.load()

print("Documents loaded:", len(documents))


# 3. Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print("Chunks created:", len(chunks))


# 4. Generate local embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# 5. Create Pinecone index if needed
pc = Pinecone(api_key=PINECONE_API_KEY)

existing_indexes = pc.list_indexes().names()

if INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print("Creating Pinecone index...")

    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(2)

    print("Pinecone index is ready.")
else:
    print("Using existing index:", INDEX_NAME)


# 6. Store chunks and embeddings in Pinecone
vector_store = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings
)

# Stable IDs prevent duplicate records when rerunning this script.
ids = [
    f"sample-document-chunk-{i}"
    for i in range(len(chunks))
]

vector_store.add_documents(chunks, ids=ids)

print("Document chunks stored in Pinecone.")


# 7. Retrieve top-3 relevant chunks
question = input("\nAsk a question about RAG: ")

retrieved_docs = vector_store.similarity_search(
    question,
    k=3
)

context = "\n\n".join(
    doc.page_content for doc in retrieved_docs
)

print("\nRetrieved chunks:", len(retrieved_docs))


# 8. Generate a grounded answer using Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
You are a helpful RAG assistant.

Answer the question using only the context below.
If the answer is not present in the context, say:
"I could not find this information in the provided documents."

Do not invent facts.

Context:
{context}

Question:
{question}

Answer:
""")

chain = prompt | llm | StrOutputParser()

answer = chain.invoke({
    "context": context,
    "question": question
})

print("\n--- RAG ANSWER ---")
print(answer)

print("\n--- SOURCES ---")
for i, doc in enumerate(retrieved_docs, start=1):
    print(f"\nSource {i}: {doc.metadata.get('source', 'Unknown')}")
    print(doc.page_content[:250])
