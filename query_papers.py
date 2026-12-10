
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate


# 1. Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")

# 2. Load the same embedding model used during indexing
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Connect to the existing Pinecone index and namespace
vector_store = PineconeVectorStore(
    index_name=INDEX_NAME,
    embedding=embeddings,
    namespace="research-papers",
)

# 4. Set up Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

# 5. Create a grounded prompt

prompt = ChatPromptTemplate.from_template("""
You are a research assistant answering questions using research papers.

Rules:
1. Use only information supported by the provided context.
2. Do not invent dates, numbers, or facts.
3. If the context does not contain the answer, say:
   "I could not find this information in the provided research papers."
4. Cite factual claims using the source labels included in the context,
   for example [Source 1, Page 8].
5. If sources do not support a detail, do not include that detail.

Context:
{context}

Question:
{question}

Provide a clear, concise answer with source citations.
""")

# 6. Ask a question
question = input("Ask a question about the research papers: ")

# 7. Retrieve relevant chunks from Pinecone

documents = vector_store.similarity_search(
    "Llama 2-Chat RLHF reward model PPO rejection sampling iterative fine-tuning",
    k=10,
    namespace="research-papers",
)
# Debug: show which chunks were retrieved
print("\nRetrieved chunk count:", len(documents))

for i, doc in enumerate(documents, start=1):
    print(
        f"Chunk {i}: "
        f"{doc.metadata.get('paper_title', 'Unknown')} | "
        f"Page {doc.metadata.get('page', 'Unknown')} | "
        f"Characters: {len(doc.page_content)}"
    )
print("\n========== RETRIEVED SOURCES ==========")

for i, doc in enumerate(documents, start=1):
    print(f"\nSource {i}")
    print("Paper:", doc.metadata.get("paper_title", "Unknown"))
    print("arXiv ID:", doc.metadata.get("arxiv_id", "Unknown"))
    print("Page:", doc.metadata.get("page", "Unknown"))
    print("Text:", doc.page_content[:500])

# 8. Generate an answer from retrieved context

context = "\n\n".join(
    f"[Source {i}, Page {doc.metadata.get('page', 'Unknown')}]\n"
    f"Paper: {doc.metadata.get('paper_title', 'Unknown')}\n"
    f"arXiv ID: {doc.metadata.get('arxiv_id', 'Unknown')}\n"
    f"{doc.page_content}"
    for i, doc in enumerate(documents, start=1)
)

chain = prompt | llm

response = chain.invoke({
    "context": context,
    "question": question,
})

print("\n========== ANSWER ==========")
print(response.content)

