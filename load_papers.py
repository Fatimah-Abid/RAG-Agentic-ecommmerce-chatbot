
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# 1. Locate the project and PDF folder
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = PROJECT_ROOT / "research_papers" / "data" / "papers"

# 2. Map each PDF filename to its paper title and arXiv ID
PAPERS = {
    "attention_is_all_you_need.pdf": {
        "title": "Attention Is All You Need",
        "arxiv_id": "1706.03762",
    },
    "retrieval_augmented_generation.pdf": {
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "arxiv_id": "2005.11401",
    },
    "lora.pdf": {
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "arxiv_id": "2106.09685",
    },
    "instruction_tuning_rlhf.pdf": {
        "title": "Training Language Models to Follow Instructions with Human Feedback",
        "arxiv_id": "2203.02155",
    },
    "llama_2.pdf": {
        "title": "Llama 2: Open Foundation and Fine-Tuned Chat Models",
        "arxiv_id": "2307.09288",
    },
}

# 3. Configure chunking
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=True,
)

all_chunks = []

# 4. Load each PDF and split its text
for filename, info in PAPERS.items():
    pdf_path = PAPERS_DIR / filename

    if not pdf_path.exists():
        print(f"WARNING: Missing PDF: {filename}")
        continue

    print(f"\nLoading: {info['title']}")

    try:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()

        # Add paper-level metadata to every page
        for page in pages:
            page.metadata["paper_title"] = info["title"]
            page.metadata["arxiv_id"] = info["arxiv_id"]
            page.metadata["source"] = filename

        chunks = splitter.split_documents(pages)

        # Add a unique identifier to each chunk
        for chunk_number, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = (
                f"{info['arxiv_id']}-{chunk_number}"
            )

        all_chunks.extend(chunks)

        print("Pages loaded:", len(pages))
        print("Chunks created:", len(chunks))

    except Exception as error:
        print(f"ERROR processing {filename}: {error}")

# 5. Summarize the result
print("\n========== SUMMARY ==========")
print("Total papers processed:", len({
    chunk.metadata["arxiv_id"] for chunk in all_chunks
}))
print("Total chunks:", len(all_chunks))

# 6. Inspect one chunk
if all_chunks:
    first_chunk = all_chunks[0]

    print("\n========== SAMPLE CHUNK ==========")
    print("Paper:", first_chunk.metadata["paper_title"])
    print("arXiv ID:", first_chunk.metadata["arxiv_id"])
    print("Page:", first_chunk.metadata.get("page"))
    print("Chunk ID:", first_chunk.metadata["chunk_id"])
    print("\nText preview:\n")
    print(first_chunk.page_content[:500])
else:
    print("No chunks were created. Check the PDFs and errors above.")
