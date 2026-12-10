
from load_papers import all_chunks

keywords = [
    "rejection sampling",
    "Proximal Policy Optimization",
    "reward model",
    "human preference",
]

print("\n========== RLHF CHUNK INSPECTION ==========")

for keyword in keywords:
    print(f"\n\n--- Keyword: {keyword} ---")
    matches = 0

    for chunk in all_chunks:
        if chunk.metadata.get("arxiv_id") != "2307.09288":
            continue

        if keyword.lower() in chunk.page_content.lower():
            matches += 1
            print(
                f"\nPage: {chunk.metadata.get('page')} | "
                f"Chunk ID: {chunk.metadata.get('chunk_id')}"
            )
            print(chunk.page_content[:700])

    print(f"\nTotal matching chunks: {matches}")
