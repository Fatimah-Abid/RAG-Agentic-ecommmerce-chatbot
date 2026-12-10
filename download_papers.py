
from pathlib import Path

import requests


# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = PROJECT_ROOT / "research_papers" / "data" / "papers"

PAPERS_DIR.mkdir(parents=True, exist_ok=True)


# Five research papers from arXiv
PAPERS = {
    "attention_is_all_you_need": "1706.03762",
    "retrieval_augmented_generation": "2005.11401",
    "lora": "2106.09685",
    "instruction_tuning_rlhf": "2203.02155",
    "llama_2": "2307.09288",
}


def download_paper(name, arxiv_id):
    pdf_path = PAPERS_DIR / f"{name}.pdf"

    # Skip a valid PDF that has already been downloaded.
    if pdf_path.exists():
        with pdf_path.open("rb") as file:
            if file.read(5) == b"%PDF-":
                print(f"Already downloaded: {pdf_path.name}")
                return True

    url = f"https://arxiv.org/pdf/{arxiv_id}"

    try:
        print(f"Downloading {name} ({arxiv_id})...")

        response = requests.get(
            url,
            timeout=90,
            headers={"User-Agent": "ResearchPaperRAG/1.0"}
        )
        response.raise_for_status()

        # Confirm the response is actually a PDF.
        if not response.content.startswith(b"%PDF-"):
            print(f"ERROR: Response is not a PDF: {name}")
            return False

        # Write only after the PDF has been validated.
        pdf_path.write_bytes(response.content)

        print(f"Saved: {pdf_path.name}")
        return True

    except requests.RequestException as error:
        print(f"ERROR downloading {name}: {error}")
        return False


if __name__ == "__main__":
    successful = 0

    for name, arxiv_id in PAPERS.items():
        if download_paper(name, arxiv_id):
            successful += 1

    print(f"\nDownload complete: {successful}/{len(PAPERS)} papers")

    if successful < len(PAPERS):
        print("Some papers failed. Check the errors and run again.")
