from typing import List
from Bio import Entrez
from src.config import settings

# Set contact email required by NCBI Entrez API
Entrez.email = settings.pubmed_email


def search_toxicity_literature(compound_name: str, target_name: str, max_articles: int = 3) -> List[str]:
    """
    Search NCBI PubMed for recent biomedical papers discussing toxicity,
    adverse effects, or clinical failures of a given compound/target pair.
    """
    query = f"({compound_name} OR {target_name}) AND (toxicity OR hepatotoxicity OR adverse effects OR clinical trial failure)"

    try:
        # Step 1: Search PubMed IDs matching the query
        search_handle = Entrez.esearch(db="pubmed", term=query, retmax=max_articles, sort="relevance")
        search_results = Entrez.read(search_handle)
        search_handle.close()

        pmids = search_results.get("IdList", [])
        if not pmids:
            return [f"No specific toxicity literature alerts found in PubMed for {compound_name}."]

        # Step 2: Fetch article titles and abstracts
        fetch_handle = Entrez.efetch(db="pubmed", id=",".join(pmids), rettype="abstract", retmode="xml")
        articles_data = Entrez.read(fetch_handle)
        fetch_handle.close()

        notes: List[str] = []
        for article in articles_data.get("PubmedArticle", []):
            citation = article["MedlineCitation"]
            pmid = str(citation["PMID"])
            title = citation["Article"].get("ArticleTitle", "Untitled")

            abstract_parts = citation["Article"].get("Abstract", {}).get("AbstractText", [])
            abstract_text = " ".join(str(part) for part in abstract_parts)
            snippet = abstract_text[:300] + "..." if len(abstract_text) > 300 else abstract_text

            notes.append(f"[PMID:{pmid}] {title} — Summary: {snippet}")

        return notes if notes else [f"Articles found for {compound_name}, but abstracts were unavailable."]

    except Exception as exc:
        return [f"PubMed lookup skipped due to network/API error: {exc}"]


if __name__ == "__main__":
    # Quick local test on Gefitinib
    papers = search_toxicity_literature("Gefitinib", "EGFR", max_articles=2)
    for p in papers:
        print(p)
        print("-" * 40)