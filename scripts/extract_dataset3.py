"""
Extract Dataset 3 from SciSciNet for UW Papers LLM Chatbot

Dataset 3: UW + All fields + 22 years (2000-2021)
For LLM-powered research paper analysis with Vega-Lite visualizations
"""

import pandas as pd
import zipfile
from pathlib import Path

# Configuration
DATA_DIR = Path("/Users/jiachenzhong/Documents/jiachen/yifang/fulldata")
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "dataset3_llm"

UW_AFFILIATION_ID = "201448701.0"
END_YEAR = 2021
START_YEAR = 2000  # 22 years: 2000-2021

print("=" * 80)
print("📊 SciSciNet Data Extraction for UW Papers LLM Chatbot")
print("Project 2: All Fields 2000-2021")
print("=" * 80)

def get_uw_papers():
    """Step 1: Get all UW paper IDs from affiliations."""
    print("\n🎓 Step 1: Extracting ALL UW papers...")

    affiliation_file = DATA_DIR / "SciSciNet_PaperAuthorAffiliations.tsv"
    uw_papers = set()

    for chunk_num, chunk in enumerate(pd.read_csv(
        affiliation_file,
        sep='\t',
        chunksize=100000,
        dtype={'PaperID': str, 'AffiliationID': str}
    )):
        uw_chunk = chunk[chunk['AffiliationID'] == UW_AFFILIATION_ID]
        uw_papers.update(uw_chunk['PaperID'].unique())

        if chunk_num % 500 == 0:
            print(f"  Processed {chunk_num * 100000:,} rows, found {len(uw_papers):,} UW papers...")

    print(f"✅ Found {len(uw_papers):,} total UW papers")
    return uw_papers

def get_paper_details(paper_ids):
    """Step 2: Get paper details (year, citations, etc.)."""
    print(f"\n📄 Step 2: Extracting paper details for {len(paper_ids):,} papers...")

    papers_file = DATA_DIR / "SciSciNet_Papers.tsv"
    paper_ids_set = set(paper_ids)
    chunks = []

    for chunk_num, chunk in enumerate(pd.read_csv(
        papers_file,
        sep='\t',
        chunksize=100000,
        dtype={'PaperID': str}
    )):
        matched = chunk[chunk['PaperID'].isin(paper_ids_set)]
        if len(matched) > 0:
            chunks.append(matched)

        if chunk_num % 500 == 0:
            total_found = sum(len(c) for c in chunks)
            print(f"  Processed {chunk_num * 100000:,} rows, found {total_found:,} papers...")

        if sum(len(c) for c in chunks) >= len(paper_ids):
            break

    papers_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"✅ Extracted {len(papers_df):,} paper records")
    return papers_df

def get_paper_fields(paper_ids):
    """Step 3: Get paper-field associations."""
    print(f"\n🏷️  Step 3: Extracting paper fields...")

    fields_file = DATA_DIR / "SciSciNet_PaperFields.tsv"
    paper_ids_set = set(paper_ids)
    chunks = []

    for chunk_num, chunk in enumerate(pd.read_csv(
        fields_file,
        sep='\t',
        chunksize=100000,
        dtype={'PaperID': str, 'FieldID': str}
    )):
        matched = chunk[chunk['PaperID'].isin(paper_ids_set)]
        if len(matched) > 0:
            chunks.append(matched)

        if chunk_num % 500 == 0:
            total_found = sum(len(c) for c in chunks)
            print(f"  Processed {chunk_num * 100000:,} rows, found {total_found:,} associations...")

        if sum(len(c) for c in chunks) >= len(paper_ids) * 2:
            break

    fields_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"✅ Extracted {len(fields_df):,} paper-field associations")
    return fields_df

def get_paper_references(paper_ids):
    """Step 4: Get paper references (citations)."""
    print(f"\n🔗 Step 4: Extracting paper references...")

    # Check if references file exists
    refs_zip = DATA_DIR / "SciSciNet_PaperReferences.tsv.zip"
    refs_tsv = DATA_DIR / "SciSciNet_PaperReferences.tsv"

    if not refs_zip.exists() and not refs_tsv.exists():
        print("  ⚠️  References file not found, skipping...")
        return pd.DataFrame()

    paper_ids_set = set(paper_ids)
    chunks = []

    if refs_tsv.exists():
        ref_file = refs_tsv
    else:
        print("  Unzipping references file...")
        with zipfile.ZipFile(refs_zip, 'r') as zf:
            zf.extractall(DATA_DIR)
        ref_file = refs_tsv

    for chunk_num, chunk in enumerate(pd.read_csv(
        ref_file,
        sep='\t',
        chunksize=100000,
        dtype={'Citing_PaperID': str, 'Cited_PaperID': str}
    )):
        # Keep edges where source is a UW paper
        matched = chunk[chunk['Citing_PaperID'].isin(paper_ids_set)]
        if len(matched) > 0:
            chunks.append(matched)

        if chunk_num % 500 == 0:
            total_found = sum(len(c) for c in chunks)
            print(f"  Processed {chunk_num * 100000:,} rows, found {total_found:,} citations...")

        if sum(len(c) for c in chunks) >= len(paper_ids) * 5:
            break

    refs_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"✅ Extracted {len(refs_df):,} citation edges")
    return refs_df

def get_paper_authors(paper_ids):
    """Step 5: Get paper-author affiliations."""
    print(f"\n👥 Step 5: Extracting paper-author affiliations...")

    affiliation_file = DATA_DIR / "SciSciNet_PaperAuthorAffiliations.tsv"
    paper_ids_set = set(paper_ids)
    chunks = []

    for chunk_num, chunk in enumerate(pd.read_csv(
        affiliation_file,
        sep='\t',
        chunksize=100000,
        dtype={'PaperID': str}
    )):
        matched = chunk[chunk['PaperID'].isin(paper_ids_set)]
        if len(matched) > 0:
            chunks.append(matched)

        if chunk_num % 500 == 0:
            total_found = sum(len(c) for c in chunks)
            print(f"  Processed {chunk_num * 100000:,} rows, found {total_found:,} author-paper links...")

        if sum(len(c) for c in chunks) >= len(paper_ids) * 3:
            break

    authors_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"✅ Extracted {len(authors_df):,} author-paper associations")
    return authors_df

def get_patent_links(paper_ids):
    """Step 6: Get patent citation links."""
    print(f"\n🔬 Step 6: Extracting patent links...")

    patent_file = DATA_DIR / "SciSciNet_Link_Patents.tsv"

    if not patent_file.exists():
        print("  ⚠️  Patent links file not found, skipping...")
        return pd.DataFrame()

    paper_ids_set = set(paper_ids)
    chunks = []

    for chunk_num, chunk in enumerate(pd.read_csv(
        patent_file,
        sep='\t',
        chunksize=100000,
        dtype={'PaperID': str}
    )):
        matched = chunk[chunk['PaperID'].isin(paper_ids_set)]
        if len(matched) > 0:
            chunks.append(matched)

        if chunk_num % 100 == 0 and chunks:
            total_found = sum(len(c) for c in chunks)
            print(f"  Processed {chunk_num * 100000:,} rows, found {total_found:,} patent links...")

    patents_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"✅ Extracted {len(patents_df):,} patent citation links")
    return patents_df

def main():
    """Main extraction workflow for Dataset 3."""

    # Step 1: Get all UW papers
    uw_paper_ids = get_uw_papers()

    if len(uw_paper_ids) == 0:
        print("❌ No UW papers found!")
        return

    # Step 2: Get paper details for all UW papers
    all_papers = get_paper_details(list(uw_paper_ids))

    # Step 3: Get paper fields for all UW papers
    all_fields = get_paper_fields(list(uw_paper_ids))

    # Filter for Dataset 3: All fields + 2000-2021
    print("\n" + "="*80)
    print("📗 Filtering Dataset 3: UW + All fields + 22 years (2000-2021)")
    print("="*80)

    papers = all_papers[
        (all_papers['Year'] >= START_YEAR) &
        (all_papers['Year'] <= END_YEAR)
    ].copy()

    print(f"  Filtered to {len(papers):,} papers (all fields + 2000-2021)")

    if len(papers) == 0:
        print("  ⚠️  No papers found!")
        return

    paper_ids = papers['PaperID'].tolist()

    # Get associated data (all needed for LLM queries)
    paper_fields = all_fields[all_fields['PaperID'].isin(paper_ids)]
    paper_refs = get_paper_references(paper_ids)
    paper_authors = get_paper_authors(paper_ids)
    paper_patents = get_patent_links(paper_ids)

    # Load fields reference
    fields_ref = pd.read_csv(DATA_DIR / "SciSciNet_Fields.tsv", sep='\t')

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save
    papers.to_csv(OUTPUT_DIR / "papers.csv", index=False)
    paper_fields.to_csv(OUTPUT_DIR / "paper_fields.csv", index=False)
    paper_refs.to_csv(OUTPUT_DIR / "paper_references.csv", index=False)
    paper_authors.to_csv(OUTPUT_DIR / "paper_author_affiliations.csv", index=False)
    paper_patents.to_csv(OUTPUT_DIR / "paper_patents.csv", index=False)
    fields_ref.to_csv(OUTPUT_DIR / "fields.csv", index=False)

    print(f"\n✅ Dataset 3 saved to {OUTPUT_DIR}")
    print(f"  - {len(papers):,} papers")
    print(f"  - {len(paper_fields):,} field associations")
    print(f"  - {len(paper_refs):,} citation edges")
    print(f"  - {len(paper_authors):,} author associations")
    print(f"  - {len(paper_patents):,} patent citations")
    print(f"  - {len(fields_ref):,} field definitions")

    print("\n" + "="*80)
    print("✅ DATASET 3 EXTRACTION COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    main()
