"""
Script to extract University of Washington papers from SciSciNet dataset.

This script:
1. Identifies UW institution IDs using OpenAlex API
2. Filters papers affiliated with UW from the large dataset
3. Creates a manageable subset for the chatbot application
"""

import pandas as pd
import requests
import zipfile
import os
from pathlib import Path
from tqdm import tqdm
import json

# Data paths
DATA_DIR = Path("/Users/jiachenzhong/Documents/jiachen/yifang/fulldata")
OUTPUT_DIR = Path("/Users/jiachenzhong/Documents/jiachen/yifang/project 2/data")
OUTPUT_DIR.mkdir(exist_ok=True)

def get_uw_institution_ids():
    """
    Query OpenAlex API to find University of Washington institution IDs.
    UW might have multiple IDs for different campuses.
    """
    print("🔍 Searching for University of Washington institution IDs...")

    # OpenAlex API endpoint
    url = "https://api.openalex.org/institutions"
    params = {
        "search": "University of Washington",
        "filter": "country_code:US"
    }

    response = requests.get(url, params=params)

    if response.status_code != 200:
        print(f"❌ API request failed: {response.status_code}")
        return []

    data = response.json()

    uw_institutions = []
    for inst in data.get('results', []):
        name = inst.get('display_name', '')
        if 'University of Washington' in name and 'Seattle' in name:
            # Extract the numeric ID from the OpenAlex ID (format: https://openalex.org/I...)
            openalex_id = inst.get('id', '')
            numeric_id = openalex_id.split('/')[-1].replace('I', '')

            uw_institutions.append({
                'id': numeric_id,
                'name': name,
                'openalex_id': openalex_id,
                'works_count': inst.get('works_count', 0)
            })
            print(f"✅ Found: {name} (ID: {numeric_id}, Papers: {inst.get('works_count', 0)})")

    # Save institution info
    with open(OUTPUT_DIR / "uw_institutions.json", 'w') as f:
        json.dump(uw_institutions, f, indent=2)

    return [inst['id'] for inst in uw_institutions]

def extract_uw_papers(uw_institution_ids, sample_size=10000):
    """
    Extract papers affiliated with University of Washington.
    Uses chunked reading to handle large files efficiently.
    """
    print(f"\n📄 Extracting UW papers from PaperAuthorAffiliations...")

    # Read affiliation data in chunks
    affiliation_file = DATA_DIR / "SciSciNet_PaperAuthorAffiliations.tsv"

    uw_paper_ids = set()
    chunk_size = 100000

    print(f"Processing {affiliation_file.name} in chunks of {chunk_size:,}...")

    for chunk_num, chunk in enumerate(pd.read_csv(
        affiliation_file,
        sep='\t',
        chunksize=chunk_size,
        dtype={'PaperID': str, 'AuthorID': str, 'AffiliationID': str}
    )):
        # Filter for UW affiliations
        uw_chunk = chunk[chunk['AffiliationID'].isin(uw_institution_ids)]
        uw_paper_ids.update(uw_chunk['PaperID'].unique())

        if chunk_num % 10 == 0:
            print(f"  Processed chunk {chunk_num}, found {len(uw_paper_ids):,} UW papers so far...")

        # Early exit if we have enough papers for sampling
        if len(uw_paper_ids) >= sample_size * 2:
            print(f"  ✅ Found sufficient papers ({len(uw_paper_ids):,}), stopping early...")
            break

    print(f"\n✅ Found {len(uw_paper_ids):,} unique UW papers")

    # Save paper IDs
    pd.DataFrame({'PaperID': list(uw_paper_ids)}).to_csv(
        OUTPUT_DIR / "uw_paper_ids.csv",
        index=False
    )

    return list(uw_paper_ids)

def extract_paper_details(uw_paper_ids, sample_size=10000):
    """
    Extract detailed information for UW papers from the Papers table.
    """
    print(f"\n📊 Extracting paper details...")

    # Check for both .zip and .tsv files
    papers_zip = DATA_DIR / "SciSciNet_Papers.zip"
    papers_tsv = DATA_DIR / "SciSciNet_Papers.tsv"

    if papers_tsv.exists():
        papers_file = papers_tsv
        print(f"  Using {papers_file.name}...")
    elif papers_zip.exists():
        papers_file = papers_zip
        print(f"  Using {papers_file.name}...")
    else:
        print(f"  ❌ Papers file not found!")
        return pd.DataFrame()

    # Sample papers if we have too many
    if len(uw_paper_ids) > sample_size:
        import random
        uw_paper_ids = random.sample(uw_paper_ids, sample_size)
        print(f"  Sampled {sample_size:,} papers for analysis")

    uw_paper_ids_set = set(uw_paper_ids)

    # Read in chunks
    chunks = []
    chunk_count = 0

    if papers_file.suffix == '.tsv':
        # Read TSV directly
        for chunk in pd.read_csv(
            papers_file,
            sep='\t',
            chunksize=100000,
            dtype={'PaperID': str}
        ):
            chunk_count += 1
            uw_chunk = chunk[chunk['PaperID'].isin(uw_paper_ids_set)]
            if len(uw_chunk) > 0:
                chunks.append(uw_chunk)

            if chunk_count % 100 == 0:
                print(f"  Processed {chunk_count} chunks, found {sum(len(c) for c in chunks):,} papers...")

            # Stop if we have all papers
            if sum(len(c) for c in chunks) >= len(uw_paper_ids):
                break
    else:
        # Read from zip
        with zipfile.ZipFile(papers_file, 'r') as zip_ref:
            tsv_name = zip_ref.namelist()[0]
            with zip_ref.open(tsv_name) as f:
                for chunk in pd.read_csv(
                    f,
                    sep='\t',
                    chunksize=100000,
                    dtype={'PaperID': str}
                ):
                    uw_chunk = chunk[chunk['PaperID'].isin(uw_paper_ids_set)]
                    if len(uw_chunk) > 0:
                        chunks.append(uw_chunk)

                    # Stop if we have all papers
                    if sum(len(c) for c in chunks) >= len(uw_paper_ids):
                        break

    if chunks:
        uw_papers = pd.concat(chunks, ignore_index=True)
        print(f"✅ Extracted {len(uw_papers):,} paper records")

        # Save to CSV
        uw_papers.to_csv(OUTPUT_DIR / "uw_papers.csv", index=False)

        # Print summary statistics
        print("\n📈 Dataset Summary:")
        print(f"  Total papers: {len(uw_papers):,}")
        print(f"  Year range: {uw_papers['Year'].min():.0f} - {uw_papers['Year'].max():.0f}")
        print(f"  Avg citations: {uw_papers['Citation_Count'].mean():.1f}")

        return uw_papers
    else:
        print("❌ No papers found")
        return pd.DataFrame()

def extract_paper_fields(uw_paper_ids):
    """
    Extract field/discipline information for UW papers.
    """
    print(f"\n🏷️  Extracting paper fields...")

    paper_fields_file = DATA_DIR / "SciSciNet_PaperFields.tsv"
    uw_paper_ids_set = set(uw_paper_ids)

    chunks = []
    for chunk in pd.read_csv(
        paper_fields_file,
        sep='\t',
        chunksize=100000,
        dtype={'PaperID': str, 'FieldID': str}
    ):
        uw_chunk = chunk[chunk['PaperID'].isin(uw_paper_ids_set)]
        if len(uw_chunk) > 0:
            chunks.append(uw_chunk)

    if chunks:
        uw_paper_fields = pd.concat(chunks, ignore_index=True)
        print(f"✅ Extracted {len(uw_paper_fields):,} paper-field associations")
        uw_paper_fields.to_csv(OUTPUT_DIR / "uw_paper_fields.csv", index=False)
        return uw_paper_fields
    else:
        return pd.DataFrame()

def load_fields_mapping():
    """
    Load the fields reference table.
    """
    print(f"\n📚 Loading fields reference...")
    fields = pd.read_csv(DATA_DIR / "SciSciNet_Fields.tsv", sep='\t')
    fields.to_csv(OUTPUT_DIR / "fields.csv", index=False)
    print(f"✅ Loaded {len(fields):,} field definitions")
    return fields

def main():
    """
    Main execution flow.
    """
    print("=" * 70)
    print("🎓 University of Washington - SciSciNet Data Extraction")
    print("=" * 70)

    # Step 1: Get UW institution IDs
    uw_ids = get_uw_institution_ids()

    if not uw_ids:
        print("\n❌ No UW institutions found. Using confirmed UW Seattle ID...")
        # University of Washington Seattle ID (confirmed from OpenAlex)
        uw_ids = ['201448701.0']  # UW Seattle MAG/OpenAlex ID

    print(f"\nUsing institution IDs: {uw_ids}")

    # Step 2: Extract UW papers
    uw_paper_ids = extract_uw_papers(uw_ids, sample_size=10000)

    if not uw_paper_ids:
        print("❌ No papers found. Exiting.")
        return

    # Step 3: Extract paper details
    uw_papers = extract_paper_details(uw_paper_ids)

    if uw_papers.empty:
        print("❌ No paper details found. Exiting.")
        return

    # Step 4: Extract paper fields
    extract_paper_fields(uw_paper_ids)

    # Step 5: Load fields mapping
    load_fields_mapping()

    print("\n" + "=" * 70)
    print("✅ Data extraction complete!")
    print(f"📁 Output directory: {OUTPUT_DIR}")
    print("=" * 70)

    # List generated files
    print("\n📂 Generated files:")
    for file in sorted(OUTPUT_DIR.glob("*")):
        size = file.stat().st_size / (1024 * 1024)  # Convert to MB
        print(f"  - {file.name} ({size:.2f} MB)")

if __name__ == "__main__":
    main()