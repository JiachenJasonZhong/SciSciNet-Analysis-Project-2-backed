"""
Create a sample dataset from SciSciNet for demonstration purposes.
Since finding UW-specific papers is challenging, we'll create a manageable
sample dataset that demonstrates the multi-agent system capabilities.
"""

import pandas as pd
import zipfile
from pathlib import Path
import random

# Paths
DATA_DIR = Path("/Users/jiachenzhong/Documents/jiachen/yifang/fulldata")
OUTPUT_DIR = Path("/Users/jiachenzhong/Documents/jiachen/yifang/project 2/data")
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("Creating Sample Dataset from SciSciNet")
print("=" * 70)

# Step 1: Load fields reference
print("\n📚 Loading fields reference...")
fields = pd.read_csv(DATA_DIR / "SciSciNet_Fields.tsv", sep='\t')
print(f"✅ Loaded {len(fields):,} field definitions")
fields.to_csv(OUTPUT_DIR / "fields.csv", index=False)

# Step 2: Sample papers from the main dataset
print("\n📄 Sampling papers...")
papers_zip = DATA_DIR / "SciSciNet_Papers.zip"

with zipfile.ZipFile(papers_zip, 'r') as zip_ref:
    tsv_name = zip_ref.namelist()[0]
    print(f"  Reading {tsv_name}...")

    with zip_ref.open(tsv_name) as f:
        # Read first N papers as sample
        papers_sample = pd.read_csv(
            f,
            sep='\t',
            nrows=50000,  # Sample 50K papers
            dtype={'PaperID': str}
        )

# Filter for papers with valid year and citation data
papers_sample = papers_sample[
    (papers_sample['Year'] >= 2000) &
    (papers_sample['Year'] <= 2023) &
    (papers_sample['Citation_Count'].notna())
]

print(f"✅ Sampled {len(papers_sample):,} papers (2000-2023)")

# Take a subset for faster processing
papers_sample = papers_sample.sample(n=min(10000, len(papers_sample)), random_state=42)
print(f"  Reduced to {len(papers_sample):,} papers for demo")

# Save papers
papers_sample.to_csv(OUTPUT_DIR / "papers.csv", index=False)

# Get paper IDs for filtering
paper_ids = set(papers_sample['PaperID'].values)

# Step 3: Get paper fields for sampled papers
print("\n🏷️  Extracting paper fields...")
paper_fields_file = DATA_DIR / "SciSciNet_PaperFields.tsv"

chunks = []
chunk_count = 0
for chunk in pd.read_csv(
    paper_fields_file,
    sep='\t',
    chunksize=100000,
    dtype={'PaperID': str, 'FieldID': str}
):
    chunk_count += 1
    matched = chunk[chunk['PaperID'].isin(paper_ids)]
    if len(matched) > 0:
        chunks.append(matched)

    if chunk_count % 100 == 0:
        print(f"  Processed {chunk_count} chunks, found {sum(len(c) for c in chunks):,} matches...")

    # Stop if we've found enough
    if sum(len(c) for c in chunks) >= len(paper_ids) * 2:
        break

if chunks:
    paper_fields = pd.concat(chunks, ignore_index=True)
    paper_fields.to_csv(OUTPUT_DIR / "paper_fields.csv", index=False)
    print(f"✅ Extracted {len(paper_fields):,} paper-field associations")
else:
    print("⚠️  No paper fields found")

# Step 4: Create summary statistics
print("\n📊 Creating data summary...")

summary = {
    "total_papers": len(papers_sample),
    "year_range": f"{papers_sample['Year'].min():.0f}-{papers_sample['Year'].max():.0f}",
    "total_citations": int(papers_sample['Citation_Count'].sum()),
    "avg_citations": float(papers_sample['Citation_Count'].mean()),
    "paper_types": papers_sample['DocType'].value_counts().to_dict(),
}

print("\n" + "=" * 70)
print("✅ Sample Dataset Created Successfully!")
print("=" * 70)

print(f"\n📈 Dataset Summary:")
print(f"  Total papers: {summary['total_papers']:,}")
print(f"  Year range: {summary['year_range']}")
print(f"  Total citations: {summary['total_citations']:,}")
print(f"  Average citations: {summary['avg_citations']:.1f}")
print(f"  Document types: {summary['paper_types']}")

print(f"\n📁 Output directory: {OUTPUT_DIR}")
print("\n📂 Generated files:")
for file in sorted(OUTPUT_DIR.glob("*.csv")):
    size = file.stat().st_size / (1024 * 1024)
    rows = len(pd.read_csv(file))
    print(f"  - {file.name} ({size:.2f} MB, {rows:,} rows)")

print("\n" + "=" * 70)
print("Ready for LangGraph agent implementation!")
print("=" * 70)
