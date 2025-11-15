"""
Find University of Washington institution ID by:
1. Checking OpenAlex API for UW's MAG ID
2. Testing different ID formats
3. Sampling affiliations to see if we can find UW manually
"""

import requests
import pandas as pd
from pathlib import Path

print("=" * 70)
print("🔍 Finding University of Washington Institution ID")
print("=" * 70)

# Method 1: Query OpenAlex for UW
print("\n1️⃣ Querying OpenAlex API...")
url = "https://api.openalex.org/institutions"
params = {
    "search": "University of Washington Seattle",
}

response = requests.get(url, params=params)
if response.status_code == 200:
    data = response.json()
    print(f"\nFound {len(data.get('results', []))} results:")

    for inst in data.get('results', [])[:5]:
        openalex_id = inst.get('id', '')
        name = inst.get('display_name', '')
        works_count = inst.get('works_count', 0)

        # Extract numeric ID
        # OpenAlex format: https://openalex.org/I136199984
        # MAG ID is in ids.mag field
        mag_id = inst.get('ids', {}).get('mag')

        print(f"\n  📍 {name}")
        print(f"     OpenAlex ID: {openalex_id}")
        print(f"     MAG ID: {mag_id}")
        print(f"     Papers: {works_count:,}")

        if mag_id and 'Washington' in name and 'Seattle' in name:
            print(f"\n✅ Found UW Seattle MAG ID: {mag_id}")

            # Save this ID
            with open("data/uw_institution_id.txt", "w") as f:
                f.write(str(mag_id))

            print(f"   Saved to data/uw_institution_id.txt")

# Method 2: Check if there's an institutions reference file
print("\n\n2️⃣ Checking for institution reference files...")
data_dir = Path("/Users/jiachenzhong/Documents/jiachen/yifang/fulldata")
for file in data_dir.glob("*"):
    if 'institution' in file.name.lower() or 'affiliation' in file.name.lower():
        print(f"  Found: {file.name}")

# Method 3: Sample some affiliations and try to identify patterns
print("\n\n3️⃣ Sampling affiliation IDs from dataset...")
affil_file = data_dir / "SciSciNet_PaperAuthorAffiliations.tsv"

# Get a sample of unique affiliation IDs
sample_affils = pd.read_csv(
    affil_file,
    sep='\t',
    nrows=1000000,
    dtype={'AffiliationID': str}
)

unique_affils = sample_affils['AffiliationID'].dropna().unique()
print(f"  Found {len(unique_affils):,} unique affiliations in first 1M rows")
print(f"  Sample IDs: {list(unique_affils[:10])}")

print("\n" + "=" * 70)
print("Next: Use the MAG ID found above to filter UW papers")
print("=" * 70)
