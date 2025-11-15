"""
Initialize DuckDB database with UW papers data.
Run this once to set up the database.
"""

import duckdb
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "dataset3_llm"
DB_PATH = BASE_DIR / "backend" / "uw_papers.db"

print("=" * 70)
print("🦆 Initializing DuckDB Database")
print("=" * 70)

# Create database connection
conn = duckdb.connect(str(DB_PATH))

# Load CSV files into DuckDB tables
print("\n📥 Loading papers...")
conn.execute(f"""
    CREATE OR REPLACE TABLE papers AS
    SELECT * FROM read_csv_auto('{DATA_DIR}/papers.csv')
""")
paper_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
print(f"✅ Loaded {paper_count:,} papers")

print("\n📥 Loading fields...")
conn.execute(f"""
    CREATE OR REPLACE TABLE fields AS
    SELECT * FROM read_csv_auto('{DATA_DIR}/fields.csv')
""")
field_count = conn.execute("SELECT COUNT(*) FROM fields").fetchone()[0]
print(f"✅ Loaded {field_count:,} fields")

print("\n📥 Loading paper_fields...")
conn.execute(f"""
    CREATE OR REPLACE TABLE paper_fields AS
    SELECT * FROM read_csv_auto('{DATA_DIR}/paper_fields.csv')
""")
pf_count = conn.execute("SELECT COUNT(*) FROM paper_fields").fetchone()[0]
print(f"✅ Loaded {pf_count:,} paper-field associations")

print("\n📥 Loading paper_references...")
conn.execute(f"""
    CREATE OR REPLACE TABLE paper_references AS
    SELECT * FROM read_csv_auto('{DATA_DIR}/paper_references.csv')
""")
ref_count = conn.execute("SELECT COUNT(*) FROM paper_references").fetchone()[0]
print(f"✅ Loaded {ref_count:,} citations")

print("\n📥 Loading paper_author_affiliations...")
conn.execute(f"""
    CREATE OR REPLACE TABLE paper_authors AS
    SELECT * FROM read_csv_auto('{DATA_DIR}/paper_author_affiliations.csv')
""")
auth_count = conn.execute("SELECT COUNT(*) FROM paper_authors").fetchone()[0]
print(f"✅ Loaded {auth_count:,} author associations")

print("\n📥 Loading paper_patents...")
conn.execute(f"""
    CREATE OR REPLACE TABLE paper_patents AS
    SELECT * FROM read_csv_auto('{DATA_DIR}/paper_patents.csv')
""")
pat_count = conn.execute("SELECT COUNT(*) FROM paper_patents").fetchone()[0]
print(f"✅ Loaded {pat_count:,} patent citations")

# Create indexes for better performance
print("\n🔧 Creating indexes...")
conn.execute("CREATE INDEX IF NOT EXISTS idx_papers_year ON papers(Year)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_pf_paper ON paper_fields(PaperID)")
conn.execute("CREATE INDEX IF NOT EXISTS idx_pf_field ON paper_fields(FieldID)")
print("✅ Indexes created")

# Test query
print("\n✅ Testing database...")
result = conn.execute("""
    SELECT
        f.Field_Name,
        COUNT(DISTINCT pf.PaperID) as paper_count
    FROM paper_fields pf
    JOIN fields f ON pf.FieldID = f.FieldID
    WHERE f.Field_Type = 'Top'
    GROUP BY f.Field_Name
    ORDER BY paper_count DESC
    LIMIT 5
""").df()

print("\n📊 Top 5 fields:")
print(result.to_string(index=False))

conn.close()

print("\n" + "=" * 70)
print("✅ Database initialized successfully!")
print(f"📁 Location: {DB_PATH}")
print("=" * 70)
