# UW Papers Analysis - Backend

Multi-agent AI system for analyzing University of Washington research papers using LangGraph and Google Gemini.

## 🏗️ Architecture

This backend implements a **LangGraph multi-agent system** with three specialized agents:

1. **Query Parser Agent** - Understands user intent using Gemini 2.5 Flash
2. **Data Agent** - Fetches data from DuckDB using safe SQL templates
3. **Visualization Agent** - Generates Vega-Lite specs using Gemini 2.5 Flash

```
User Query → Query Parser → Data Agent → Visualization Agent → Vega-Lite JSON
             (LLM)          (DuckDB)      (LLM)
```

## 📊 Dataset

- **100,893 papers** from University of Washington (2000-2021, all fields)
- **504,499 citations** between papers
- **304,485 author associations**
- **6,253 patent citations**
- **311 research fields**

### Data Processing Pipeline

The data is extracted from the **SciSciNet dataset** (OpenAlex):

1. **Raw Data Source**: SciSciNet TSV files (~82GB)
   - `SciSciNet_Papers.tsv` - All papers worldwide
   - `SciSciNet_PaperAuthorAffiliations.tsv` - Author affiliations
   - `SciSciNet_PaperFields.tsv` - Research fields
   - `SciSciNet_PaperReferences.tsv` - Citations
   - `SciSciNet_Link_Patents.tsv` - Patent citations

2. **Extraction Process** (`scripts/extract_dataset3.py`):
   - Filters papers by UW affiliation (MAG ID: 201448701)
   - Filters by year range (2000-2021)
   - Includes all research fields
   - Chunks large files for memory efficiency
   - Progress tracking during extraction

3. **Processed Dataset** (`data/dataset3_llm/`):
   - `papers.csv` (36.6 MB) - Paper metadata
   - `paper_fields.csv` (20 MB) - Field associations
   - `paper_references.csv` (23.6 MB) - Citation network
   - `paper_author_affiliations.csv` (23.3 MB) - Author data
   - `paper_patents.csv` (3.8 MB) - Patent citations
   - `fields.csv` (0.01 MB) - Field definitions

4. **Database Creation** (`backend/init_db.py`):
   - Loads CSV files into DuckDB
   - Creates indexes for performance
   - Validates with test queries
   - Final database: 80 MB

## 🚀 Setup

### Prerequisites

- Python 3.8+
- Google Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file:

```bash
cp .env.example .env
```

Edit `.env` and add your Gemini API key:

```
GOOGLE_API_KEY=your_actual_api_key_here
```

### 3. Initialize Database

```bash
cd backend
python init_db.py
```

This will:
- Load all CSV files from `data/dataset3_llm/`
- Create DuckDB database (`uw_papers.db`)
- Create indexes for query performance
- Run validation tests

Expected output:
```
✅ Database initialized successfully!
   - 100,893 papers loaded
   - 504,499 citations loaded
   - 6 tables created
```

### 4. Start the API Server

```bash
python main.py
```

The server will start at:
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## 📡 API Endpoints

### `POST /chat`

Main endpoint for processing user queries.

**Request:**
```json
{
  "message": "Show me papers by field",
  "session_id": "user123"
}
```

**Response:**
```json
{
  "message": "Here's your visualization based on UW papers data:",
  "visualization": {
    "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
    "data": {"values": [...]},
    "mark": "bar",
    ...
  },
  "data_summary": {
    "rows": 15,
    "columns": ["Field_Name", "count"]
  },
  "error": null
}
```

### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "service": "UW Papers Analysis API",
  "version": "1.0.0"
}
```

### `GET /examples`

Get example queries.

## 🛠️ Technologies

- **LangGraph 0.2.0+** - Multi-agent orchestration
- **LangChain 0.3.0+** - LLM integration
- **Google Gemini 2.5 Flash** - Large Language Model
- **DuckDB 0.9.0+** - Analytical database
- **FastAPI 0.104.0+** - Web framework
- **Pandas 2.0.0+** - Data processing

## 📁 Project Structure

```
project2-backend/
├── backend/
│   ├── agents.py           # LangGraph multi-agent system (611 lines)
│   ├── main.py             # FastAPI server (200 lines)
│   ├── init_db.py          # Database initialization (100 lines)
│   └── uw_papers.db        # DuckDB database (generated, 80MB)
├── data/
│   └── dataset3_llm/       # Processed dataset
│       ├── papers.csv
│       ├── paper_fields.csv
│       ├── paper_references.csv
│       ├── paper_author_affiliations.csv
│       ├── paper_patents.csv
│       └── fields.csv
├── scripts/
│   ├── extract_dataset3.py      # Main data extraction script
│   ├── extract_uw_data.py       # Alternative extraction (OpenAlex API)
│   ├── find_uw_id.py            # Find UW institution ID
│   └── create_sample_data.py    # Sample data generator
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 🔄 Data Re-extraction (Optional)

If you need to regenerate the dataset from raw SciSciNet files:

```bash
python scripts/extract_dataset3.py
```

**Requirements:**
- SciSciNet dataset (~82GB) in `/fulldata/` directory
- ~10GB free disk space
- Processing time: 1-2 hours

The script will:
1. Filter 100,893 UW papers from millions of papers
2. Extract associated citations, authors, and patents
3. Save to `data/dataset3_llm/`

## 🧪 Testing

### Test the multi-agent system directly:

```bash
cd backend
python agents.py
```

### Test the API with curl:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Show me papers by field"}'
```

## 🔐 Security Notes

- The API uses template-based SQL to prevent injection attacks
- CORS is enabled for all origins in development
- For production: Update CORS settings in `main.py` to restrict origins
- Never commit `.env` file to git

## 🐛 Troubleshooting

### Database not found
```bash
cd backend
python init_db.py
```

### API key errors
- Check `.env` file exists and contains valid key
- Verify key at https://makersuite.google.com/app/apikey

### Port already in use
```bash
# Change port in main.py:
uvicorn.run("main:api", port=8001)
```

## 📝 Example Queries

The system supports various query types:

- **Count by field**: "Show me papers by field"
- **Count by year**: "Show me papers by year"
- **Top cited**: "What are the top cited papers?"
- **Count by type**: "Show me papers by document type"
- **Filtered queries**: "Show me computer science papers from 2015 to 2020"

## 👥 Authors

Academic project for University of Washington

## 📄 License

Educational use only.