"""
LangGraph Multi-Agent System for UW Papers Analysis

Three agents:
1. Query Parser Agent - Understands user intent
2. Data Agent - Fetches data from DuckDB
3. Visualization Agent - Generates Vega-Lite specs
"""

import os
import json
import duckdb
from pathlib import Path
from typing import TypedDict, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database path
DB_PATH = Path(__file__).parent / "uw_papers.db"

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_"
                             "API_KEY"),
    temperature=0
)

# =============================================================================
# STATE DEFINITION
# =============================================================================

class AgentState(TypedDict):
    """Shared state across all agents"""
    user_query: str
    parsed_intent: Optional[dict]
    sql_query: Optional[str]
    data_result: Optional[dict]  # {data: [...], summary: {...}}
    vega_spec: Optional[dict]
    error: Optional[str]

# =============================================================================
# AGENT 1: QUERY PARSER
# =============================================================================

def query_parser_agent(state: AgentState) -> AgentState:
    """
    Parse user query and extract intent.
    Uses Gemini to understand what the user wants.
    """
    print("🔍 [Query Parser] Analyzing user query...")

    user_query = state["user_query"]

    prompt = f"""You are a query understanding agent for scientific publication data analysis.

Available data:
- Papers: PaperID, Year, DocType, Citation_Count, Team_Size, etc.
- Fields: FieldID, Field_Name, Field_Type (Top/Sub)
- Paper-Field associations
- Citations (paper references)
- Patents linked to papers
- Authors and affiliations

Common query types:
1. "Show me papers by field" → count_by_field
2. "Show me papers by year" / "papers from X to Y" → count_by_year
3. "What are the top cited papers?" → top_cited
4. "Show patent distribution" → patent_count
5. "Papers by document type" → count_by_doctype
6. "Average citations" / "total citations" → aggregate

User query: "{user_query}"

CRITICAL RULES for query_type selection:
- If query asks for "average", "mean", "total", "sum" → query_type: "aggregate", metric: "average"/"sum"
- If query mentions YEAR RANGE (from X to Y, between X-Y, 2003-2013) BUT has average/mean/sum → query_type: "aggregate"
- If query says "by year" or "over time" WITHOUT average/sum → query_type: "count_by_year"
- If query only mentions a field without "by field" → query_type: "count_by_year" with field filter
- "average citation by year" → query_type: "aggregate", metric: "average", dimension: "year"
- "papers in computer science from 2003-2013" → query_type: "count_by_year", field_name filter

Extract the following information:
- query_type: "count_by_field", "count_by_year", "top_cited", "patent_count", "count_by_doctype", "aggregate"
- dimension: field, year, citation, doctype, or null
- metric: count, sum, average, mean (mean=average)
- viz_type: bar, line, scatter, histogram
- limit: number of results to return (default 15)
- filters: object with optional fields:
  - field_name: specific field to filter (e.g., "Computer Science", "Medicine")
  - year_start: start year for range (e.g., 2015)
  - year_end: end year for range (e.g., 2020)
  - doctype: document type filter

Examples:
- "papers in computer science from 2003-2013" → query_type: "count_by_year", field_name: "Computer Science", year_start: 2003, year_end: 2013
- "papers by year in computer science from 2015-2020" → query_type: "count_by_year", field_name: "Computer Science", year_start: 2015, year_end: 2020
- "show me medicine papers" → query_type: "count_by_field", field_name: "Medicine"
- "papers by field" → query_type: "count_by_field"

Respond with ONLY valid JSON, no explanation:
{{
    "query_type": "...",
    "dimension": "...",
    "metric": "...",
    "viz_type": "...",
    "limit": 15,
    "filters": {{
        "field_name": null,
        "year_start": null,
        "year_end": null,
        "doctype": null
    }}
}}"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])

        # Parse JSON response
        content = response.content.strip()
        if content.startswith("```json"):
            content = content.split("```json")[1].split("```")[0].strip()
        elif content.startswith("```"):
            content = content.split("```")[1].split("```")[0].strip()

        parsed = json.loads(content)
        state["parsed_intent"] = parsed

        print(f"✅ [Query Parser] Intent: {parsed['query_type']}, Viz: {parsed['viz_type']}")
        return state

    except Exception as e:
        print(f"❌ [Query Parser] Error: {e}")
        state["error"] = f"Failed to parse query: {str(e)}"
        return state

# =============================================================================
# AGENT 2: DATA AGENT
# =============================================================================

def data_agent(state: AgentState) -> AgentState:
    """
    Fetch data from DuckDB based on parsed intent.
    Uses template SQL queries for safety and speed.
    """
    print("📊 [Data Agent] Fetching data...")

    if state.get("error"):
        return state

    intent = state["parsed_intent"]
    query_type = intent.get("query_type")
    limit = intent.get("limit", 15)
    filters = intent.get("filters", {})

    try:
        conn = duckdb.connect(str(DB_PATH), read_only=True)

        # Extract filter conditions
        field_name = filters.get("field_name")
        year_start = filters.get("year_start") or 2000
        year_end = filters.get("year_end") or 2021
        doctype = filters.get("doctype")

        print(f"   Filters: field={field_name}, years={year_start}-{year_end}, doctype={doctype}")

        # SQL templates based on query type
        if query_type == "count_by_field":
            where_clauses = ["f.Field_Type = 'Top'"]

            if year_start and year_end:
                where_clauses.append(f"p.Year >= {year_start} AND p.Year <= {year_end}")

            if field_name:
                where_clauses.append(f"LOWER(f.Field_Name) LIKE LOWER('%{field_name}%')")

            sql = f"""
            SELECT
                f.Field_Name,
                COUNT(DISTINCT pf.PaperID) as count
            FROM paper_fields pf
            JOIN fields f ON pf.FieldID = f.FieldID
            JOIN papers p ON pf.PaperID = p.PaperID
            WHERE {' AND '.join(where_clauses)}
            GROUP BY f.Field_Name
            ORDER BY count DESC
            LIMIT {limit}
            """

        elif query_type == "count_by_year":
            # Build WHERE clause with filters
            where_clauses = [
                "p.Year IS NOT NULL",
                f"p.Year >= {year_start}",
                f"p.Year <= {year_end}"
            ]

            # Add field filter if specified
            if field_name:
                sql = f"""
                SELECT
                    CAST(p.Year AS INTEGER) as Year,
                    COUNT(DISTINCT p.PaperID) as count
                FROM papers p
                JOIN paper_fields pf ON p.PaperID = pf.PaperID
                JOIN fields f ON pf.FieldID = f.FieldID
                WHERE {' AND '.join(where_clauses)}
                    AND LOWER(f.Field_Name) LIKE LOWER('%{field_name}%')
                GROUP BY p.Year
                ORDER BY p.Year
                """
            else:
                sql = f"""
                SELECT
                    CAST(Year AS INTEGER) as Year,
                    COUNT(*) as count
                FROM papers p
                WHERE {' AND '.join(where_clauses)}
                GROUP BY Year
                ORDER BY Year
                """

        elif query_type == "top_cited":
            where_clauses = ["Citation_Count IS NOT NULL"]

            if year_start and year_end:
                where_clauses.append(f"Year >= {year_start} AND Year <= {year_end}")

            if field_name:
                sql = f"""
                SELECT
                    p.PaperID,
                    p.Year,
                    p.DocType,
                    p.Citation_Count as citations
                FROM papers p
                JOIN paper_fields pf ON p.PaperID = pf.PaperID
                JOIN fields f ON pf.FieldID = f.FieldID
                WHERE {' AND '.join(where_clauses)}
                    AND LOWER(f.Field_Name) LIKE LOWER('%{field_name}%')
                ORDER BY p.Citation_Count DESC
                LIMIT {limit}
                """
            else:
                sql = f"""
                SELECT
                    PaperID,
                    Year,
                    DocType,
                    Citation_Count as citations
                FROM papers
                WHERE {' AND '.join(where_clauses)}
                ORDER BY Citation_Count DESC
                LIMIT {limit}
                """

        elif query_type == "patent_count":
            sql = f"""
            SELECT
                COUNT(DISTINCT PatentID) as patent_count,
                COUNT(DISTINCT PaperID) as paper_count
            FROM paper_patents
            """

        elif query_type == "aggregate":
            # Aggregation queries (average, sum, etc.)
            metric = intent.get("metric", "average")
            dimension = intent.get("dimension", "year")

            if metric in ["average", "mean"]:
                agg_func = "AVG"
                agg_field = "Citation_Count"
            elif metric == "sum":
                agg_func = "SUM"
                agg_field = "Citation_Count"
            else:
                agg_func = "AVG"
                agg_field = "Citation_Count"

            where_clauses = [f"{agg_field} IS NOT NULL"]

            if year_start and year_end:
                where_clauses.append(f"p.Year >= {year_start} AND p.Year <= {year_end}")

            if dimension == "year":
                if field_name:
                    sql = f"""
                    SELECT
                        CAST(p.Year AS INTEGER) as Year,
                        {agg_func}(p.{agg_field}) as value
                    FROM papers p
                    JOIN paper_fields pf ON p.PaperID = pf.PaperID
                    JOIN fields f ON pf.FieldID = f.FieldID
                    WHERE {' AND '.join(where_clauses)}
                        AND LOWER(f.Field_Name) LIKE LOWER('%{field_name}%')
                    GROUP BY p.Year
                    ORDER BY p.Year
                    """
                else:
                    sql = f"""
                    SELECT
                        CAST(Year AS INTEGER) as Year,
                        {agg_func}({agg_field}) as value
                    FROM papers p
                    WHERE {' AND '.join(where_clauses)}
                    GROUP BY Year
                    ORDER BY Year
                    """
            else:
                # Aggregate by field
                sql = f"""
                SELECT
                    f.Field_Name,
                    {agg_func}(p.{agg_field}) as value
                FROM papers p
                JOIN paper_fields pf ON p.PaperID = pf.PaperID
                JOIN fields f ON pf.FieldID = f.FieldID
                WHERE {' AND '.join(where_clauses)}
                    AND f.Field_Type = 'Top'
                GROUP BY f.Field_Name
                ORDER BY value DESC
                LIMIT {limit}
                """

        elif query_type == "count_by_doctype":
            where_clauses = ["DocType IS NOT NULL"]

            if year_start and year_end:
                where_clauses.append(f"Year >= {year_start} AND Year <= {year_end}")

            if field_name:
                sql = f"""
                SELECT
                    p.DocType,
                    COUNT(DISTINCT p.PaperID) as count
                FROM papers p
                JOIN paper_fields pf ON p.PaperID = pf.PaperID
                JOIN fields f ON pf.FieldID = f.FieldID
                WHERE {' AND '.join(where_clauses)}
                    AND LOWER(f.Field_Name) LIKE LOWER('%{field_name}%')
                GROUP BY p.DocType
                ORDER BY count DESC
                LIMIT {limit}
                """
            else:
                sql = f"""
                SELECT
                    DocType,
                    COUNT(*) as count
                FROM papers
                WHERE {' AND '.join(where_clauses)}
                GROUP BY DocType
                ORDER BY count DESC
                LIMIT {limit}
                """

        else:
            # Default: papers by field
            where_clauses = ["f.Field_Type = 'Top'"]

            if year_start and year_end:
                where_clauses.append(f"p.Year >= {year_start} AND p.Year <= {year_end}")

            sql = f"""
            SELECT
                f.Field_Name,
                COUNT(DISTINCT pf.PaperID) as count
            FROM paper_fields pf
            JOIN fields f ON pf.FieldID = f.FieldID
            JOIN papers p ON pf.PaperID = p.PaperID
            WHERE {' AND '.join(where_clauses)}
            GROUP BY f.Field_Name
            ORDER BY count DESC
            LIMIT {limit}
            """

        # Execute query
        result_df = conn.execute(sql).df()
        conn.close()

        # Convert to dict format
        data = result_df.to_dict('records')

        state["sql_query"] = sql
        state["data_result"] = {
            "data": data,
            "summary": {
                "rows": len(data),
                "columns": list(result_df.columns)
            }
        }

        print(f"✅ [Data Agent] Retrieved {len(data)} rows")
        return state

    except Exception as e:
        print(f"❌ [Data Agent] Error: {e}")
        state["error"] = f"Database query failed: {str(e)}"
        return state

# =============================================================================
# AGENT 3: VISUALIZATION AGENT
# =============================================================================

def visualization_agent(state: AgentState) -> AgentState:
    """
    Generate Vega-Lite visualization spec.
    Uses Gemini to create interactive charts.
    """
    print("🎨 [Visualization Agent] Creating visualization...")

    if state.get("error"):
        return state

    data_result = state["data_result"]
    intent = state["parsed_intent"]
    data = data_result["data"]

    if not data:
        state["error"] = "No data to visualize"
        return state

    # Prepare data preview
    data_preview = json.dumps(data[:5], indent=2)

    # Extract filter info for title
    filters = intent.get('filters', {})
    field_filter = filters.get('field_name')
    year_start = filters.get('year_start')
    year_end = filters.get('year_end')
    metric = intent.get('metric', 'count')
    query_type = intent.get('query_type')

    # Build metric prefix for title
    metric_prefix = "Papers"
    if metric in ["average", "mean"]:
        metric_prefix = "Average Citations"
    elif metric == "sum":
        metric_prefix = "Total Citations"

    filter_info = ""
    if field_filter:
        filter_info += f" in {field_filter}"
    if year_start and year_end:
        filter_info += f" ({year_start}-{year_end})"
    elif year_start:
        filter_info += f" (from {year_start})"
    elif year_end:
        filter_info += f" (until {year_end})"

    prompt = f"""You are a Vega-Lite visualization expert.

Create a Vega-Lite v5 specification for this data.

Data preview (first 5 rows):
{data_preview}

Query type: {query_type}
Metric: {metric}
Visualization type: {intent.get('viz_type')}
Total rows: {len(data)}
Filters applied: {filter_info if filter_info else 'None'}

Requirements:
1. Use the EXACT field names from the data
2. Add interactive tooltips for all fields
3. Sort data appropriately (descending for counts, ascending for years)
4. Use professional colors (blues/greens scheme)
5. TITLE MUST be: "{metric_prefix} by Year{filter_info}" for year charts, "{metric_prefix} by Field{filter_info}" for field charts
6. Set appropriate width (600) and height (400)
7. For bar charts, make bars horizontal if >10 items
8. Embed the data directly in the spec using "values"

CRITICAL for YEAR-based line charts:
- Year field should use type "quantitative" NOT temporal
- X-axis format should be "d" (no decimals) to show clean year numbers like 2015, 2016
- MUST add a text layer to show count values on each point
- Use layered specification with line + point + text

REQUIRED format for year-based line chart:
{{
  "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
  "width": 600,
  "height": 400,
  "title": "{metric_prefix} by Year{filter_info}",
  "layer": [
    {{
      "mark": {{"type": "line", "point": {{"filled": true, "size": 100}}, "color": "#4682B4", "strokeWidth": 3}},
      "encoding": {{
        "x": {{
          "field": "Year",
          "type": "quantitative",
          "axis": {{"format": "d", "title": "Year", "tickMinStep": 1}}
        }},
        "y": {{
          "field": "count",
          "type": "quantitative",
          "title": "Number of Papers"
        }},
        "tooltip": [
          {{"field": "Year", "type": "quantitative", "format": "d", "title": "Year"}},
          {{"field": "count", "type": "quantitative", "title": "Papers"}}
        ]
      }}
    }},
    {{
      "mark": {{"type": "text", "align": "center", "baseline": "bottom", "dy": -10, "fontSize": 12}},
      "encoding": {{
        "x": {{"field": "Year", "type": "quantitative"}},
        "y": {{"field": "count", "type": "quantitative"}},
        "text": {{"field": "count", "type": "quantitative"}}
      }}
    }}
  ]
}}

Respond with ONLY valid Vega-Lite JSON v5, no explanation or markdown:"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])

        # Parse JSON response
        content = response.content.strip()
        if content.startswith("```json"):
            content = content.split("```json")[1].split("```")[0].strip()
        elif content.startswith("```"):
            content = content.split("```")[1].split("```")[0].strip()

        vega_spec = json.loads(content)

        # Ensure data is embedded
        vega_spec["data"] = {"values": data}

        state["vega_spec"] = vega_spec

        print(f"✅ [Visualization Agent] Generated {vega_spec.get('mark', 'chart')}")
        return state

    except Exception as e:
        print(f"❌ [Visualization Agent] Error: {e}")
        state["error"] = f"Visualization generation failed: {str(e)}"
        return state

# =============================================================================
# LANGGRAPH WORKFLOW
# =============================================================================

def create_workflow():
    """Create and compile the LangGraph workflow."""

    # Create graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("parse_query", query_parser_agent)
    workflow.add_node("fetch_data", data_agent)
    workflow.add_node("create_viz", visualization_agent)

    # Define edges
    workflow.set_entry_point("parse_query")
    workflow.add_edge("parse_query", "fetch_data")
    workflow.add_edge("fetch_data", "create_viz")
    workflow.add_edge("create_viz", END)

    # Compile
    return workflow.compile()

# Create the app
app = create_workflow()

# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🤖 Testing LangGraph Multi-Agent System")
    print("=" * 70)

    test_queries = [
        "Show me the number of papers by field",
        "Show me papers by year",
        "What are the top cited papers?"
    ]

    for query in test_queries:
        print(f"\n{'='*70}")
        print(f"Query: {query}")
        print('='*70)

        result = app.invoke({
            "user_query": query,
            "parsed_intent": None,
            "sql_query": None,
            "data_result": None,
            "vega_spec": None,
            "error": None
        })

        if result.get("error"):
            print(f"\n❌ Error: {result['error']}")
        else:
            print(f"\n✅ Success!")
            print(f"Data rows: {result['data_result']['summary']['rows']}")
            print(f"Visualization: {result['vega_spec'].get('mark', 'unknown')}")
