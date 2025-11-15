"""
FastAPI Backend for UW Papers Analysis Chatbot

Endpoints:
- GET  / : Root endpoint
- POST /chat : Main chat endpoint
- GET  /health : Health check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# Import LangGraph app
from agents import app as langgraph_app

# Initialize FastAPI
api = FastAPI(
    title="UW Papers Analysis API",
    description="Multi-agent LLM system for analyzing UW research papers",
    version="1.0.0"
)

# Enable CORS (allow all origins for development)
# In production, replace "*" with specific frontend domain
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to ["http://localhost:3000"] or your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# MODELS
# =============================================================================

class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    message: str
    session_id: str = "default"

    class Config:
        json_schema_extra = {
            "example": {
                "message": "Show me the number of papers by field",
                "session_id": "user123"
            }
        }

class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    message: str
    visualization: Optional[dict] = None
    data_summary: Optional[dict] = None
    error: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "message": "Here's your visualization:",
                "visualization": {"$schema": "...", "data": []},
                "data_summary": {"rows": 15, "columns": ["Field_Name", "count"]},
                "error": None
            }
        }

# =============================================================================
# ENDPOINTS
# =============================================================================

@api.get("/")
async def root():
    """Root endpoint - API information"""
    return {
        "service": "UW Papers Analysis API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "chat": "/chat",
            "examples": "/examples"
        },
        "description": "Multi-agent LLM system for analyzing UW research papers"
    }

@api.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "UW Papers Analysis API",
        "version": "1.0.0"
    }

@api.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint - processes user queries using LangGraph multi-agent system

    The workflow:
    1. Query Parser Agent - understands user intent
    2. Data Agent - fetches data from DuckDB
    3. Visualization Agent - generates Vega-Lite spec
    """
    try:
        print(f"\n{'='*70}")
        print(f"📥 Received query: {request.message}")
        print(f"   Session: {request.session_id}")
        print('='*70)

        # Invoke LangGraph workflow
        result = langgraph_app.invoke({
            "user_query": request.message,
            "parsed_intent": None,
            "sql_query": None,
            "data_result": None,
            "vega_spec": None,
            "error": None
        })

        # Check for errors
        if result.get("error"):
            print(f"❌ Error: {result['error']}")
            return ChatResponse(
                message="Sorry, I encountered an error processing your request.",
                visualization=None,
                data_summary=None,
                error=result["error"]
            )

        # Success - return visualization
        print(f"✅ Query processed successfully")
        print(f"   Data rows: {result['data_result']['summary']['rows']}")
        print(f"   Visualization: {result['vega_spec'].get('mark', 'unknown')}")

        return ChatResponse(
            message="Here's your visualization based on UW papers data:",
            visualization=result.get("vega_spec"),
            data_summary=result["data_result"]["summary"],
            error=None
        )

    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@api.get("/examples")
async def get_examples():
    """Return example queries users can try"""
    return {
        "examples": [
            {
                "query": "Show me the number of papers by field",
                "description": "Bar chart showing paper count by research field"
            },
            {
                "query": "Show me papers by year",
                "description": "Line chart showing publication trends over time"
            },
            {
                "query": "What are the top cited papers?",
                "description": "Top 15 most cited papers"
            },
            {
                "query": "Show me papers by document type",
                "description": "Distribution of papers by type (Journal, Conference, etc.)"
            }
        ]
    }

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import uvicorn

    print("=" * 70)
    print("🚀 Starting UW Papers Analysis API")
    print("=" * 70)
    print("\n📡 Server will be available at:")
    print("   - API: http://localhost:8000")
    print("   - Docs: http://localhost:8000/docs")
    print("   - Health: http://localhost:8000/health")
    print("\n💡 Try these example queries:")
    print("   - Show me the number of papers by field")
    print("   - Show me papers by year")
    print("   - What are the top cited papers?")
    print("\n" + "=" * 70)

    uvicorn.run(
        "main:api",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )