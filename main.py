import asyncio
import os
import uuid
import logging
from datetime import datetime
from typing import List, Optional
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.utils.config import config

# Validate configuration on startup
try:
    config.validate()
except Exception as e:
    logging.error(f"Configuration error: {e}")

from src.agent.graph import get_graph
from langchain_core.messages import HumanMessage
from src.rag.vectorstore import get_vectorstore, add_documents_to_collection

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Research Agent API")

# CORS middleware - configure explicit origins via ALLOWED_ORIGINS env var in production
_raw_origins = os.environ.get("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
async def health_check():
    """Health check endpoint for load balancers and Render."""
    return {"status": "ok"}

# Serve the Next.js static export (or fallback to landing_page)
_frontend_dir = "frontend_next/out" if os.path.isdir("frontend_next/out") else "landing_page"
if os.path.isdir(f"{_frontend_dir}/_next"):
    app.mount("/_next", StaticFiles(directory=f"{_frontend_dir}/_next"), name="next_static")
if os.path.isdir(f"{_frontend_dir}/images"):
    app.mount("/images", StaticFiles(directory=f"{_frontend_dir}/images"), name="frontend_images")
_assets_dir = f"{_frontend_dir}/assets" if os.path.isdir(f"{_frontend_dir}/assets") else _frontend_dir
app.mount("/assets", StaticFiles(directory=_assets_dir), name="assets")

@app.get("/")
async def serve_frontend():
    """Serves the Next.js Research AI UI."""
    return FileResponse(f"{_frontend_dir}/index.html")

@app.get("/style.css")
async def serve_css():
    return FileResponse("landing_page/style.css")

@app.get("/script.js")
async def serve_js():
    return FileResponse("landing_page/script.js")


# Data models
class ChatRequest(BaseModel):
    query: str
    thread_id: Optional[str] = None

class ChatResponse(BaseModel):
    report: str
    route: str
    sources: List[str]
    thread_id: str
    graph_data: Optional[dict] = None
    metrics: Optional[List[str]] = None
    charts: Optional[List[dict]] = None

class AnalyticsRequest(BaseModel):
    query: str
    report: str
    sources: List[str] = []
    page: Optional[int] = 1
    metrics: Optional[List[str]] = None
    charts: Optional[List[dict]] = None
    graph_data: Optional[dict] = None
    focus: Optional[str] = None

class AnalyticsResponse(BaseModel):
    metrics: List[str]
    charts: List[dict]
    graph_data: Optional[dict] = None
    page: int = 1
    has_more: bool = False

class ExportRequest(BaseModel):
    markdown_content: str


# Global state for simplicity (in a real app, use a DB/tenant-scoped store per session)
GLOBAL_CHROMA_CLIENT = None
GLOBAL_CHROMA_COLLECTION = None
HAS_DOCUMENTS = False
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per file


def _ensure_vectorstore():
    """Lazily initialize ChromaDB and sync HAS_DOCUMENTS with persisted chunks."""
    global GLOBAL_CHROMA_CLIENT, GLOBAL_CHROMA_COLLECTION, HAS_DOCUMENTS
    if GLOBAL_CHROMA_CLIENT is None:
        client, collection = get_vectorstore(persist=True)
        GLOBAL_CHROMA_CLIENT = client
        GLOBAL_CHROMA_COLLECTION = collection
        try:
            HAS_DOCUMENTS = collection.count() > 0
        except Exception:
            HAS_DOCUMENTS = False
    return GLOBAL_CHROMA_COLLECTION


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """Handles chat queries via LangGraph."""
    thread_id = req.thread_id or str(uuid.uuid4())
    collection = _ensure_vectorstore()

    # Get graph bound to current collection
    graph = get_graph(collection=collection if HAS_DOCUMENTS else None)

    agent_input = {
        "messages": [HumanMessage(content=req.query)],
        "research_query": req.query,
        "has_documents": HAS_DOCUMENTS,
        "sources": [],
        "web_results": None,
        "rag_results": None,
        "error": None,
    }

    graph_config = {"configurable": {"thread_id": thread_id}}

    final_state = None
    try:
        final_state = await asyncio.to_thread(graph.invoke, agent_input, graph_config)
    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred while processing the research query.")

    if not final_state:
        raise HTTPException(status_code=500, detail="Graph execution failed.")

    return ChatResponse(
        report=final_state.get("final_report", "No report generated."),
        route=final_state.get("route_decision", "unknown"),
        sources=final_state.get("sources", []),
        thread_id=thread_id,
        graph_data=final_state.get("graph_data", None),
        metrics=final_state.get("metrics", []),
        charts=final_state.get("charts", [])
    )


@app.post("/api/analytics", response_model=AnalyticsResponse)
async def analytics_endpoint(req: AnalyticsRequest):
    """Second-query endpoint: generates analytics dashboard from a completed research report."""
    from src.agent.nodes import generate_analytics_report
    try:
        result = await asyncio.to_thread(
            generate_analytics_report, req.query, req.report, req.sources, focus=req.focus
        )
        metrics = result.get("metrics", [])
        charts = result.get("charts", [])
        return AnalyticsResponse(
            metrics=metrics,
            charts=charts,
            graph_data=result.get("graph_data"),
            page=1,
            has_more=bool(metrics or charts),
        )
    except Exception as e:
        logger.error(f"Analytics generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Analytics generation failed.")


# ============================================================
# DOCX Download Endpoints
# ============================================================

class DownloadRequest(BaseModel):
    query: str
    report: str
    metrics: Optional[List[str]] = []
    charts: Optional[List[dict]] = []
    graph_data: Optional[dict] = None
    sources: Optional[List] = []


def _send_docx(doc, filename: str):
    if doc is None:
        raise HTTPException(status_code=500, detail="python-docx is not installed.")
    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/download/report")
async def download_report(req: DownloadRequest):
    """Download the research report as a Word document with sources/citations."""
    from src.agent.nodes import _build_docx_report
    doc = _build_docx_report(req.query, req.report, req.sources)
    if doc is None:
        raise HTTPException(status_code=500, detail="python-docx is not installed.")
    fname = f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    return _send_docx(doc, fname)


@app.post("/api/download/analytics")
async def download_analytics(req: DownloadRequest):
    """Download the analytics dashboard as a Word document."""
    from src.agent.nodes import _build_docx_analytics
    doc = _build_docx_analytics(req.query, req.metrics or [], req.charts or [])
    if doc is None:
        raise HTTPException(status_code=500, detail="python-docx is not installed.")
    fname = f"analytics_dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    return _send_docx(doc, fname)


@app.post("/api/download/graph")
async def download_graph(req: DownloadRequest):
    """Download the knowledge graph as a Word document."""
    from src.agent.nodes import _build_docx_graph
    doc = _build_docx_graph(req.query, req.graph_data or {})
    if doc is None:
        raise HTTPException(status_code=500, detail="python-docx is not installed.")
    fname = f"knowledge_graph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    return _send_docx(doc, fname)


@app.post("/api/download/combined")
async def download_combined(req: DownloadRequest):
    """Download a single combined Word document with everything: report + analytics + knowledge graph + citations."""
    from src.agent.nodes import build_combined_docx
    doc = build_combined_docx(
        query=req.query,
        report=req.report,
        metrics=req.metrics or [],
        charts=req.charts or [],
        graph_data=req.graph_data or {},
        sources=req.sources or [],
    )
    if doc is None:
        raise HTTPException(status_code=500, detail="python-docx is not installed.")
    fname = f"complete_research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    return _send_docx(doc, fname)


@app.post("/api/analytics/refresh")
async def refresh_analytics(req: AnalyticsRequest):
    """Re-generate analytics with a different lens (more charts / different cut of the data).
    Caller can supply a 'focus' parameter to drive which metrics are emphasised."""
    from src.agent.nodes import generate_analytics_report
    try:
        result = await asyncio.to_thread(
            generate_analytics_report, req.query, req.report, req.sources, focus=req.focus
        )
        return AnalyticsResponse(
            metrics=result.get("metrics", []),
            charts=result.get("charts", []),
            graph_data=result.get("graph_data"),
            page=1,
            has_more=False,
        )
    except Exception as e:
        logger.error(f"Analytics refresh failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Analytics refresh failed.")


@app.post("/api/analytics/more")
async def analytics_more(req: AnalyticsRequest):
    """Generate additional charts and graph nodes from data we haven't surfaced yet.
    Returns a new page of charts/metrics so the user can page through without losing earlier ones."""
    from src.agent.nodes import generate_analytics_report

    current_page = req.page or 1
    try:
        result = await asyncio.to_thread(
            generate_analytics_report,
            req.query,
            req.report,
            req.sources,
            is_more=True,
            existing_metrics=req.metrics,
            existing_charts=req.charts,
            focus=req.focus,
        )
    except Exception as e:
        logger.error(f"Load more analytics failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to load additional analytics.")

    new_metrics = result.get("metrics", [])
    new_charts = result.get("charts", [])
    next_page = current_page + 1
    has_more = bool(new_charts or new_metrics) and next_page < 4

    return AnalyticsResponse(
        metrics=new_metrics,
        charts=new_charts,
        graph_data=result.get("graph_data"),
        page=next_page,
        has_more=has_more,
    )


@app.post("/api/upload")
async def upload_document(files: List[UploadFile] = File(...)):
    """Handles document uploads and indexes them in ChromaDB."""
    global HAS_DOCUMENTS

    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    collection = _ensure_vectorstore()

    file_data = []
    allowed_extensions = ('.pdf', '.docx', '.xlsx', '.pptx', '.txt', '.md', '.csv')
    for f in files:
        safe_name = os.path.basename(f.filename or "uploaded_file")
        if not safe_name.lower().endswith(allowed_extensions):
            raise HTTPException(status_code=400, detail=f"File {safe_name} format is not supported.")
        contents = await f.read()
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"File {safe_name} exceeds the 25 MB limit.")
        file_data.append((contents, safe_name))

    try:
        chunks = await asyncio.to_thread(add_documents_to_collection, file_data, collection)
        HAS_DOCUMENTS = chunks > 0 or collection.count() > 0
        return {"message": f"Successfully indexed {len(files)} files into {chunks} chunks."}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Document processing failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Document processing failed.")

@app.delete("/api/upload")
async def clear_documents():
    """Clears all uploaded documents from the current session."""
    global GLOBAL_CHROMA_CLIENT, GLOBAL_CHROMA_COLLECTION, HAS_DOCUMENTS
    try:
        if GLOBAL_CHROMA_CLIENT is not None and GLOBAL_CHROMA_COLLECTION is not None:
            GLOBAL_CHROMA_CLIENT.delete_collection(name=GLOBAL_CHROMA_COLLECTION.name)
            client, collection = get_vectorstore(persist=True)
            GLOBAL_CHROMA_CLIENT = client
            GLOBAL_CHROMA_COLLECTION = collection
        HAS_DOCUMENTS = False
        return {"message": "Documents cleared successfully."}
    except Exception as e:
        logger.error(f"Failed to clear documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/export/docx")
async def export_docx(req: ExportRequest):
    """Converts markdown report to a downloadable MS Word document."""
    try:
        import docx
        from docx.shared import Pt, Inches
        import io
        
        doc = docx.Document()
        
        # Add a title
        doc.add_heading('Research Report', 0)
        
        lines = req.markdown_content.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            if line.startswith('### '):
                doc.add_heading(line[4:].strip(), level=3)
            elif line.startswith('## '):
                doc.add_heading(line[3:].strip(), level=2)
            elif line.startswith('# '):
                doc.add_heading(line[2:].strip(), level=1)
            elif line.startswith('- ') or line.startswith('* '):
                # Add bullet point
                p = doc.add_paragraph(style='List Bullet')
                # basic bold parsing
                text = line[2:]
                parts = text.split('**')
                for i, part in enumerate(parts):
                    if i % 2 == 1:
                        p.add_run(part).bold = True
                    else:
                        p.add_run(part)
            elif line == '---':
                # horizontal rule approximation
                doc.add_paragraph('_' * 40)
            else:
                # normal paragraph
                p = doc.add_paragraph()
                parts = line.split('**')
                for i, part in enumerate(parts):
                    if i % 2 == 1:
                        p.add_run(part).bold = True
                    else:
                        p.add_run(part)

        file_stream = io.BytesIO()
        doc.save(file_stream)
        file_stream.seek(0)
        
        return StreamingResponse(
            file_stream, 
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": "attachment; filename=research_report.docx"}
        )
    except Exception as e:
        logger.error(f"Docx export failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
