"""
nodes.py — All LangGraph node functions.

Each node:
  - Receives the full AgentState
  - Does its specific job (route/search/generate)
  - Returns a dict with only the state fields it changed

Node flow:
  route_question → web_search / rag_search / both → generate_report
"""

import logging
from typing import Dict, Any, List, Optional, Literal
from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document

from src.agent.state import AgentState
from src.llm.router import get_router_llm, get_research_llm
from src.agent.tools import get_web_search_tool, format_web_results

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schemas (from Module 1 — structured outputs)
# ─────────────────────────────────────────────────────────────────────────────

class RouteDecision(BaseModel):
    """LLM-based routing decision."""
    route: Literal["web_search", "documents", "both", "direct"] = Field(
        description=(
            "Where to get information:\n"
            "- web_search: Current events, recent news, real-time data\n"
            "- documents: Questions about uploaded PDFs/files\n"
            "- both: Need both web and document information\n"
            "- direct: General knowledge the LLM already knows"
        )
    )
    reasoning: str = Field(description="Brief explanation of why this route was chosen")

class GraphNode(BaseModel):
    id: str = Field(description="Unique identifier for the node (e.g., 'openai', 'sam_altman')")
    label: str = Field(description="Display label for the node (e.g., 'OpenAI')")
    type: str = Field(description="Type of entity: 'person', 'organization', 'concept', 'technology', or 'location'")

class GraphEdge(BaseModel):
    source: str = Field(description="The id of the source node")
    target: str = Field(description="The id of the target node")
    label: str = Field(description="Relationship label (e.g., 'founded by', 'developed', 'partner of')")

class KnowledgeGraph(BaseModel):
    nodes: List[GraphNode] = Field(description="List of key entities extracted from the research")
    edges: List[GraphEdge] = Field(description="List of relationships between the extracted entities")

class ChartData(BaseModel):
    """Structured numerical data for visualization."""
    title: str = Field(description="Title of the chart")
    type: Literal["bar", "line", "pie", "doughnut"] = Field(description="Type of chart to render")
    labels: List[str] = Field(description="X-axis labels or category names")
    data: List[float] = Field(description="Y-axis numerical data points corresponding to the labels")
    description: str = Field(description="Brief explanation of what this chart shows")

class ResearchReport(BaseModel):
    """Structured research report output (from Module 1 Pydantic schema)."""
    summary: str = Field(description="2-3 sentence executive summary in SIMPLE plain English")
    key_findings: List[str] = Field(description="3-7 specific key findings — each with a citation [1], [2], etc.")
    challenges: List[str] = Field(description="2-4 current challenges or limitations in simple language")
    recommendations: List[str] = Field(description="2-4 actionable recommendations")
    conclusion: str = Field(description="1-2 sentence conclusion in simple English")
    graph: Optional[KnowledgeGraph] = Field(default=None, description="Extracted knowledge graph representing the key entities and their relationships based on the findings.")
    metrics: List[str] = Field(min_length=1, description="List of key numerical statistics or high-impact metrics discovered. You MUST provide at least 1 metric.")
    charts: List[ChartData] = Field(min_length=1, description="Extracted numerical data structured for rendering advanced charts and visualizations. You MUST provide at least 1 chart.")


# ─────────────────────────────────────────────────────────────────────────────
# Node 1: Route Question (LLM-based smart routing)
# ─────────────────────────────────────────────────────────────────────────────

def route_question(state: AgentState) -> Dict[str, Any]:
    """
    Node 1: Decide where to get information.

    Uses a fast LLM with structured output to intelligently decide:
    - web_search  → user is asking about recent/current information
    - documents   → user is asking about their uploaded PDFs
    - both        → needs both sources
    - direct      → LLM can answer from its training knowledge

    This implements the Agentic RAG routing from Module 4.
    """
    logger.info("🔀 Routing question...")

    query = state["research_query"]
    has_documents = state.get("has_documents", False)

    # Use fast, deterministic LLM for routing
    llm = get_router_llm()
    structured_llm = llm.with_structured_output(RouteDecision)

    system_prompt = """You are a routing agent for a research assistant. 
Your ONLY job is to decide where to get information to answer the user's question.

Rules:
- Choose "web_search" for: current events, recent news, live data, prices, 
  anything happening after 2024, trending topics, regulatory updates
- Choose "documents" if the user has uploaded documents (has_documents=True) AND the question is related to them.
- Choose "both" if the question needs both uploaded docs AND recent web info.
- Choose "direct" ONLY for simple conversational greetings or trivial translations.

Available sources:
1. web_search - For general knowledge, recent events, facts, or things likely found on the public internet.
2. documents - For questions specifically about uploaded files, internal data, or specific documents.
3. both - When a question requires combining document context with outside internet research.
4. direct - For greetings, casual chat, or questions that need no research.

Has the user uploaded documents? {"YES" if has_documents else "NO"}
If YES, you should strongly lean toward routing to 'both' or 'documents' so the agent reads the uploaded files first.

Choose the routing strategy."""

    user_prompt = f"""Question: {query}

Has uploaded documents: {has_documents}

Choose the routing strategy."""

    try:
        decision = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])

        route = decision.route
        # If no documents uploaded, override documents/both → web_search
        if route in ("documents", "both") and not has_documents:
            route = "web_search"
            reasoning = decision.reasoning + " (No documents uploaded, using web search instead)"
        # If documents are uploaded, FORCE "both" to ensure interactive web+doc search
        elif has_documents and route != "both":
            route = "both"
            reasoning = decision.reasoning + " (Documents uploaded, forcing hybrid web+doc search)"
        else:
            reasoning = decision.reasoning

        logger.info(f"Route decision: {route} — {reasoning}")

        return {
            "route_decision": route,
            "route_reasoning": reasoning,
            "current_step": f"🔀 Routing: {route.replace('_', ' ').title()}",
        }

    except Exception as e:
        logger.error(f"Routing failed: {e}")
        # Safe fallback
        return {
            "route_decision": "web_search" if state.get("has_documents") is False else "direct",
            "route_reasoning": "Fallback routing due to error",
            "current_step": "🔀 Using fallback routing",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node 2: Web Search (Tavily)
# ─────────────────────────────────────────────────────────────────────────────

def web_search_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 2: Search the web using Tavily.

    Fetches real-time information from the internet.
    """
    logger.info("🌐 Performing web search...")
    from src.agent.tools import get_web_search_tool, format_web_results, scrape_urls

    query = state["research_query"]
    
    # Check if this is an academic research query
    academic_keywords = ["academic", "paper", "research", "study", "literature", "scholar", "journal", "thesis", "pubmed", "arxiv"]
    is_academic = any(kw in query.lower() for kw in academic_keywords)
    
    include_domains = None
    if is_academic:
        logger.info("📚 Academic query detected — focusing on academic domains.")
        include_domains = [
            "scholar.google.com", "arxiv.org", "pubmed.ncbi.nlm.nih.gov", 
            "semanticscholar.org", "sciencedirect.com", "ieeexplore.ieee.org", 
            "jstor.org", "researchgate.net"
        ]

    search_tool = get_web_search_tool(max_results=3, include_domains=include_domains)

    if search_tool is None:
        return {
            "web_results": "⚠️ Web search unavailable — TAVILY_API_KEY not configured.",
            "sources": [],
            "current_step": "⚠️ Web search skipped (no API key)",
        }

    try:
        raw_results = search_tool.invoke({"query": query})
        
        # If academic search yielded nothing (due to bot protections on some domains), retry without restrictions
        if not raw_results and is_academic:
            logger.info("🔄 Academic search yielded no results. Retrying with broad web search...")
            search_tool_broad = get_web_search_tool(max_results=3)
            raw_results = search_tool_broad.invoke({"query": query + " academic research papers"})

        formatted = format_web_results(raw_results)

        # Extract source URLs
        sources = [
            r.get("url", "") for r in raw_results
            if r.get("url")
        ]

        logger.info(f"Web search returned {len(raw_results)} results. Initiating deep scrape...")
        
        # Add deep scraping for top 3 links to enhance context
        deep_context = scrape_urls(sources)
        if deep_context:
            formatted += "\n\n=== DEEP WEB SCRAPE CONTEXT ===\n" + deep_context

        return {
            "web_results": formatted,
            "sources": sources,
            "current_step": f"🌐 Found {len(raw_results)} web sources and performed deep scrape",
        }

    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return {
            "web_results": f"Web search failed: {str(e)}",
            "sources": [],
            "current_step": "❌ Web search failed",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Node 3: RAG Document Search (ChromaDB)
# ─────────────────────────────────────────────────────────────────────────────

def rag_search_node(state: AgentState, collection=None) -> Dict[str, Any]:
    """
    Node 3: Search uploaded documents using ChromaDB semantic search.

    Performs similarity search to find relevant chunks from uploaded PDFs.
    The collection is passed in via closure from graph.py.
    """
    logger.info("📚 Searching uploaded documents...")

    if collection is None:
        return {
            "rag_results": "No documents loaded. Please upload PDF files.",
            "current_step": "📚 No documents to search",
        }

    query = state["research_query"]

    from src.rag.vectorstore import search_documents
    docs = search_documents(query, collection, k=3)

    if not docs:
        return {
            "rag_results": "No relevant information found in uploaded documents.",
            "current_step": "📚 No relevant document chunks found",
        }

    # Format results
    formatted_parts = []
    doc_sources = []
    for i, doc in enumerate(docs, start=1):
        source = doc["metadata"].get("source", "Unknown")
        if source not in doc_sources:
            doc_sources.append(source)
        formatted_parts.append(
            f"[Document Excerpt {i} — from: {source}]\n{doc['document']}"
        )

    rag_results = "\n\n---\n\n".join(formatted_parts)
    logger.info(f"Found {len(docs)} relevant document chunks")

    # If the route was "both", the web_search_node just populated state["sources"] with URLs.
    # We must append our document sources to it, rather than overwriting it!
    # For any other route, we replace the previous chat turn's sources entirely.
    existing_sources = state.get("sources", []) if state.get("route_decision") == "both" else []
    combined_sources = existing_sources + doc_sources

    return {
        "rag_results": rag_results,
        "sources": combined_sources,
        "current_step": f"📚 Found {len(docs)} relevant document sections",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4: Generate Research Report (LLM with structured output)
# ─────────────────────────────────────────────────────────────────────────────

def generate_report_node(state: AgentState) -> Dict[str, Any]:
    """
    Node 4: Generate a structured research report using the gathered information.

    Combines web results and/or RAG results and asks the LLM to produce
    a well-structured Pydantic-validated report (from Module 1 architecture).

    Uses conversation history for context (Module 3 memory).
    """
    logger.info("✍️ Generating research report...")

    query = state["research_query"]
    web_results = state.get("web_results", "")
    rag_results = state.get("rag_results", "")
    route = state.get("route_decision", "direct")
    messages = state.get("messages", [])

    # Build context section prioritizing documents
    context_parts = []

    if rag_results and "No relevant" not in rag_results and "No documents" not in rag_results:
        context_parts.append(f"=== DOCUMENT EXCERPTS (PRIMARY SOURCE) ===\n{rag_results}")

    if web_results and "unavailable" not in web_results and "failed" not in web_results:
        context_parts.append(f"=== WEB SEARCH RESULTS (SECONDARY SOURCE) ===\n{web_results}")

    context = "\n\n".join(context_parts) if context_parts else ""

    # Build conversation history for memory (Module 3)
    history = ""
    if len(messages) > 1:
        recent_messages = messages[-2:]  # Window memory — last 2 messages only to save tokens
        history_parts = []
        for msg in recent_messages[:-1]:  # Exclude current query
            if isinstance(msg, HumanMessage):
                history_parts.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage):
                history_parts.append(f"Assistant: {msg.content[:150]}...")  # Truncate strictly for context
        if history_parts:
            history = "=== CONVERSATION HISTORY ===\n" + "\n".join(history_parts)

    # System prompt for the research assistant persona (Module 1)
    system_prompt = """You are a Senior Research Analyst AI assistant with expertise in synthesizing
information from multiple sources into clear, actionable research reports.

CRITICAL WRITING RULES:
1. Write in SIMPLE, CLEAR ENGLISH — like explaining to a smart colleague, not an academic. Use short sentences. Avoid jargon unless you define it.
2. ALWAYS cite your sources using numbered inline citations like [1], [2], [3]. List the full source URLs/names at the end under "Sources".
3. Structure your response as:
   - A 2-3 sentence plain-English summary at the top
   - Key findings as bullet points (simple language)
   - Source citations for every major claim
4. If DOCUMENT EXCERPTS are provided, they are your PRIMARY source of truth. Prioritize answering from the document and explicitly cite it (e.g., "(from uploaded document)").
5. If you searched the web, cite web sources with [1], [2] etc. and list URLs at the end.
6. If you don't know something, say so honestly — don't make things up.
7. Only use WEB SEARCH RESULTS to supplement or fill gaps in the DOCUMENT EXCERPTS. Do not let web search contradict or override the uploaded document.
8. Extract a Knowledge Graph representing the most important entities (people, orgs, concepts) and their relationships found in your research. Output this in the `graph` field.
9. ABSOLUTELY NO HTML OR CSS. NEVER output `<style>` blocks, inline CSS, or raw HTML tags. Use ONLY standard Markdown formatting.
10. DATA EVIDENCE: Actively hunt for quantitative data, statistics, percentages, and numerical evidence. Extract top-level bullet points into the `metrics` list, and extract data series (e.g. historical data, market splits, comparisons) into the `charts` list to be visually rendered. You must provide at least 1-2 charts if data is present."""

    # Build the user prompt
    user_parts = []

    if history:
        user_parts.append(history)

    if context:
        user_parts.append(f"Use this information to answer the research question. Every key claim must have a citation [1], [2], etc. List all sources at the end:\n\n{context}")
    else:
        user_parts.append("Answer based on your training knowledge. Write in simple English. Cite sources if you know them.")

    user_parts.append(f"\n\nQuestion: {query}")
    user_parts.append(
        "\n\nWrite your answer in simple, clear English using ONLY Markdown. NEVER output HTML or CSS. Use numbered citations [1], [2], etc. for every major claim. "
        "List all sources at the end under 'Sources' with full URLs or document names. "
        "Keep it concise and easy to understand."
    )

    user_prompt = "\n\n".join(user_parts)

    # Use capable research LLM with structured output
    llm = get_research_llm()
    structured_llm = llm.with_structured_output(ResearchReport)

    try:
        report: ResearchReport = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])

        # Format the report as clean markdown
        formatted_report = _format_report_as_markdown(report, state)

        logger.info("Research report generated successfully")

        graph_data = report.graph.dict() if report.graph else None
        
        return {
            "final_report": formatted_report,
            "messages": [AIMessage(content=formatted_report)],
            "current_step": "✅ Report complete",
            "graph_data": graph_data,
            "metrics": report.metrics,
            "charts": [c.dict() for c in report.charts] if report.charts else [],
        }

    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        # Fallback: unstructured response
        fallback_llm = get_research_llm()
        try:
            fallback_prompt = f"{system_prompt}\n\n{user_prompt}\n\nProvide a helpful research summary."
            response = fallback_llm.invoke([HumanMessage(content=fallback_prompt)])
            fallback_content = response.content

            # Append sources even in fallback mode!
            sources = state.get("sources", [])
            if sources:
                fallback_content += "\n\n---\n### 🔗 Sources\n"
                for i, src in enumerate(sources[:10], start=1):
                    if src.startswith("http"):
                        fallback_content += f"[{i}] {src}\n"
                    else:
                        fallback_content += f"[{i}] 📄 {src}\n"

            return {
                "final_report": fallback_content,
                "messages": [AIMessage(content=fallback_content)],
                "current_step": "✅ Report complete (simplified format)",
                "error": f"Structured output failed, used plain text: {str(e)}"
            }
        except Exception as e2:
            import traceback
            tb_str = traceback.format_exc()
            error_msg = f"❌ Could not generate report: {str(e2)}\n\nTraceback:\n```\n{tb_str}\n```"
            return {
                "final_report": error_msg,
                "messages": [AIMessage(content=error_msg)],
                "current_step": "❌ Report generation failed",
                "error": error_msg,
            }


def _format_report_as_markdown(report: ResearchReport, state: AgentState) -> str:
    """Convert a ResearchReport Pydantic object into clean markdown."""
    query = state.get("research_query", "Research Query")
    sources = state.get("sources", [])
    route = state.get("route_decision", "direct")

    # Route badge
    route_badges = {
        "web_search": "🌐 Web Search",
        "documents": "📚 Documents",
        "both": "🌐📚 Web + Documents",
        "direct": "🧠 Knowledge Base",
    }
    badge = route_badges.get(route, "🧠 Knowledge Base")

    lines = [
        f"## 📊 Research Report",
        f"**Query:** {query}  ",
        f"**Source:** {badge}",
        "",
        "---",
        "",
        "### 📋 Executive Summary",
        report.summary,
        "",
        "### 🔍 Key Findings",
    ]

    for finding in report.key_findings:
        lines.append(f"- {finding}")

    lines += [
        "",
        "### ⚠️ Challenges & Limitations",
    ]
    for challenge in report.challenges:
        lines.append(f"- {challenge}")

    lines += [
        "",
        "### 💡 Recommendations",
    ]
    for rec in report.recommendations:
        lines.append(f"- {rec}")

    lines += [
        "",
        "### 🎯 Conclusion",
        report.conclusion,
    ]

    if sources:
        lines += ["", "---", "", "### 🔗 Sources"]
        for i, src in enumerate(sources[:10], start=1):
            if src.startswith("http"):
                lines.append(f"[{i}] {src}")
            else:
                lines.append(f"[{i}] 📄 {src}")

    return "\n".join(lines)
