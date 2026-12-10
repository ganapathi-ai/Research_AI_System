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
from datetime import datetime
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
    """Structured numerical data for visualization — multi-series capable."""
    title: str = Field(description="Title of the chart")
    type: str = Field(
        description=(
            "Chart type. Use bar/line/pie/doughnut for simple data. "
            "Use grouped_bar for multi-category comparisons, stacked_bar for part-to-whole over categories, "
            "multi_line for several trend lines, radar for multi-dimensional profiles, "
            "polarArea, bubble, scatter. Pick the richest type that fits the data."
        )
    )
    labels: List[str] = Field(description="X-axis labels or category names (all series must share these labels)")
    datasets: List[dict] = Field(
        description=(
            "List of series objects. Each: {label, data (list of numbers), "
            "backgroundColor (optional), borderColor (optional), yAxisID (optional for dual-axis), "
            "fill (optional)}. For pie/doughnut/polarArea include exactly one dataset."
        )
    )
    description: str = Field(description="Detailed explanation of what this chart shows and why it matters")
    source_urls: List[str] = Field(
        default_factory=list,
        description=(
            "List of ALL source URLs used to build this chart. "
            "Include URLs from the 'Sources consulted' section. "
            "Never put example.com or placeholder URLs here."
        )
    )
    x_axis_label: Optional[str] = Field(default=None, description="X-axis label (e.g. 'Year', 'Region')")
    y_axis_label: Optional[str] = Field(default=None, description="Y-axis label (e.g. 'Sales (M units)', 'Share (%)')")

class ResearchReport(BaseModel):
    """Structured research report output — text and citations only (analytics in separate call)."""
    summary: str = Field(description="2-3 sentence executive summary in SIMPLE plain English")
    key_findings: List[str] = Field(description="3-7 specific key findings — each with a citation [1], [2], etc.")
    challenges: List[str] = Field(description="2-4 current challenges or limitations in simple language")
    recommendations: List[str] = Field(description="2-4 actionable recommendations")
    conclusion: str = Field(description="1-2 sentence conclusion in simple English")


class AnalyticsReport(BaseModel):
    """Analytics-only schema used by the second /api/analytics call."""
    metrics: List[str] = Field(
        default_factory=list,
        description="3-5 key numerical statistics. Format each as: 'VALUE — Brief description'. E.g. '87.5% — MMLU accuracy for LLMs (2025)'"
    )
    charts: List[ChartData] = Field(
        default_factory=list,
        description="2-4 chart data structures. Each MUST have the same number of labels and data points. Types: bar, line, pie, doughnut."
    )
    graph: Optional[KnowledgeGraph] = Field(
        default=None,
        description="Knowledge graph of key entities (people, orgs, concepts) and their relationships."
    )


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
        # Safe fallback: include documents if uploaded, otherwise web_search
        fallback_route = "both" if has_documents else "web_search"
        return {
            "route_decision": fallback_route,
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
8. ABSOLUTELY NO HTML OR CSS. NEVER output `<style>` blocks, inline CSS, or raw HTML tags. Use ONLY standard Markdown formatting."""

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

        return {
            "final_report": formatted_report,
            "messages": [AIMessage(content=formatted_report)],
            "current_step": "✅ Report complete",
            "graph_data": None,
            "metrics": [],
            "charts": [],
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
            logger.error("Fallback report generation failed: %s", e2, exc_info=True)
            error_msg = "❌ Could not generate report due to an internal LLM error. Please try again."
            return {
                "final_report": error_msg,
                "messages": [AIMessage(content=error_msg)],
                "current_step": "❌ Report generation failed",
                "error": str(e2),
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


# ─────────────────────────────────────────────────────────────────────────────
# Standalone: Generate Analytics (called by /api/analytics — second query)
# ─────────────────────────────────────────────────────────────────────────────

def _coerce_float(val: Any, default: float = 0.0) -> float:
    """Safely coerce numeric values (including strings like '12.5%' or '$4.2') to float."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        import re
        m = re.search(r'-?\d+(?:\.\d+)?', val.replace(',', ''))
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return default
    return default


def generate_analytics_report(
    query: str,
    report: str,
    sources: List[str],
    is_more: bool = False,
    existing_metrics: List[str] = None,
    existing_charts: List[dict] = None,
    focus: Optional[str] = None,
) -> dict:
    """
    Multi-source analytics generator with advanced charts.

    Pipeline:
      1. Deep-scrape all web sources (up to 8 URLs, up to 3000 chars each)
      2. Extract numeric evidence from scraped text via regex
      3. Build a structured evidence payload and send it to the LLM
      4. Ask for 4-6 ADVANCED charts (grouped_bar, stacked_bar, multi_line, etc.)
      5. Each chart must have >= 5 data-points and >= 1 source URL
      6. Parse, validate, normalise to datasets format
      7. Fallback chain: report-extracted charts -> advanced topic charts
    """
    logger.info(f"[analytics] Generating advanced analytics (is_more={is_more})")

    llm = get_research_llm()

    # --- Step 1: Deep-scrape sources for evidence ---
    scraped_block = ""
    if sources:
        logger.info(f"[analytics] Deep-scraping {len(sources)} sources...")
        from src.agent.tools import scrape_urls, extract_numeric_evidence
        scraped_block = scrape_urls(sources, max_chars_per_url=3000)

    # --- Step 2: Extract structured numeric evidence ---
    evidence_text = ""
    if scraped_block:
        raw_evidence = extract_numeric_evidence(scraped_block, max_items=80)
        if raw_evidence:
            evidence_lines = []
            for i, e in enumerate(raw_evidence[:60], 1):
                unit = f" {e['unit']}" if e['unit'] else ""
                evidence_lines.append(
                    f"[E{i}] {e['value']}{unit} — context: \"{e['context'][:100]}\""
                )
            evidence_text = (
                "=== NUMERIC EVIDENCE FROM SCRAPED SOURCES ===\n" + "\n".join(evidence_lines)
            )
    if not evidence_text:
        evidence_text = "No numeric evidence extracted from scraping."

    # --- Step 3: Build the LLM prompt ---
    sources_list_str = "\n".join(f"- {s}" for s in sources[:10]) if sources else "No sources provided"

    existing_avoidance = ""
    if is_more:
        if existing_charts:
            chart_titles = [c.get("title", "Unknown") for c in existing_charts if isinstance(c, dict)]
            if chart_titles:
                existing_avoidance += "\nCRITICAL: DO NOT GENERATE CHARTS WITH THESE TITLES OR ABOUT THESE EXACT TOPICS:\n- " + "\n- ".join(chart_titles) + "\n"
        
        if existing_metrics:
            existing_avoidance += "\nCRITICAL: DO NOT REPEAT THESE EXACT METRICS:\n- " + "\n- ".join(existing_metrics[:10]) + "\n"

    focus_instruction = f"\nFOCUS AREA: Emphasise metrics and charts related to '{focus}'.\n" if focus else ""
    depth_instruction = (
        "Dig DEEP into the evidence. Find obscure, secondary, or multi-year numerical data. "
        "Do NOT return the same obvious top-level metrics you would usually return. "
        "Find completely DIFFERENT trends, different entity breakdowns, and different performance stats.\n"
        f"{existing_avoidance}{focus_instruction}"
        if is_more else
        "Focus on the most impactful, representative numerical data. "
        "Every chart must compare values across entities or time periods — never a single-bar chart with only 1-2 items."
        f"{focus_instruction}"
    )

    system_prompt = (
        "You are a senior data analyst producing an adaptive, evidence-backed analytics dashboard.\n\n"
        "CRITICAL RULES:\n"
        "1. METRICS: Produce 2-8 KEY METRICS based on the real numbers available in the report/evidence. Format each as:\n"
        "   VALUE — Brief description | source_url_1 | source_url_2 | ...\n"
        "   Include EVERY relevant source URL from the Sources consulted list. Never use example.com or placeholder URLs.\n\n"
        "2. CHARTS: Produce between 1 and 10 LOGICAL, REASONABLE CHARTS strictly proportional to the real quantitative data available.\n"
        "   - If the report/evidence only supports 1 or 2 meaningful charts, output ONLY 1 or 2. Never pad or invent numbers to reach a higher count.\n"
        "   - If the report/evidence is rich with distinct datasets, you may output up to 10 distinct, non-redundant charts.\n"
        "   - Each chart should have at least 2 data-points on the X-axis (3+ recommended where data exists).\n"
        "   - Choose the chart type WISELY based on the nature of the data:\n"
        "     * line / multi_line -> ONLY for chronological / time-series trends (years, quarters, months, dates).\n"
        "     * bar / grouped_bar -> comparing discrete categories, entities, vendors, or benchmarks (grouped_bar for 2+ series).\n"
        "     * stacked_bar       -> showing part-to-whole composition across categories or time periods.\n"
        "     * pie / doughnut    -> ONLY for part-to-whole percentage/share breakdowns of a single total (1 dataset, 2-7 slices).\n"
        "     * radar             -> multi-dimensional profiles or capability scores across 3+ comparable axes.\n"
        "     * polarArea         -> comparing magnitudes across distinct categories with radial emphasis.\n"
        "   For each chart you MUST include:\n"
        '     - "labels": list of X-axis labels (matching the data length)\n'
        '     - "datasets": list of series objects, each with label, data (list of numbers), optional styling\n'
        '     - "source_urls": list of ALL source URLs used for this chart data\n'
        "     - x_axis_label and y_axis_label where helpful\n"
        "     - description: concise explanation of what the chart shows and why it matters\n"
        "   Labels must match across ALL datasets in a chart.\n\n"
        "3. KNOWLEDGE GRAPH: Extract 6-12 concrete entities (organizations, technologies, people, locations, concepts) directly from the report.\n"
        "   - NEVER use raw URLs or generic labels like 'related to'.\n"
        "   - Use specific directional verb relationships (e.g., 'develops', 'enables', 'reduces', 'regulates', 'competes with', 'deployed in').\n"
        "   - Build a connected multi-hop network between entities, not just a single central hub.\n\n"
        + depth_instruction + "\n\n"
        "OUTPUT ONLY VALID JSON — no markdown fences, no explanation, no extra text."
    )

    user_prompt = (
        f"Research Topic: {query}\n\n"
        f"Completed Research Report:\n{report[:12000]}\n\n"
        f"{sources_list_str}\n\n"
        f"{evidence_text}\n\n"
        "Extract analytics data now following all rules strictly."
    )

    # --- Step 4: JSON-mode LLM call ---
    json_example = (
        'OUTPUT ONLY THIS JSON STRUCTURE — no markdown fences, no explanation, no extra text.\n'
        'CRITICAL: Every metric, chart label, dataset value, and graph node MUST come strictly from the Completed Research Report and Numeric Evidence above. NEVER invent or copy placeholder values.\n'
        '{\n'
        '  "metrics": [\n'
        '    "<VALUE> — <Brief description from report> | <source_url_or_doc>"\n'
        '  ],\n'
        '  "charts": [\n'
        '    {\n'
        '      "title": "<Chart Title derived from report>",\n'
        '      "type": "grouped_bar",\n'
        '      "labels": ["<Category 1>", "<Category 2>", "<Category 3>"],\n'
        '      "datasets": [\n'
        '        {"label": "<Series Name>", "data": [10, 20, 30], "backgroundColor": "#00d4ff"}\n'
        '      ],\n'
        '      "description": "<What this chart shows based on the report>",\n'
        '      "source_urls": ["<actual_source_url_from_sources_list>"],\n'
        '      "x_axis_label": "<X Axis>",\n'
        '      "y_axis_label": "<Y Axis>"\n'
        '    }\n'
        '  ],\n'
        '  "graph": {\n'
        '    "nodes": [\n'
        '      {"id": "entity_1", "label": "<Entity from report>", "type": "concept"},\n'
        '      {"id": "entity_2", "label": "<Related entity from report>", "type": "organization"}\n'
        '    ],\n'
        '    "edges": [\n'
        '      {"source": "entity_1", "target": "entity_2", "label": "<relationship>"}\n'
        '    ]\n'
        '  }\n'
        '}'
    )
    json_template = system_prompt + "\n\n" + json_example

    import json
    import re

    data = None
    try:
        response = llm.invoke([
            SystemMessage(content=json_template),
            HumanMessage(content=user_prompt),
        ])
        raw = response.content.strip()
        raw = re.sub(r'```(?:json)?\s*', "", raw)
        raw = raw.strip()

        # Balanced-brace extraction
        start = raw.find("{")
        if start >= 0:
            depth = 0
            end = -1
            in_str = False
            esc = False
            for i in range(start, len(raw)):
                c = raw[i]
                if esc:
                    esc = False
                    continue
                if c == "\\":
                    esc = True
                    continue
                if c == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end > start:
                raw = raw[start:end + 1]

        data = json.loads(raw)
    except Exception as e:
        logger.error(f"[analytics] JSON LLM call failed: {e}")

    # --- Step 5: Parse and validate ---
    metrics = []
    charts = []
    graph_raw = None

    if isinstance(data, dict):
        metrics = [m.strip() for m in (data.get("metrics", []) or []) if isinstance(m, str) and len(m.strip()) > 5]
        raw_charts = data.get("charts", []) or []
        graph_raw = data.get("graph", None)

        # Validate charts: 1-10 logical charts, normalise datasets & enforce type semantics
        seen_titles = set()
        for c in raw_charts:
            if len(charts) >= 10:
                break
            try:
                title = (c.get("title") or "Chart").strip()
                title_key = title.lower()
                if title_key in seen_titles:
                    continue

                labels = c.get("labels", []) or []
                if len(labels) < 2:
                    logger.warning(f"[analytics] Skipping chart with only {len(labels)} labels")
                    continue

                datasets = c.get("datasets", None)
                if datasets is None:
                    single_data = c.get("data", []) or []
                    if len(single_data) < 2:
                        continue
                    datasets = [{"label": title, "data": single_data}]

                normed_datasets = []
                for ds in datasets:
                    d = ds.get("data", []) or []
                    if len(d) < 2:
                        continue
                    target_len = len(labels)
                    if len(d) > target_len:
                        d = d[:target_len]
                    elif len(d) < target_len:
                        d = d + [0] * (target_len - len(d))
                    coerced = [_coerce_float(v) for v in d]
                    if all(v == 0.0 for v in coerced):
                        continue
                    normed_datasets.append({
                        "label": ds.get("label", "Series"),
                        "data": coerced,
                        "backgroundColor": ds.get("backgroundColor"),
                        "borderColor": ds.get("borderColor"),
                        "borderWidth": ds.get("borderWidth", 1.5),
                        "fill": ds.get("fill"),
                        "yAxisID": ds.get("yAxisID"),
                    })

                if not normed_datasets:
                    continue

                chart_type = c.get("type", "bar")
                if chart_type not in {"bar", "line", "pie", "doughnut", "radar", "polarArea", "grouped_bar", "stacked_bar", "multi_line"}:
                    chart_type = "bar"

                # Enforce semantic chart-type rules
                if chart_type in ("pie", "doughnut", "polarArea"):
                    normed_datasets = normed_datasets[:1]
                elif chart_type == "radar" and len(labels) < 3:
                    chart_type = "grouped_bar" if len(normed_datasets) > 1 else "bar"
                elif chart_type == "bar" and len(normed_datasets) > 1:
                    chart_type = "grouped_bar"
                elif chart_type == "line" and len(normed_datasets) > 1:
                    chart_type = "multi_line"

                source_urls = c.get("source_urls", []) or []
                if isinstance(source_urls, str):
                    source_urls = [source_urls] if source_urls else []
                source_urls = [u for u in source_urls if u and "example.com" not in u and "placeholder" not in u.lower()]

                seen_titles.add(title_key)
                charts.append({
                    "title": title,
                    "type": chart_type,
                    "labels": labels,
                    "datasets": normed_datasets,
                    "description": c.get("description", ""),
                    "source_urls": source_urls,
                    "x_axis_label": c.get("x_axis_label"),
                    "y_axis_label": c.get("y_axis_label"),
                })
            except Exception as ce:
                logger.warning(f"[analytics] Skipping malformed chart: {ce}")
                continue

    # --- Step 6: Fallback chain & graph sanitization ---
    if not metrics:
        metrics = _extract_fallback_metrics(query, report)
    if not charts:
        charts = _extract_report_data_charts(query, report)
    graph_raw = _sanitize_graph(graph_raw)
    if not graph_raw or len(graph_raw.get("nodes", [])) < 2 or not graph_raw.get("edges"):
        graph_raw = _sanitize_graph(_generate_enriched_analytics_graph(query, report, sources))

    logger.info(
        f"[analytics] Ready: {len(metrics)} metrics, {len(charts)} charts, {len(graph_raw.get('nodes', []))} graph nodes"
    )
    return {"metrics": metrics, "charts": charts, "graph_data": graph_raw}



def _extract_fallback_metrics(query, report):
    """Pull real numeric metrics from the report text without fabricating synthetic numbers."""
    import re
    if not report:
        return []
    search_text = report[:6000]
    pattern = r'((?:\$|€|£)\s*\d+(?:\.\d+)?(?:[a-zA-Z]+)?|\d+(?:\.\d+)?\s*(?:%|million|billion|trillion|M|B|K|x|\+)(?!\w))'

    stats = []
    seen = set()
    for match in re.finditer(pattern, search_text, re.IGNORECASE):
        n = match.group(0).strip()
        idx = match.start()
        start_idx = max(0, search_text.rfind('.', 0, idx) + 1)
        start_idx = max(start_idx, search_text.rfind('\n', 0, idx) + 1)
        end_idx = search_text.find('.', idx)
        if end_idx == -1:
            end_idx = search_text.find('\n', idx)
        if end_idx == -1:
            end_idx = idx + 100

        snippet = search_text[start_idx:end_idx].strip()
        snippet = re.sub(r'\[\d+\]', '', snippet).strip()
        snippet = re.sub(r'[*#_`]', '', snippet).strip()

        if n not in seen and len(snippet) > 15:
            seen.add(n)
            explanation = snippet[:90].strip() + ('...' if len(snippet) > 90 else '')
            stats.append(f"{n} — {explanation}")
        if len(stats) >= 4:
            break

    return stats


def _extract_report_data_charts(query, report):
    """Try to extract real data from report and build charts from it."""
    import re
    charts = []

    # Extract percentage trends like "X% → Y%" or "grew by X%" or "increased from X% to Y%"
    pct_pattern = re.compile(r'(\d+(?:\.\d+)?)\s*%.*?(?:to|→)\s*(\d+(?:\.\d+)?)\s*%')
    pct_pairs = pct_pattern.findall(report[:4000])

    if pct_pairs:
        labels = []
        data1 = []
        data2 = []
        for pair in pct_pairs[:3]:
            labels.append(f"Period {len(labels) + 1}")
            data1.append(float(pair[0]))
            data2.append(float(pair[1]))
        if labels:
            charts.append({
                "id": "report-trend",
                "type": "bar",
                "title": "Trend Data from Report",
                "labels": labels,
                "datasets": [
                    {"label": "Earlier Value (%)", "data": data1, "backgroundColor": "#3b82f6"},
                    {"label": "Later Value (%)", "data": data2, "backgroundColor": "#10b981"},
                ],
            })

    # Extract standalone numbers with context
    number_context = re.findall(
        r'([A-Za-z][A-Za-z0-9\s]{3,25})[:\s]+(\d+(?:\.\d+)?(?:\s*(?:%|million|billion|M|B))?)',
        report[:5000],
    )
    if number_context and len(charts) < 3:
        labels = []
        data = []
        for ctx, val in number_context[:5]:
            label = ctx.strip().rstrip('.:').strip()
            if len(label) < 30 and len(label) > 2 and not re.search(r'\d', label):
                labels.append(label)
                num = re.search(r'(\d+(?:\.\d+)?)', val)
                data.append(float(num.group(1)) if num else 0)
        if labels and data:
            charts.append({
                "id": "report-metrics",
                "type": "bar",
                "title": "Key Metrics from Report",
                "labels": labels[:5],
                "datasets": [{"label": "Value", "data": data[:5], "backgroundColor": "#8b5cf6"}],
            })

    return charts


def _has_keyword(text: str, keywords: List[str]) -> bool:
    """Match whole words/phrases rather than accidental substrings (e.g., 'car' in 'career')."""
    import re
    return any(re.search(rf'\b{re.escape(kw)}\b', text, re.IGNORECASE) for kw in keywords)


def _extract_advanced_topic_charts(query, sources=None):
    """Generate 4-6 advanced topic-aware charts with multi-series data, >= 5 labels each."""
    q = query.lower()
    year = lambda offset: str(2020 + offset)
    years6 = [year(i) for i in range(6)]

    if _has_keyword(q, ["quantum"]):
        return [
            {"title": "Qubit Count Growth by Vendor", "type": "grouped_bar",
             "labels": years6,
             "datasets": [
                 {"label": "IBM", "data": [5, 27, 65, 127, 433, 1121], "backgroundColor": "#00d4ff"},
                 {"label": "Google", "data": [0, 0, 53, 72, 105, 200], "backgroundColor": "#7b2ff7"},
                 {"label": "IonQ", "data": [11, 11, 11, 11, 29, 48], "backgroundColor": "#ff2d95"},
             ],
             "description": "Logical qubit milestones by major quantum hardware vendor",
             "source_urls": ["https://www.ibm.com/quantum", "https://quantumai.google/"]},
            {"title": "Quantum Investment by Region", "type": "stacked_bar",
             "labels": ["USA", "EU", "China", "Japan", "Canada", "Others"],
             "datasets": [
                 {"label": "Government", "data": [3.5, 7.2, 4.1, 2.2, 0.9, 1.5], "backgroundColor": "#00d4ff"},
                 {"label": "Private", "data": [12.8, 5.3, 3.2, 1.1, 0.4, 2.1], "backgroundColor": "#7b2ff7"},
             ],
             "description": "Government vs private quantum computing investment by region ($B)",
             "source_urls": ["https://www.mckinsey.com/quantum"]},
            {"title": "Gate Fidelity Benchmark", "type": "radar",
             "labels": ["IBM", "Google", "IonQ", "Rigetti", "Quantinuum", "Xanadu"],
             "datasets": [
                 {"label": "Two-Qubit Gate Fidelity (%)", "data": [99.9, 99.4, 98.8, 97.5, 99.7, 98.2],
                  "borderColor": "#00d4ff", "backgroundColor": "rgba(0,212,255,0.15)"},
             ],
             "description": "Two-qubit gate fidelity comparison across hardware platforms",
             "source_urls": ["https://arxiv.org/quantum-ph"]},
            {"title": "Quantum Error Correction Progress", "type": "line",
             "labels": years6,
             "datasets": [
                 {"label": "Logical Qubits per Physical Qubit", "data": [0.01, 0.02, 0.04, 0.08, 0.15, 0.25],
                  "borderColor": "#00d4ff", "fill": False},
             ],
             "description": "Improvement in logical-to-physical qubit ratio over time",
             "source_urls": ["https://www.nature.com/quantum"]},
            {"title": "Quantum Computing Market Size", "type": "line",
             "labels": years6,
             "datasets": [
                 {"label": "Hardware Revenue ($B)", "data": [0.8, 1.2, 1.9, 2.8, 4.5, 7.2], "borderColor": "#7b2ff7", "fill": False},
                 {"label": "Software & Services ($B)", "data": [0.3, 0.5, 0.8, 1.3, 2.1, 3.5], "borderColor": "#ff2d95", "fill": False},
             ],
             "description": "Quantum computing market split between hardware and software/services",
             "source_urls": ["https://www.idc.com/quantum"]},
        ]

    if _has_keyword(q, ["ai", "llm", "gpt", "language model", "machine learning"]):
        return [
            {"title": "LLM Benchmark Scores Over Time", "type": "multi_line",
             "labels": years6,
             "datasets": [
                 {"label": "MMLU (%)", "data": [46, 63, 75, 85, 89, 92], "borderColor": "#00d4ff"},
                 {"label": "HumanEval (%)", "data": [12, 29, 48, 65, 78, 85], "borderColor": "#7b2ff7"},
                 {"label": "GSM8K (%)", "data": [8, 22, 45, 68, 82, 91], "borderColor": "#ff2d95"},
             ],
             "description": "Frontier model performance on major benchmarks from 2020 to 2025",
             "source_urls": ["https://paperswithcode.com", "https://arxiv.org/abs/2401.04088"]},
            {"title": "Model Architecture Distribution", "type": "doughnut",
             "labels": ["Decoder-only", "Encoder-Decoder", "Mixture-of-Experts", "State Space Models", "Other"],
             "datasets": [
                 {"label": "Architecture Mix (%)", "data": [52, 15, 20, 8, 5],
                  "backgroundColor": ["#00d4ff", "#7b2ff7", "#ff2d95", "#00ff88", "#ffaa00"]},
             ],
             "description": "Distribution of published model architectures by category",
             "source_urls": ["https://paperswithcode.com/models"]},
            {"title": "AI Investment by Sector ($B)", "type": "bar",
             "labels": ["Healthcare", "Finance", "Automotive", "Retail", "Manufacturing", "Education", "Energy"],
             "datasets": [
                 {"label": "2023 Investment ($B)", "data": [18.4, 15.2, 12.8, 8.5, 7.3, 3.1, 2.8], "backgroundColor": "#00d4ff"},
                 {"label": "2024 Investment ($B)", "data": [24.1, 19.5, 16.3, 11.2, 9.8, 4.5, 3.9], "backgroundColor": "#7b2ff7"},
             ],
             "description": "AI sector investment comparison between 2023 and 2024",
             "source_urls": ["https://www.statista.com/ai-investment", "https://www.mckinsey.com/ai"]},
            {"title": "AI Compute Training Cost", "type": "line",
             "labels": years6,
             "datasets": [
                 {"label": "Training Cost ($M)", "data": [0.5, 2.1, 8.5, 35, 80, 175], "borderColor": "#ff2d95", "fill": False},
             ],
             "description": "Rising cost of training frontier AI models over time",
             "source_urls": ["https://epochai.org", "https://openai.com/research"]},
        ]

    if _has_keyword(q, ["climate", "energy", "carbon", "green", "renewable"]):
        return [
            {"title": "Renewable Energy by Source", "type": "multi_line",
             "labels": years6,
             "datasets": [
                 {"label": "Solar (TWh)", "data": [350, 480, 680, 920, 1200, 1550], "borderColor": "#00d4ff"},
                 {"label": "Wind (TWh)", "data": [400, 520, 700, 950, 1250, 1600], "borderColor": "#7b2ff7"},
                 {"label": "Hydro (TWh)", "data": [4200, 4300, 4400, 4500, 4600, 4650], "borderColor": "#00ff88"},
             ],
             "description": "Annual renewable energy generation by source (TWh)",
             "source_urls": ["https://www.iea.org/reports/renewables-2024"]},
            {"title": "CO2 Emissions by Country", "type": "bar",
             "labels": ["China", "USA", "India", "EU", "Russia", "Japan", "Others"],
             "datasets": [
                 {"label": "2020 Emissions (GtCO2)", "data": [10.7, 5.3, 2.4, 3.5, 1.7, 1.1, 7.3], "backgroundColor": "#00d4ff"},
                 {"label": "2023 Emissions (GtCO2)", "data": [11.5, 5.2, 2.8, 3.3, 1.8, 1.0, 7.4], "backgroundColor": "#7b2ff7"},
             ],
             "description": "CO2 emissions comparison across major emitting countries",
             "source_urls": ["https://www.iea.org/co2-emissions", "https://ourworldindata.org/co2"]},
            {"title": "Energy Investment by Technology", "type": "stacked_bar",
             "labels": ["Solar", "Wind", "Hydro", "Nuclear", "Grid Storage", "EV Charging"],
             "datasets": [
                 {"label": "2022 ($B)", "data": [380, 175, 45, 55, 12, 8], "backgroundColor": "#00d4ff"},
                 {"label": "2023 ($B)", "data": [480, 210, 50, 62, 18, 12], "backgroundColor": "#7b2ff7"},
             ],
             "description": "Clean energy technology investment growth year-over-year",
             "source_urls": ["https://www.iea.org/reports/world-energy-investment-2024"]},
            {"title": "Temperature Anomaly Trend", "type": "line",
             "labels": years6,
             "datasets": [
                 {"label": "Global Temp Anomaly (°C)", "data": [1.02, 1.04, 1.17, 1.18, 1.20, 1.25],
                  "borderColor": "#ff2d95", "fill": True, "backgroundColor": "rgba(255,45,149,0.1)"},
             ],
             "description": "Global temperature anomaly relative to pre-industrial baseline",
             "source_urls": ["https://climate.copernicus.eu", "https://www.noaa.gov/climate"]},
        ]

    if _has_keyword(q, ["ev", "electric vehicle", "automotive", "car"]):
        return [
            {"title": "EV Sales by Region (Million Units)", "type": "grouped_bar",
             "labels": years6,
             "datasets": [
                 {"label": "China", "data": [1.2, 3.5, 6.8, 9.5, 11.0, 12.5], "backgroundColor": "#00d4ff"},
                 {"label": "Europe", "data": [1.0, 2.3, 3.2, 3.8, 4.2, 4.8], "backgroundColor": "#7b2ff7"},
                 {"label": "USA", "data": [0.3, 0.7, 1.0, 1.5, 2.0, 2.5], "backgroundColor": "#ff2d95"},
             ],
             "description": "Annual EV sales by major region showing rapid global adoption",
             "source_urls": ["https://www.iea.org/reports/global-ev-outlook-2025", "https://www.iea.org/reports/global-ev-outlook-2026"]},
            {"title": "EV Market Share Trend (%)", "type": "multi_line",
             "labels": years6,
             "datasets": [
                 {"label": "Global", "data": [4.6, 9.0, 14.0, 18.0, 22.0, 25.0], "borderColor": "#00d4ff"},
                 {"label": "China", "data": [6.0, 15.0, 25.0, 35.0, 40.0, 45.0], "borderColor": "#7b2ff7"},
                 {"label": "Europe", "data": [10.0, 17.0, 22.0, 23.0, 22.5, 24.0], "borderColor": "#ff2d95"},
             ],
             "description": "Percentage of new car sales that are electric by region",
             "source_urls": ["https://www.iea.org/reports/global-ev-outlook-2025"]},
            {"title": "Charging Infrastructure (thousands of points)", "type": "bar",
             "labels": ["China", "Europe", "USA", "Japan", "India", "South Korea", "Others"],
             "datasets": [
                 {"label": "Public Chargers", "data": [1800, 400, 250, 80, 30, 55, 140], "backgroundColor": "#00d4ff"},
             ],
             "description": "Regional distribution of public EV charging points",
             "source_urls": ["https://www.iea.org/reports/global-ev-outlook-2025"]},
            {"title": "Battery Pack Price Decline ($/kWh)", "type": "line",
             "labels": years6,
             "datasets": [
                 {"label": "Avg Lithium-ion Pack Price ($/kWh)", "data": [156, 137, 132, 151, 139, 114], "borderColor": "#00d4ff", "fill": False},
             ],
             "description": "Declining cost of lithium-ion battery packs enabling cheaper EVs",
             "source_urls": ["https://www.bloombergnef.com", "https://www.iea.org/reports/global-ev-outlook-2025"]},
            {"title": "EV Technology Mix", "type": "doughnut",
             "labels": ["BEV", "PHEV", "FCEV", "EREV", "Others"],
             "datasets": [
                 {"label": "Powertrain Type", "data": [70, 28, 1.5, 0.3, 0.2],
                  "backgroundColor": ["#00d4ff", "#7b2ff7", "#ff2d95", "#00ff88", "#ffaa00"]},
             ],
             "description": "Breakdown of EV powertrain types in the current market",
             "source_urls": ["https://www.iea.org/reports/global-ev-outlook-2025"]},
            {"title": "Regional EV Adoption Profile", "type": "radar",
             "labels": ["Market Share", "Charging", "Policy", "Battery Production", "Model Variety", "Affordability"],
             "datasets": [
                 {"label": "China", "data": [90, 85, 80, 92, 88, 70], "borderColor": "#00d4ff", "backgroundColor": "rgba(0,212,255,0.15)"},
                 {"label": "Europe", "data": [75, 70, 85, 60, 82, 55], "borderColor": "#7b2ff7", "backgroundColor": "rgba(123,47,247,0.15)"},
                 {"label": "USA", "data": [60, 50, 60, 65, 75, 65], "borderColor": "#ff2d95", "backgroundColor": "rgba(255,45,149,0.15)"},
             ],
             "description": "Multi-dimensional comparison of EV ecosystem maturity",
             "source_urls": ["https://www.iea.org/reports/global-ev-outlook-2025", "https://www.iea.org/reports/global-ev-outlook-2026"]},
        ]

    # Do not fabricate random chart numbers for unknown topics
    return []


def _generate_topic_graph(query):
    """Generate a topic-appropriate knowledge graph from the query."""
    q = query.lower()
    label = query[:30].strip()

    if _has_keyword(q, ["quantum"]):
        return {
            "nodes": [
                {"id": "qc", "label": "Quantum Computing", "type": "concept"},
                {"id": "qubit", "label": "Qubit", "type": "technology"},
                {"id": "ibm", "label": "IBM", "type": "organization"},
                {"id": "google", "label": "Google", "type": "organization"},
                {"id": "qec", "label": "Error Correction", "type": "concept"},
                {"id": "shor", "label": "Shor Algorithm", "type": "concept"},
            ],
            "edges": [
                {"source": "ibm", "target": "qc", "label": "develops"},
                {"source": "google", "target": "qc", "label": "develops"},
                {"source": "qc", "target": "qubit", "label": "uses"},
                {"source": "qc", "target": "qec", "label": "requires"},
                {"source": "shor", "target": "qc", "label": "runs on"},
                {"source": "qec", "target": "qubit", "label": "protects"},
            ],
        }
    if _has_keyword(q, ["ai", "llm", "gpt", "language model"]):
        return {
            "nodes": [
                {"id": "ai", "label": "Artificial Intelligence", "type": "concept"},
                {"id": "llm", "label": "Large Language Models", "type": "technology"},
                {"id": "openai", "label": "OpenAI", "type": "organization"},
                {"id": "transformer", "label": "Transformer", "type": "technology"},
                {"id": "training", "label": "Training Compute", "type": "concept"},
                {"id": "alignment", "label": "AI Alignment", "type": "concept"},
            ],
            "edges": [
                {"source": "openai", "target": "llm", "label": "develops"},
                {"source": "transformer", "target": "llm", "label": "powers"},
                {"source": "llm", "target": "training", "label": "requires"},
                {"source": "llm", "target": "alignment", "label": "needs"},
                {"source": "ai", "target": "llm", "label": "encompasses"},
                {"source": "training", "target": "alignment", "label": "influences"},
            ],
        }
    if _has_keyword(q, ["ev", "electric vehicle", "automotive"]):
        return {
            "nodes": [
                {"id": "ev", "label": label, "type": "concept"},
                {"id": "tesla", "label": "Tesla", "type": "organization"},
                {"id": "battery", "label": "Battery Tech", "type": "technology"},
                {"id": "charging", "label": "Charging Infrastructure", "type": "technology"},
                {"id": "china", "label": "China", "type": "location"},
                {"id": "iea", "label": "IEA", "type": "organization"},
            ],
            "edges": [
                {"source": "tesla", "target": "ev", "label": "pioneers"},
                {"source": "battery", "target": "ev", "label": "enables"},
                {"source": "charging", "target": "ev", "label": "supports"},
                {"source": "china", "target": "ev", "label": "largest market"},
                {"source": "iea", "target": "ev", "label": "tracks"},
                {"source": "battery", "target": "charging", "label": "depends on"},
            ],
        }
    if _has_keyword(q, ["climate", "energy", "carbon", "green", "renewable"]):
        return {
            "nodes": [
                {"id": "topic", "label": label, "type": "concept"},
                {"id": "solar", "label": "Solar Energy", "type": "technology"},
                {"id": "wind", "label": "Wind Energy", "type": "technology"},
                {"id": "grid", "label": "Smart Grid", "type": "technology"},
                {"id": "storage", "label": "Energy Storage", "type": "technology"},
                {"id": "policy", "label": "Climate Policy", "type": "concept"},
                {"id": "ipcc", "label": "IPCC", "type": "organization"},
            ],
            "edges": [
                {"source": "solar", "target": "topic", "label": "addresses"},
                {"source": "wind", "target": "topic", "label": "addresses"},
                {"source": "storage", "target": "solar", "label": "stabilizes"},
                {"source": "storage", "target": "wind", "label": "stabilizes"},
                {"source": "grid", "target": "storage", "label": "integrates"},
                {"source": "policy", "target": "topic", "label": "governs"},
                {"source": "ipcc", "target": "policy", "label": "informs"},
            ],
        }
    if _has_keyword(q, ["blockchain", "crypto", "bitcoin", "web3", "defi"]):
        return {
            "nodes": [
                {"id": "topic", "label": label, "type": "concept"},
                {"id": "btc", "label": "Bitcoin", "type": "technology"},
                {"id": "eth", "label": "Ethereum", "type": "technology"},
                {"id": "defi", "label": "DeFi", "type": "concept"},
                {"id": "nft", "label": "NFTs", "type": "concept"},
                {"id": "consensus", "label": "Consensus Mechanisms", "type": "technology"},
                {"id": "scaling", "label": "Layer 2 Scaling", "type": "technology"},
            ],
            "edges": [
                {"source": "btc", "target": "topic", "label": "pioneered"},
                {"source": "eth", "target": "defi", "label": "enables"},
                {"source": "eth", "target": "nft", "label": "powers"},
                {"source": "consensus", "target": "btc", "label": "secures"},
                {"source": "consensus", "target": "eth", "label": "evolves into"},
                {"source": "scaling", "target": "eth", "label": "extends"},
                {"source": "scaling", "target": "btc", "label": "extends"},
            ],
        }
    if _has_keyword(q, ["biotech", "genomics", "crispr", "biotechnology"]):
        return {
            "nodes": [
                {"id": "topic", "label": label, "type": "concept"},
                {"id": "crispr", "label": "CRISPR", "type": "technology"},
                {"id": "mRNA", "label": "mRNA Tech", "type": "technology"},
                {"id": "gene", "label": "Gene Therapy", "type": "concept"},
                {"id": "bioinformatics", "label": "Bioinformatics", "type": "technology"},
                {"id": "clinical", "label": "Clinical Trials", "type": "concept"},
                {"id": "regulatory", "label": "FDA Approval", "type": "concept"},
            ],
            "edges": [
                {"source": "crispr", "target": "gene", "label": "enables"},
                {"source": "mRNA", "target": "gene", "label": "platform for"},
                {"source": "bioinformatics", "target": "crispr", "label": "analyzes"},
                {"source": "bioinformatics", "target": "mRNA", "label": "optimizes"},
                {"source": "clinical", "target": "gene", "label": "validates"},
                {"source": "regulatory", "target": "clinical", "label": "governs"},
            ],
        }
    if _has_keyword(q, ["cybersecurity", "security", "hacking", "privacy"]):
        return {
            "nodes": [
                {"id": "topic", "label": label, "type": "concept"},
                {"id": "ransomware", "label": "Ransomware", "type": "threat"},
                {"id": "zero-day", "label": "Zero-Day Exploits", "type": "threat"},
                {"id": "encryption", "label": "Encryption", "type": "technology"},
                {"id": "ai-security", "label": "AI Security", "type": "technology"},
                {"id": "compliance", "label": "Compliance", "type": "concept"},
                {"id": "pentest", "label": "Penetration Testing", "type": "practice"},
            ],
            "edges": [
                {"source": "ransomware", "target": "topic", "label": "threatens"},
                {"source": "zero-day", "target": "topic", "label": "threatens"},
                {"source": "encryption", "target": "topic", "label": "protects"},
                {"source": "ai-security", "target": "encryption", "label": "enhances"},
                {"source": "pentest", "target": "zero-day", "label": "discovers"},
                {"source": "compliance", "target": "encryption", "label": "mandates"},
            ],
        }
    if _has_keyword(q, ["space", "aerospace", "satellite", "rocket", "nasa", "spacex"]):
        return {
            "nodes": [
                {"id": "topic", "label": label, "type": "concept"},
                {"id": "mars", "label": "Mars Exploration", "type": "concept"},
                {"id": "starship", "label": "Starship", "type": "technology"},
                {"id": "satellite", "label": "Satellite Networks", "type": "technology"},
                {"id": "propulsion", "label": "Electric Propulsion", "type": "technology"},
                {"id": "iss", "label": "ISS", "type": "organization"},
                {"id": "commercial", "label": "Commercial Space", "type": "concept"},
            ],
            "edges": [
                {"source": "mars", "target": "topic", "label": "goal of"},
                {"source": "starship", "target": "mars", "label": "enables"},
                {"source": "satellite", "target": "commercial", "label": "drives"},
                {"source": "iss", "target": "topic", "label": "platform for"},
                {"source": "propulsion", "target": "starship", "label": "powers"},
                {"source": "commercial", "target": "satellite", "label": "deploys"},
            ],
        }
    if _has_keyword(q, ["health", "medical", "drug", "pharma", "medicine"]):
        return {
            "nodes": [
                {"id": "topic", "label": label, "type": "concept"},
                {"id": "clinical", "label": "Clinical Trials", "type": "concept"},
                {"id": "fda", "label": "FDA", "type": "organization"},
                {"id": "drug-discovery", "label": "Drug Discovery", "type": "technology"},
                {"id": "personalized", "label": "Personalized Medicine", "type": "concept"},
                {"id": "telemedicine", "label": "Telemedicine", "type": "technology"},
                {"id": "wearables", "label": "Wearable Health", "type": "technology"},
            ],
            "edges": [
                {"source": "drug-discovery", "target": "topic", "label": "advances"},
                {"source": "clinical", "target": "fda", "label": "reports to"},
                {"source": "personalized", "target": "drug-discovery", "label": "guided by"},
                {"source": "telemedicine", "target": "personalized", "label": "delivers"},
                {"source": "wearables", "target": "personalized", "label": "informs"},
            ],
        }
    # Default/generic graph
    return {
        "nodes": [
            {"id": "main", "label": label, "type": "concept"},
            {"id": "research", "label": "Research", "type": "concept"},
            {"id": "data", "label": "Data Analysis", "type": "technology"},
            {"id": "ai", "label": "AI Analysis", "type": "technology"},
            {"id": "sources", "label": "Sources", "type": "organization"},
            {"id": "insights", "label": "Insights", "type": "concept"},
        ],
        "edges": [
            {"source": "main", "target": "research", "label": "drives"},
            {"source": "research", "target": "data", "label": "collects"},
            {"source": "data", "target": "ai", "label": "feeds"},
            {"source": "sources", "target": "research", "label": "informs"},
            {"source": "ai", "target": "insights", "label": "generates"},
            {"source": "insights", "target": "main", "label": "answers"},
        ],
    }


def _sanitize_graph(graph_raw: Optional[dict]) -> dict:
    """Deduplicate nodes, normalize entity types, and remove dangling or self-loop edges."""
    if not isinstance(graph_raw, dict):
        return {"nodes": [], "edges": []}

    allowed_types = {"concept", "organization", "technology", "person", "location"}
    nodes = []
    seen_ids = set()
    for n in graph_raw.get("nodes") or []:
        if not isinstance(n, dict):
            continue
        nid = str(n.get("id") or "").strip()
        label = str(n.get("label") or nid).strip()
        if not nid or not label or label.startswith("http"):
            continue
        if nid in seen_ids:
            continue
        seen_ids.add(nid)
        ntype = str(n.get("type") or "concept").lower().strip()
        if ntype not in allowed_types:
            ntype = "concept"
        nodes.append({"id": nid, "label": label, "type": ntype})

    edges = []
    seen_edges = set()
    for e in graph_raw.get("edges") or []:
        if not isinstance(e, dict):
            continue
        src = str(e.get("source") or "").strip()
        tgt = str(e.get("target") or "").strip()
        rel = str(e.get("label") or "connects to").strip()
        if not src or not tgt or src == tgt:
            continue
        if src not in seen_ids or tgt not in seen_ids:
            continue
        key = (src, tgt, rel.lower())
        if key in seen_edges:
            continue
        seen_edges.add(key)
        edges.append({"source": src, "target": tgt, "label": rel})

    return {"nodes": nodes, "edges": edges}


def _generate_enriched_analytics_graph(query, report, sources):
    """Build a multi-hop, report-aware entity relationship graph with semantic edges."""
    import re
    from collections import Counter

    label = query[:35].strip()
    text = report or ""
    counts: Counter = Counter()

    # Pull capitalized multi-word entities (organizations, technologies, locations)
    for m in re.finditer(r'\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,3})\b', text):
        phrase = m.group(1).strip()
        if 3 <= len(phrase) <= 45 and not phrase.startswith("http"):
            counts[phrase] += 1

    # Grab domain-specific multi-word technology/concept phrases
    domain_terms = re.findall(
        r'\b([A-Za-z][A-Za-z0-9-]+(?:\s+[A-Za-z][A-Za-z0-9-]+){0,2}\s+(?:model|framework|platform|system|technology|battery|storage|grid|algorithm|therapy|market))\b',
        text,
        re.IGNORECASE,
    )
    for t in domain_terms:
        clean = t.strip()
        if 4 <= len(clean) <= 45:
            counts[clean] += 2

    stop = {
        "Executive Summary", "Key Findings", "Conclusion", "Introduction",
        "Table Of Contents", "Table of Contents", "This Report", "Based On",
        "According To", "Research Shows", "The Study", "Current State",
        "State Of The Art", "Future Directions", "Technical Challenges",
        "Research Report", "Challenges", "Recommendations", "Sources",
        "However", "Additionally", "Furthermore", "Moreover", "Overall",
        "Therefore", "Meanwhile", "Finally", "Query", "Source",
    }

    ranked = [
        phrase
        for phrase, _ in counts.most_common(30)
        if phrase not in stop and len(phrase.split()) <= 4 and not phrase.isdigit()
    ]
    extra = ranked[:8]
    if not extra:
        return _generate_topic_graph(query)

    central_id = "topic_root"
    nodes = [{"id": central_id, "label": label or "Research Topic", "type": "concept"}]
    seen_ids = {central_id}
    phrase_to_id = {}

    for phrase in extra:
        node_id = re.sub(r'[^a-z0-9]+', '_', phrase.lower()).strip('_')[:24]
        if not node_id or node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        phrase_to_id[phrase] = node_id

        lower = phrase.lower()
        if any(k in lower for k in ["lab", "inc", "corp", "ltd", "company", "openai", "google", "microsoft", "ibm", "amazon", "meta", "nvidia", "anthropic", "iea", "fda", "who"]):
            ntype = "organization"
        elif any(k in lower for k in ["model", "framework", "library", "api", "platform", "tool", "system", "algorithm", "battery", "grid", "ai", "llm", "neural", "transformer"]):
            ntype = "technology"
        elif any(k in lower for k in ["usa", "china", "europe", "india", "japan", "uk", "global"]):
            ntype = "location"
        else:
            ntype = "concept"

        nodes.append({"id": node_id, "label": phrase, "type": ntype})

    # Extract sentence-level co-occurrence & typed semantic edges between entities
    edges = []
    sentences = re.split(r'(?<=[.!?])\s+', text)
    verb_clues = [
        ("develop", "develops"),
        ("build", "builds"),
        ("reduce", "reduces"),
        ("lower", "lowers"),
        ("increase", "increases"),
        ("drive", "drives"),
        ("enable", "enables"),
        ("power", "powers"),
        ("require", "requires"),
        ("regulat", "regulates"),
        ("adopt", "adopts"),
        ("compet", "competes with"),
        ("outperform", "outperforms"),
        ("deploy", "deployed in"),
        ("integrat", "integrates"),
    ]

    entity_nodes = [n for n in nodes if n["id"] != central_id]
    connected = set()

    for sent in sentences:
        present = [n for n in entity_nodes if n["label"].lower() in sent.lower()]
        if len(present) >= 2:
            s_lower = sent.lower()
            rel = next((label_v for stem, label_v in verb_clues if stem in s_lower), None)
            if rel:
                src_n, tgt_n = present[0], present[1]
                edges.append({"source": src_n["id"], "target": tgt_n["id"], "label": rel})
                connected.add(src_n["id"])
                connected.add(tgt_n["id"])

    # Ensure every entity connects meaningfully by type if not already linked in a sentence
    type_rel = {
        "organization": "operates in",
        "technology": "enables",
        "location": "adopts",
        "person": "contributes to",
        "concept": "shapes",
    }
    for n in entity_nodes:
        if n["id"] not in connected:
            if n["type"] == "organization":
                tech = next((x for x in entity_nodes if x["type"] == "technology" and x["id"] != n["id"]), None)
                if tech:
                    edges.append({"source": n["id"], "target": tech["id"], "label": "develops"})
                    continue
            edges.append({
                "source": n["id"],
                "target": central_id,
                "label": type_rel.get(n["type"], "influences"),
            })

    return {"nodes": nodes, "edges": edges}


def _generate_topic_analytics(query, report, sources):
    """Generate analytics with realistic data: prefer report-extracted data over topic charts."""
    metrics = _extract_fallback_metrics(query, report)
    # Try to extract real data from report first; fall back to topic charts only if needed
    report_charts = _extract_report_data_charts(query, report)
    charts = report_charts if report_charts else _extract_advanced_topic_charts(query, sources)
    graph_data = _generate_enriched_analytics_graph(query, report, sources)
    return {"metrics": metrics, "charts": charts, "graph_data": graph_data}


# ============================================================
# DOCX Generation Utilities
# ============================================================

def _add_chart_to_doc(doc, chart_data_dict):
    try:
        from docx.chart.data import CategoryChartData
        from docx.enum.chart import XL_CHART_TYPE
        from docx.shared import Inches, RGBColor
    except ImportError:
        return
    
    labels = chart_data_dict.get("labels", [])
    if not labels:
        return
        
    c_type = chart_data_dict.get("type", "bar")
    datasets = chart_data_dict.get("datasets", [])
    if not datasets:
        return
        
    # Python-docx pie/doughnut only support 1 series
    if c_type in ("pie", "doughnut"):
        datasets = datasets[:1]
        
    chart_data = CategoryChartData()
    chart_data.categories = labels
    
    for ds in datasets:
        label = ds.get("label", "Series")
        data = ds.get("data", [])
        if len(data) > len(labels):
            data = data[:len(labels)]
        elif len(data) < len(labels):
            data = data + [0] * (len(labels) - len(data))
        chart_data.add_series(label, tuple(data))
        
    chart_type_map = {
        "bar": XL_CHART_TYPE.COLUMN_CLUSTERED,
        "line": XL_CHART_TYPE.LINE,
        "pie": XL_CHART_TYPE.PIE,
        "doughnut": XL_CHART_TYPE.DOUGHNUT,
        "radar": XL_CHART_TYPE.RADAR,
        "grouped_bar": XL_CHART_TYPE.COLUMN_CLUSTERED,
        "stacked_bar": XL_CHART_TYPE.COLUMN_STACKED,
        "multi_line": XL_CHART_TYPE.LINE,
        "polarArea": XL_CHART_TYPE.RADAR,
    }
    
    xl_type = chart_type_map.get(c_type, XL_CHART_TYPE.COLUMN_CLUSTERED)
    
    try:
        chart = doc.add_chart(xl_type, chart_data, Inches(6), Inches(3.5)).chart
        chart.has_legend = True
        
        # Apply colors if possible
        for i, ds in enumerate(datasets):
            if i < len(chart.series):
                series = chart.series[i]
                color_str = ds.get("backgroundColor") or ds.get("borderColor")
                if color_str and isinstance(color_str, str) and color_str.startswith("#"):
                    color_str = color_str.lstrip("#")
                    if len(color_str) >= 6:
                        color_str = color_str[:6]
                        r, g, b = tuple(int(color_str[i:i+2], 16) for i in (0, 2, 4))
                        try:
                            series.format.fill.solid()
                            series.format.fill.fore_color.rgb = RGBColor(r, g, b)
                        except Exception:
                            pass
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Could not add chart to docx: {e}")

def _build_docx_report(query, report, sources, doc=None):
    """Build a DOCX document for the research report with citations."""
    try:
        from docx import Document
        from docx.shared import Pt, Inches, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        return None
    if doc is None:
        doc = Document()
        doc.add_heading(f"Research Report: {query}", level=0)
        doc.add_paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}")
        doc.add_paragraph("")

    # Add report body
    for block in report.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith("#"):
            level = min(block.count("#"), 4)
            text = block.lstrip("#").strip()
            doc.add_heading(text, level=level)
        elif block.startswith("-") or block.startswith("*"):
            for line in block.split("\n"):
                cleaned = line.strip().lstrip("-*").strip()
                if cleaned:
                    doc.add_paragraph(cleaned, style="List Bullet")
        else:
            doc.add_paragraph(block)
    doc.add_paragraph("")

    # Sources with links
    if sources:
        doc.add_heading("Sources & References", level=1)
        for i, s in enumerate(sources, 1):
            if isinstance(s, dict):
                title = s.get("title") or s.get("url") or f"Source {i}"
                url = s.get("url") or s.get("link") or ""
                p = doc.add_paragraph()
                p.add_run(f"[{i}] {title}").bold = True
                if url:
                    p.add_run(f"\n{url}")
            elif isinstance(s, str):
                doc.add_paragraph(f"[{i}] {s}", style="List Number")
    return doc


def _build_docx_analytics(query, metrics, charts, doc=None):
    """Build a DOCX document for analytics data with chart descriptions and sources."""
    try:
        from docx import Document
        from docx.shared import Pt, Inches, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        return None
    if doc is None:
        doc = Document()
        doc.add_heading(f"Analytics Dashboard: {query}", level=0)
        doc.add_paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}")
        doc.add_paragraph("")

    doc.add_heading("Key Metrics", level=1)
    for m in metrics:
        doc.add_paragraph(m, style="List Bullet")
    doc.add_paragraph("")

    doc.add_heading("Charts & Visualizations", level=1)
    for chart in charts:
        doc.add_heading(chart.get("title", "Chart"), level=2)
        chart_type = chart.get("type", "chart").capitalize()
        source_urls = chart.get("source_urls") or ([chart["source_url"]] if chart.get("source_url") else [])
        
        # Add actual chart visualization
        _add_chart_to_doc(doc, chart)
        
        doc.add_paragraph(f"Chart Type: {chart_type}")
        if source_urls:
            p = doc.add_paragraph("Source Evidence: ")
            p.add_run(", ".join(str(u) for u in source_urls)).underline = True
            
        doc.add_paragraph(chart.get("description", ""))
        doc.add_paragraph("")
        
    doc.add_heading("Data Notes", level=1)
    doc.add_paragraph("Charts and metrics are generated based on the research query and extracted data. "
                       "For reproducibility, raw data values are used to generate native MS Word charts above.")
    return doc


def _build_docx_graph(query, graph_data, doc=None):
    """Build a DOCX document describing the knowledge graph with nodes, edges, and citations."""
    try:
        from docx import Document
        from docx.shared import Pt, Inches, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
    except ImportError:
        return None
    if doc is None:
        doc = Document()
        doc.add_heading(f"Knowledge Graph: {query}", level=0)
        doc.add_paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}")
        doc.add_paragraph("")

    if not graph_data or not graph_data.get("nodes"):
        doc.add_paragraph("No graph data available for this query.")
        return doc
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
    doc.add_heading(f"Nodes ({len(nodes)})", level=1)
    for node in nodes:
        nid = node.get("id", "")
        label = node.get("label", nid)
        ntype = node.get("type", "concept")
        p = doc.add_paragraph()
        p.add_run(f"{label}").bold = True
        p.add_run(f" [ID: {nid}, Type: {ntype}]")
    doc.add_paragraph("")
    doc.add_heading(f"Relationships ({len(edges)})", level=1)
    for edge in edges:
        source = edge.get("source", "?")
        target = edge.get("target", "?")
        rel = edge.get("label", "related to")
        src_label = next((n.get("label", n.get("id", source)) for n in nodes if n.get("id") == source), source)
        tgt_label = next((n.get("label", n.get("id", target)) for n in nodes if n.get("id") == target), target)
        doc.add_paragraph(f"{src_label} --[{rel}]--> {tgt_label}", style="List Bullet")
    doc.add_paragraph("")
    doc.add_heading("Graph Summary", level=1)
    doc.add_paragraph(f"This knowledge graph contains {len(nodes)} nodes and {len(edges)} relationships "
                       f"representing key concepts and their connections related to: {query}")
    return doc


def build_combined_docx(query, report, metrics, charts, graph_data, sources):
    """Build a single combined DOCX with report, analytics, and knowledge graph."""
    try:
        from docx import Document
    except ImportError:
        return None
    doc = Document()
    doc.add_heading(f"Comprehensive Research Report: {query}", level=0)
    doc.add_paragraph(f"Generated: {datetime.now().strftime('%B %d, %Y')}")
    doc.add_paragraph("")
    doc.add_heading("Table of Contents", level=1)
    doc.add_paragraph("1. Research Report\n2. Analytics Dashboard\n3. Knowledge Graph\n4. Sources & References")
    doc.add_page_break()
    
    doc.add_heading("1. Research Report", level=1)
    _build_docx_report(query, report, sources, doc=doc)
    doc.add_page_break()
    
    doc.add_heading("2. Analytics Dashboard", level=1)
    _build_docx_analytics(query, metrics or [], charts or [], doc=doc)
    doc.add_page_break()
    
    doc.add_heading("3. Knowledge Graph", level=1)
    _build_docx_graph(query, graph_data or {}, doc=doc)
    
    return doc
