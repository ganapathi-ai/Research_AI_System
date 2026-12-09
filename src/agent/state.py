"""
state.py — LangGraph shared state definition.

Every node in the graph reads from and writes to this state.
Using TypedDict so LangGraph can properly manage state updates.
"""

import operator
from typing import TypedDict, Annotated, List, Optional, Sequence
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    """
    The shared state passed between all nodes in the LangGraph.

    Fields:
        messages        : Full conversation history (auto-merged via operator.add)
        research_query  : The current user question being processed
        route_decision  : Where to look — "web_search" | "documents" | "both" | "direct"
        route_reasoning : Why the router chose that path (for UI display)
        web_results     : Raw results from Tavily web search
        rag_results     : Raw results from ChromaDB document search
        final_report    : The structured final answer from the LLM
        sources         : List of source URLs or document names used
        has_documents   : Whether the user has uploaded any PDFs
        error           : Any error message (None if no error)
        current_step    : Human-readable description of current action (for UI)
    """

    messages: Annotated[Sequence[BaseMessage], operator.add]
    research_query: str
    route_decision: Optional[str]
    route_reasoning: Optional[str]
    web_results: Optional[str]
    rag_results: Optional[str]
    final_report: Optional[str]
    sources: List[str]
    has_documents: bool
    error: Optional[str]
    current_step: Optional[str]
    graph_data: Optional[dict]
    metrics: Optional[List[str]]
    charts: Optional[List[dict]]
