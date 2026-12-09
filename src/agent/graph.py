"""
graph.py — LangGraph agent graph compilation.

Defines the complete agentic workflow:

  START
    │
    ▼
  route_question  ──────────────────────────────────────┐
    │                                                    │
    ├─── route = "web_search" ──► web_search_node ──────►│
    │                                                    │
    ├─── route = "documents"  ──► rag_search_node ──────►│
    │                                                    │
    ├─── route = "both"       ──► web_search_node        │
    │                               │                   │
    │                               ▼                   │
    │                          rag_search_node ─────────►│
    │                                                    │
    └─── route = "direct"  ─────────────────────────────►│
                                                         │
                                                         ▼
                                               generate_report_node
                                                         │
                                                         ▼
                                                        END

Memory: LangGraph MemorySaver keeps conversation history per thread_id.
This implements the stateful agent from Module 3.
"""

import logging
import functools
from typing import Optional, Literal

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from src.agent.state import AgentState
from src.agent.nodes import (
    route_question,
    web_search_node,
    rag_search_node,
    generate_report_node,
)

logger = logging.getLogger(__name__)


# Shared checkpointer across graph rebuilds so thread_id history survives document uploads/clears
_shared_memory = MemorySaver()


def build_graph(collection=None):
    """
    Compile the LangGraph research agent workflow.

    Args:
        collection: Optional ChromaDB collection for RAG.
                    If None, document search will be disabled.

    Returns:
        A compiled LangGraph that can be invoked or streamed.
    """

    # ── Bind collection to rag_search_node via closure ────────────────────────
    def rag_node_with_store(state: AgentState):
        return rag_search_node(state, collection=collection)

    # ── Build the graph ───────────────────────────────────────────────────────
    workflow = StateGraph(AgentState)

    # Add all nodes
    workflow.add_node("route_question", route_question)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("rag_search", rag_node_with_store)
    workflow.add_node("generate_report", generate_report_node)

    # Entry point
    workflow.add_edge(START, "route_question")

    # ── Conditional routing after route_question ──────────────────────────────
    def decide_next_step(state: AgentState) -> Literal[
        "web_search", "rag_search", "both_web_first", "generate_report"
    ]:
        """Router function — determines which node to visit next."""
        route = state.get("route_decision", "direct")

        if route == "web_search":
            return "web_search"
        elif route == "documents":
            return "rag_search"
        elif route == "both":
            return "both_web_first"  # Web first, then RAG
        else:  # "direct"
            return "generate_report"

    workflow.add_conditional_edges(
        "route_question",
        decide_next_step,
        {
            "web_search": "web_search",
            "rag_search": "rag_search",
            "both_web_first": "web_search",   # "both" starts with web search
            "generate_report": "generate_report",
        },
    )

    # ── After web search ──────────────────────────────────────────────────────
    def after_web_search(state: AgentState) -> Literal["rag_search", "generate_report"]:
        """After web search, do RAG if route is 'both', else generate report."""
        if state.get("route_decision") == "both":
            return "rag_search"
        return "generate_report"

    workflow.add_conditional_edges(
        "web_search",
        after_web_search,
        {
            "rag_search": "rag_search",
            "generate_report": "generate_report",
        },
    )

    # ── After RAG search → always generate report ─────────────────────────────
    workflow.add_edge("rag_search", "generate_report")

    # ── After report → END ────────────────────────────────────────────────────
    workflow.add_edge("generate_report", END)

    # ── Memory: shared MemorySaver keeps conversation history across messages ──
    # Each conversation is identified by a "thread_id" passed in config.
    # This implements the stateful agent from Module 3.
    compiled = workflow.compile(checkpointer=_shared_memory)

    logger.info("LangGraph research agent compiled successfully.")
    return compiled


# ── Bounded graph cache ───────────────────────────────────────────────────────
# Rebuilt when the vectorstore changes (new PDFs uploaded).
_graph_cache: dict = {}
_MAX_GRAPH_CACHE = 4


def get_graph(collection=None):
    """
    Get a compiled graph, caching by collection identity.
    Rebuilt when the collection changes (new PDFs uploaded).
    """
    cache_key = id(collection) if collection is not None else "no_docs"

    if cache_key not in _graph_cache:
        if len(_graph_cache) >= _MAX_GRAPH_CACHE:
            _graph_cache.clear()
        logger.info(f"Building new graph (collection: {cache_key})")
        _graph_cache[cache_key] = build_graph(collection=collection)

    return _graph_cache[cache_key]
