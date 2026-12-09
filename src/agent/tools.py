"""
tools.py — Agent tools for web search and document retrieval.

These tools are registered with the LangGraph agent so the LLM can
decide when to call them. Each tool has a clear docstring that tells
the LLM what it does and when to use it.
"""

import logging
from typing import Optional, TYPE_CHECKING, List, Dict
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool

from src.utils.config import config

if TYPE_CHECKING:
    from langchain_community.vectorstores import Chroma

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Web Search Tool (Tavily)
# ─────────────────────────────────────────────────────────────────────────────

def get_web_search_tool(max_results: int = 5, include_domains: Optional[list] = None) -> Optional[TavilySearchResults]:
    """
    Create a Tavily web search tool.
    Returns None if TAVILY_API_KEY is not configured.
    """
    if not config.has_tavily:
        logger.warning("Tavily API key not found — web search disabled.")
        return None

    kwargs = {
        "max_results": max_results,
        "api_key": config.tavily_api_key,
        "search_depth": "advanced",    # Use advanced search for better results
        "include_raw_content": False,  # Save tokens by using summaries
        "include_images": False,
    }
    if include_domains:
        kwargs["include_domains"] = include_domains

    return TavilySearchResults(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Document Search Tool (ChromaDB RAG)
# ─────────────────────────────────────────────────────────────────────────────

def create_rag_tool(vectorstore: "Chroma"):
    """
    Create a RAG document search tool bound to the given vectorstore.

    This is a factory function because the vectorstore is created
    at runtime (after users upload PDFs).

    Args:
        vectorstore: The ChromaDB store containing uploaded documents.

    Returns:
        A LangChain tool that searches the documents.
    """
    from src.rag.vectorstore import search_documents

    @tool
    def search_uploaded_documents(query: str) -> str:
        """
        Search through the user's uploaded PDF documents to find relevant information.

        Use this tool when:
        - The user asks about content from their uploaded files
        - The question refers to specific documents, reports, or papers
        - You need domain-specific or private information not on the web

        Args:
            query: The search query to find relevant document sections.

        Returns:
            Relevant text excerpts from uploaded documents with source citations.
        """
        docs = search_documents(query, vectorstore, k=5)

        if not docs:
            return "No relevant information found in uploaded documents."

        results = []
        for i, doc in enumerate(docs, start=1):
            source = doc.get("metadata", {}).get("source", "Unknown")
            content = doc.get("document", "")
            results.append(f"[Document {i} — {source}]\n{content}\n")

        return "\n---\n".join(results)

    return search_uploaded_documents


def format_web_results(raw_results: list) -> str:
    """
    Format raw Tavily search results into clean, readable text.

    Args:
        raw_results: List of dicts from TavilySearchResults

    Returns:
        Formatted string with titles, URLs and content snippets.
    """
    if not raw_results:
        return "No web search results found."

    formatted = []
    for i, result in enumerate(raw_results, start=1):
        title = result.get("title", "No title")
        url = result.get("url", "")
        content = result.get("content", "")
        formatted.append(
            f"[Source {i}] {title}\n"
            f"URL: {url}\n"
            f"Content Snippet: {content}\n"
        )

    return "\n---\n".join(formatted)

def _is_safe_public_url(url: str) -> bool:
    """Validate URL scheme and ensure resolved IP is a public address (SSRF protection)."""
    import ipaddress
    import socket
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        hostname = parsed.hostname
        if hostname.lower() in ("localhost", "localhost.localdomain"):
            return False
        for family, _, _, _, sockaddr in socket.getaddrinfo(hostname, None):
            ip_str = sockaddr[0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
                or ip_obj.is_unspecified
            ):
                return False
        return True
    except Exception:
        return False


def scrape_urls(urls: list, max_chars_per_url: int = 3000) -> str:
    """Scrape the full text of the given public URLs, returning concatenated content."""
    scraped_content = []

    for url in urls[:8]:  # Top 8 URLs for rich multi-source context
        if not isinstance(url, str) or not _is_safe_public_url(url):
            logger.warning(f"Skipping unsafe or invalid URL: {url}")
            continue
        text = ""
        # 1. Try Firecrawl first if configured
        if config.has_firecrawl:
            try:
                import requests as _req
                headers = {
                    "Authorization": f"Bearer {config.firecrawl_api_key}",
                    "Content-Type": "application/json"
                }
                payload = {"url": url, "formats": ["markdown"]}
                res = _req.post("https://api.firecrawl.dev/v1/scrape", headers=headers, json=payload, timeout=20)
                if res.status_code == 200:
                    data = res.json()
                    if data.get("success") and "markdown" in data.get("data", {}):
                        text = data["data"]["markdown"][:max_chars_per_url]
                        scraped_content.append(f"--- Full Text from {url} (via Firecrawl) ---\n{text}\n")
                        continue
            except Exception as e:
                logger.warning(f"Firecrawl failed for {url}: {e}, falling back to BeautifulSoup.")

        # 2. Fallback to BeautifulSoup
        try:
            import requests as _req
            from bs4 import BeautifulSoup
            res = _req.get(
                url,
                timeout=10,
                allow_redirects=False,
                headers={"User-Agent": "ResearchAgent/1.0"},
            )
            if res.status_code == 200:
                soup = BeautifulSoup(res.content, "html.parser")
                for script in soup(["script", "style"]):
                    script.extract()
                text = soup.get_text(separator=' ')
                lines = (line.strip() for line in text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = ' '.join(chunk for chunk in chunks if chunk)
                text = text[:max_chars_per_url]
                scraped_content.append(f"--- Full Text from {url} ---\n{text}\n")
        except Exception:
            pass

    return "\n".join(scraped_content)


def extract_numeric_evidence(text: str, max_items: int = 40) -> List[dict]:
    """
    Scan text for quantitative data points.
    Returns a list of {value, unit, context, source_fragment} dicts.
    """
    import re

    evidence = []
    # Patterns: numbers with % / billions / millions / B / M / x / +
    number_pattern = re.compile(
        r'(?P<value>\d+(?:\.\d+)?)\s*'
        r'(?P<unit>(?:%|percent|million|billion|trillion|M|B|T|bn|x|\+|bpm|Hz|GHz|MW|GW|kW|km|mi|kg|tons|°C|F|ms|seconds|minutes|hours|days|weeks|months|years|students|users|cases|people|homes|companies|countries|devices|vehicles|units|dollars|\$)?)',
        re.IGNORECASE
    )

    for m in number_pattern.finditer(text):
        val = float(m.group("value"))
        unit = (m.group("unit") or "").strip()
        start = max(0, m.start() - 120)
        end = min(len(text), m.end() + 80)
        context = text[start:end].replace('\n', ' ').strip()
        # deduplicate by value+unit within a 20-char window
        key = f"{val}{unit}"
        if not any(abs(e["value"] - val) < 0.01 and e["unit"] == unit for e in evidence):
            evidence.append({
                "value": val,
                "unit": unit,
                "context": context,
            })
        if len(evidence) >= max_items:
            break

    return evidence


def scrape_urls_legacy(urls: list) -> str:
    """Legacy wrapper kept for backwards compatibility."""
    return scrape_urls(urls, max_chars_per_url=800)


def search_kaggle_datasets(query: str, max_results: int = 3) -> str:
    """
    Search Kaggle for datasets matching the query.
    Returns a formatted string containing dataset titles and descriptions.
    """
    if not config.has_kaggle:
        logger.warning("Kaggle credentials not found — Kaggle search disabled.")
        return "No Kaggle datasets available (credentials missing)."

    import requests
    from requests.auth import HTTPBasicAuth
    import urllib.parse

    encoded_query = urllib.parse.quote(query)
    url = f"https://www.kaggle.com/api/v1/datasets/list?search={encoded_query}&sortBy=votes&size={max_results}"

    try:
        res = requests.get(
            url,
            auth=HTTPBasicAuth(config.kaggle_username, config.kaggle_key),
            timeout=10
        )
        if res.ok:
            data = res.json()
            if not data:
                return "No matching Kaggle datasets found."
            
            results = []
            for i, d in enumerate(data, 1):
                title = d.get('title', 'Unknown Title')
                subtitle = d.get('subtitle', '')
                url_path = d.get('url', '')
                results.append(f"[Kaggle Dataset {i}] {title}\nURL: {url_path}\nDescription: {subtitle}")
                
            return "\n\n".join(results)
        else:
            logger.error(f"Kaggle API error: {res.status_code} - {res.text[:200]}")
            return "Failed to fetch Kaggle datasets due to API error."
    except Exception as e:
        logger.error(f"Kaggle request exception: {e}")
        return "Failed to fetch Kaggle datasets due to network error."


