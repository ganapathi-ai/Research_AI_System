"""
router.py — LLM Provider with automatic fallback.

Priority order:
  1. Groq       — openai/gpt-oss-120b (with 20b and qwen3.6-27b fallbacks)
  2. OpenRouter — nvidia/nemotron-3-super-120b-a12b:free (and free fallbacks)

If Groq hits rate limits or is unavailable, automatically switches
to OpenRouter without any user action needed.
"""

import logging
from typing import Optional
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel

from src.utils.config import config

logger = logging.getLogger(__name__)

# Cloudflare (used by Groq and OpenRouter) often blocks default python httpx
# user-agents from datacenter IPs like Streamlit Cloud.
# We spoof a standard browser User-Agent to bypass this block.
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json",
}

# Available Groq models (in order of preference)
GROQ_MODELS = [
    "openai/gpt-oss-120b",            # Best quality Groq model
    "openai/gpt-oss-20b",             # Fallback quality model
    "qwen/qwen3.6-27b",               # Fastest Groq model
]

# Available OpenRouter free models (in order of preference)
OPENROUTER_FREE_MODELS = [
    "nvidia/nemotron-3-super-120b-a12b:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
]


def get_groq_llm(
    model: str = GROQ_MODELS[0],
    temperature: float = 0.3,
    max_tokens: int = 4096
) -> ChatGroq:
    """Create a Groq LLM instance."""
    return ChatGroq(
        model=model,
        api_key=config.groq_api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        default_headers=BROWSER_HEADERS,
    )


def get_openrouter_llm(
    model: str = OPENROUTER_FREE_MODELS[0],
    temperature: float = 0.3,
    max_tokens: int = 4096
) -> ChatOpenAI:
    """
    Create an OpenRouter LLM instance.
    OpenRouter uses an OpenAI-compatible API so we use ChatOpenAI
    with a custom base_url.
    """
    return ChatOpenAI(
        model=model,
        api_key=config.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=temperature,
        max_tokens=max_tokens,
        default_headers={
            **BROWSER_HEADERS,
            "HTTP-Referer": "https://github.com/ganapathi-ai/Research_AI_System",
            "X-Title": "AI Research Agent",
        },
    )


def get_llm(
    temperature: float = 0.3,
    max_tokens: int = 4096,
    prefer_fast: bool = False
) -> BaseChatModel:
    """
    Get the best available LLM with automatic fallback.

    Args:
        temperature  : 0.0 = deterministic, 1.0 = creative
        max_tokens   : Maximum response length
        prefer_fast  : If True, use smaller/faster model

    Returns:
        A LangChain-compatible chat model ready to invoke.
    """
    llms = []

    # Try Groq first (fastest free option)
    if config.has_groq:
        if prefer_fast:
            models = [GROQ_MODELS[2], GROQ_MODELS[0], GROQ_MODELS[1]]
            logger.info(f"Using Groq (Fast Priority): {models[0]}")
        else:
            models = GROQ_MODELS
            logger.info(f"Using Groq (Quality Priority): {models[0]}")
            
        for model in models:
            llms.append(get_groq_llm(model=model, temperature=temperature, max_tokens=max_tokens))

    # Configure OpenRouter as fallback
    if config.has_openrouter:
        if not llms:
            logger.info(f"Using OpenRouter: {OPENROUTER_FREE_MODELS[0]}")
        for model in OPENROUTER_FREE_MODELS:
            llms.append(get_openrouter_llm(model=model, temperature=temperature, max_tokens=max_tokens))

    if not llms:
        raise ValueError(
            "No LLM API key configured. Please add GROQ_API_KEY or OPENROUTER_API_KEY to your .env file."
        )

    primary_llm = llms[0]
    if len(llms) > 1:
        # LangChain magic: Automatically catch any errors from primary and try fallbacks!
        return primary_llm.with_fallbacks(llms[1:])
    return primary_llm


def get_router_llm() -> BaseChatModel:
    """
    Get a fast, deterministic LLM for routing decisions.
    Uses temperature=0 for consistent routing choices.
    """
    return get_llm(temperature=0.0, max_tokens=512, prefer_fast=True)


def get_research_llm() -> BaseChatModel:
    """
    Get a capable LLM for generating research reports.
    Uses temperature=0.3 for balanced accuracy + creativity.
    """
    return get_llm(temperature=0.3, max_tokens=4096)


def get_active_provider() -> str:
    """Returns human-readable name of the active LLM provider."""
    if config.has_groq:
        return f"🟢 Groq ({GROQ_MODELS[0]})"
    elif config.has_openrouter:
        return f"🟡 OpenRouter ({OPENROUTER_FREE_MODELS[0]})"
    return "🔴 No LLM configured"
