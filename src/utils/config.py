"""
config.py — Central configuration loader.

Reads all environment variables from .env file and validates them.
Raises clear errors if required keys are missing so users know exactly
what to fix.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

# Load .env file (works both locally and on Render)
load_dotenv()

def get_secret(key_name: str, default: str = "") -> str:
    """
    Retrieves a secret.
    Tries environment variables first.
    """
    val = os.environ.get(key_name)
    if val:
        return val.strip()
    
    return default


@dataclass
class Config:
    """Holds all application configuration from environment variables."""

    # LLM API Keys
    groq_api_key: str = field(default_factory=lambda: get_secret("GROQ_API_KEY", ""))
    openrouter_api_key: str = field(default_factory=lambda: get_secret("OPENROUTER_API_KEY", ""))

    # Web Search & Scraping
    tavily_api_key: str = field(default_factory=lambda: get_secret("TAVILY_API_KEY", ""))
    firecrawl_api_key: str = field(default_factory=lambda: get_secret("FIRECRAWL_API_KEY", ""))

    # LangSmith Observability (optional)
    langsmith_api_key: Optional[str] = field(default_factory=lambda: get_secret("LANGSMITH_API_KEY", None))
    langsmith_tracing: str = field(default_factory=lambda: get_secret("LANGSMITH_TRACING", "false"))
    langsmith_project: str = field(default_factory=lambda: get_secret("LANGSMITH_PROJECT", "research-agent"))

    # ChromaDB
    chroma_persist_dir: str = field(default_factory=lambda: get_secret("CHROMA_PERSIST_DIR", "./chroma_db"))

    # Kaggle API (optional — for dataset search)
    kaggle_username: str = field(default_factory=lambda: get_secret("KAGGLE_USERNAME", ""))
    kaggle_key: str = field(default_factory=lambda: get_secret("KAGGLE_KEY", ""))

    def validate(self) -> dict:
        """
        Check which API keys are available.
        Returns a dict with key status and any warning messages.
        """
        status = {}
        warnings = []

        # Groq (Primary LLM)
        if self.groq_api_key and self.groq_api_key != "your_groq_api_key_here":
            status["groq"] = True
        else:
            status["groq"] = False
            warnings.append("⚠️ GROQ_API_KEY missing — get it free at https://console.groq.com")

        # OpenRouter (Fallback LLM)
        if self.openrouter_api_key and self.openrouter_api_key != "your_openrouter_api_key_here":
            status["openrouter"] = True
        else:
            status["openrouter"] = False
            warnings.append("⚠️ OPENROUTER_API_KEY missing — get it free at https://openrouter.ai")

        # Tavily (Web Search)
        if self.tavily_api_key and self.tavily_api_key != "your_tavily_api_key_here":
            status["tavily"] = True
        else:
            status["tavily"] = False
            warnings.append("⚠️ TAVILY_API_KEY missing — get it free at https://tavily.com")

        # LangSmith (optional)
        if self.langsmith_api_key and self.langsmith_api_key != "your_langsmith_api_key_here":
            status["langsmith"] = True
            if self.langsmith_tracing.lower() == "true":
                os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
                os.environ["LANGCHAIN_TRACING_V2"] = "true"
                os.environ["LANGCHAIN_PROJECT"] = self.langsmith_project
        else:
            status["langsmith"] = False

        # At least one LLM must be available
        if not status["groq"] and not status["openrouter"]:
            raise ValueError(
                "❌ No LLM API key found!\n"
                "Please add at least one of:\n"
                "  - GROQ_API_KEY (free at https://console.groq.com)\n"
                "  - OPENROUTER_API_KEY (free at https://openrouter.ai)"
            )

        status["warnings"] = warnings
        return status

    @property
    def has_groq(self) -> bool:
        return bool(self.groq_api_key and self.groq_api_key != "your_groq_api_key_here")

    @property
    def has_openrouter(self) -> bool:
        return bool(self.openrouter_api_key and self.openrouter_api_key != "your_openrouter_api_key_here")

    @property
    def has_tavily(self) -> bool:
        return bool(self.tavily_api_key and self.tavily_api_key != "your_tavily_api_key_here")

    @property
    def has_firecrawl(self) -> bool:
        return bool(self.firecrawl_api_key and self.firecrawl_api_key != "your_firecrawl_api_key_here")

    @property
    def has_kaggle(self) -> bool:
        return bool(self.kaggle_username and self.kaggle_key
                    and self.kaggle_username != "your_kaggle_username_here"
                    and self.kaggle_key != "your_kaggle_key_here")

    @property
    def active_llm(self) -> str:
        """Returns the name of the LLM that will be used."""
        if self.has_groq:
            return "Groq — GPT-OSS 120B"
        elif self.has_openrouter:
            return "OpenRouter — Nemotron 3 Super 120B (Free)"
        return "None"


# Singleton config instance — import this everywhere
config = Config()
