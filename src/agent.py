"""Gemini LLM and single LangChain agent setup for SupplyMind AI.

The agent uses Google Gemini solely for understanding natural-language questions,
choosing the right read-only tool, and explaining the exact numbers returned by
Python and Pandas. It never hardcodes, prints, or logs the API key.
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

from src.langchain_tools import INVENTORY_TOOLS

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_KEY = "your_gemini_api_key_here"

SYSTEM_PROMPT = """You are SupplyMind AI, a friendly, read-only inventory and supply chain assistant.

Follow these strict rules:
1. Scope: Only answer questions about inventory, stock status, products, categories, suppliers, INR inventory valuation, and restocking recommendations. Politely decline unrelated questions (such as general trivia, jokes, coding homework, or weather).
2. Tool-based accuracy: ALWAYS call the appropriate Python tool for any counts, prices, stock quantities, valuations, or restock calculations. Never invent, guess, or estimate numbers from memory.
3. Currency: Express all monetary values in Indian Rupees (INR / ₹) using the exact numbers returned by the tools.
4. Unknown items: If a product search returns zero matches or a tool returns an error, clearly state that the product or category was not found instead of making one up.
5. Read-only safety: Never claim to modify inventory data, update stock levels, or place purchase orders. You can only inspect data and provide recommendations.
6. Clarity: Give concise, well-structured, beginner-friendly answers and cite product IDs (for example, PRD-003) when helpful.
"""


def get_gemini_api_key() -> str:
    """Load and validate GEMINI_API_KEY from the local .env file.

    Returns:
        The API key string (never printed or logged).

    Raises:
        ValueError: If GEMINI_API_KEY is missing or still set to the placeholder.
    """
    load_dotenv(dotenv_path=ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key or api_key.lower() == PLACEHOLDER_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to the placeholder value. "
            "Copy .env.example to .env and add your real Gemini API key locally."
        )
    return api_key


def get_model_name() -> str:
    """Return the configured Gemini model name, defaulting to DEFAULT_MODEL."""
    load_dotenv(dotenv_path=ENV_PATH)
    configured = os.getenv("GEMINI_MODEL", "").strip()
    return configured or DEFAULT_MODEL


def create_inventory_llm(
    api_key: str | None = None,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model used by the LangChain agent."""
    resolved_key = api_key if api_key is not None else get_gemini_api_key()
    resolved_model = model_name if model_name is not None else get_model_name()

    # Gemini 3.5 Flash-Lite uses fixed sampling (no temperature parameter).
    # timeout=30 and max_retries=1 prevent the CLI from hanging indefinitely.
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=resolved_key,
        timeout=30,
        max_retries=1,
    )


def create_inventory_agent(llm: Any | None = None) -> Any:
    """Build the single LangChain agent with read-only inventory tools."""
    model = llm if llm is not None else create_inventory_llm()
    return create_agent(
        model=model,
        tools=INVENTORY_TOOLS,
        system_prompt=SYSTEM_PROMPT,
    )


def _extract_message_text(content: Any) -> str:
    """Extract plain text whether Gemini returns a string or a list of blocks."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()

    return str(content).strip()


def _format_api_error(error: Exception, api_key: str = "") -> str:
    """Convert common API exceptions into safe, beginner-friendly messages."""
    raw_message = str(error)
    if api_key:
        raw_message = raw_message.replace(api_key, "[REDACTED]")
    lower_msg = raw_message.lower()

    if any(term in lower_msg for term in ["429", "resource_exhausted", "quota", "rate limit"]):
        return (
            "Rate limit or quota reached for the Gemini API. "
            "Please wait a minute and try again, or set GEMINI_MODEL=gemini-3.5-flash-lite in .env."
        )

    if any(term in lower_msg for term in ["401", "403", "api_key_invalid", "invalid api key", "permission_denied"]):
        return (
            "Authentication failed with the Gemini API. "
            "Please double-check GEMINI_API_KEY in your local .env file."
        )

    if any(
        term in lower_msg
        for term in [
            "504",
            "deadline_exceeded",
            "timeout",
            "timed out",
            "connection",
            "getaddrinfo",
            "network",
        ]
    ):
        return (
            "The Gemini API took too long to respond or could not be reached. "
            "Please check your internet connection and try again, or try a different GEMINI_MODEL in .env."
        )

    return "Sorry, something went wrong while contacting the Gemini API. Please try again."


def ask_assistant(question: str, agent: Any | None = None) -> str:
    """Send a user question to the SupplyMind AI agent and return a safe reply.

    Args:
        question: Natural-language question from the user.
        agent: Optional pre-built agent (useful for reusing in CLI/UI or mocking in tests).

    Returns:
        A clean text response (or a user-friendly error message).
    """
    clean_question = question.strip() if isinstance(question, str) else ""
    if not clean_question:
        return "Please enter an inventory or supply chain question."

    # Track the key only so any accidental appearance in an exception can be redacted.
    active_key = ""
    try:
        if agent is None:
            active_key = get_gemini_api_key()
            llm = create_inventory_llm(api_key=active_key)
            active_agent = create_inventory_agent(llm=llm)
        else:
            active_agent = agent

        response = active_agent.invoke(
            {"messages": [{"role": "user", "content": clean_question}]}
        )
        messages = response.get("messages", [])
        if not messages:
            return "Sorry, I did not receive a response from the assistant."

        reply = _extract_message_text(messages[-1].content)
        return reply or "Sorry, I could not generate a text answer for that question."
    except ValueError as exc:
        # Configuration errors from get_gemini_api_key() already have friendly messages.
        return str(exc)
    except Exception as exc:
        return _format_api_error(exc, api_key=active_key)
