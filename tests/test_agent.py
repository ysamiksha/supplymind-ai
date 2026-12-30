"""Offline unit tests for SupplyMind AI's LangChain tools and Gemini agent.

No real GEMINI_API_KEY, internet connection, or paid API calls are required.
All LLM calls are mocked using Python's built-in unittest.mock module.
"""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.agent import (
    DEFAULT_MODEL,
    PLACEHOLDER_KEY,
    SYSTEM_PROMPT,
    ask_assistant,
    create_inventory_llm,
    get_gemini_api_key,
    get_model_name,
)
from src.langchain_tools import (
    INVENTORY_TOOLS,
    calculate_inventory_value_tool,
    get_dataset_overview_tool,
    get_inventory_summary_tool,
    get_low_stock_tool,
    get_out_of_stock_tool,
    recommend_restock_tool,
    search_products_tool,
)


class TestLangChainTools(unittest.TestCase):
    """Verify all 7 read-only LangChain tool wrappers using local synthetic CSV."""

    def setUp(self) -> None:
        # Keep unit tests deterministic and offline even when .env sets DATA_SOURCE=mysql.
        self._env_patch = patch.dict(os.environ, {"DATA_SOURCE": "csv"})
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

    def test_all_seven_tools_registered_with_descriptions(self) -> None:
        self.assertEqual(len(INVENTORY_TOOLS), 7)
        for tool_obj in INVENTORY_TOOLS:
            self.assertTrue(tool_obj.name)
            self.assertTrue(tool_obj.description.strip())

    def test_get_dataset_overview_tool(self) -> None:
        data = json.loads(get_dataset_overview_tool.invoke({}))
        self.assertEqual(data["total_rows"], 50)
        self.assertEqual(len(data["columns"]), 9)
        self.assertEqual(len(data["categories"]), 5)
        self.assertEqual(data["currency"], "INR")

    def test_get_low_and_out_of_stock_tools(self) -> None:
        low_items = json.loads(get_low_stock_tool.invoke({}))
        out_items = json.loads(get_out_of_stock_tool.invoke({}))
        self.assertEqual(len(low_items), 13)
        self.assertEqual(len(out_items), 5)

    def test_get_inventory_summary_tool(self) -> None:
        summary = json.loads(get_inventory_summary_tool.invoke({}))
        self.assertEqual(summary["total_products"], 50)
        self.assertEqual(summary["total_stock_units"], 1544)
        self.assertEqual(summary["total_inventory_value_inr"], 690562.0)

    def test_search_products_tool_and_invalid_field(self) -> None:
        result = json.loads(
            search_products_tool.invoke({"query": "charger", "field": "product_name"})
        )
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["results"][0]["product_id"], "PRD-003")

        err = json.loads(search_products_tool.invoke({"query": "mouse", "field": "bad_field"}))
        self.assertIn("error", err)

    def test_calculate_inventory_value_tool_and_unknown_category(self) -> None:
        elec = json.loads(calculate_inventory_value_tool.invoke({"category": "Electronics"}))
        self.assertEqual(elec["total_value_inr"], 265287.0)

        err = json.loads(calculate_inventory_value_tool.invoke({"category": "Toys"}))
        self.assertIn("error", err)

    def test_recommend_restock_tool_and_negative_buffer(self) -> None:
        rec = json.loads(recommend_restock_tool.invoke({"buffer_days": 7}))
        self.assertEqual(rec["total_items_to_restock"], 18)
        self.assertEqual(rec["total_estimated_cost_inr"], 297224.0)

        err = json.loads(recommend_restock_tool.invoke({"buffer_days": -2}))
        self.assertIn("error", err)


class TestAgentSetupAndErrorHandling(unittest.TestCase):
    """Verify API key safety, prompt guardrails, and graceful error handling."""

    def test_system_prompt_contains_core_guardrails(self) -> None:
        prompt_lower = SYSTEM_PROMPT.lower()
        self.assertIn("inventory", prompt_lower)
        self.assertIn("politely decline", prompt_lower)
        self.assertIn("always call", prompt_lower)
        self.assertIn("never invent", prompt_lower)
        self.assertIn("inr", prompt_lower)
        self.assertIn("read-only", prompt_lower)

    @patch("src.agent.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    def test_missing_api_key_raises_friendly_error(self, _mock_dotenv: MagicMock) -> None:
        with self.assertRaises(ValueError) as ctx:
            get_gemini_api_key()
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    @patch("src.agent.load_dotenv")
    @patch.dict(os.environ, {"GEMINI_API_KEY": PLACEHOLDER_KEY}, clear=True)
    def test_placeholder_api_key_is_rejected(self, _mock_dotenv: MagicMock) -> None:
        with self.assertRaises(ValueError):
            get_gemini_api_key()

    @patch("src.agent.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    def test_model_name_defaults_and_respects_env(self, _mock_dotenv: MagicMock) -> None:
        self.assertEqual(get_model_name(), DEFAULT_MODEL)
        with patch.dict(os.environ, {"GEMINI_MODEL": "gemini-3.6-flash"}, clear=True):
            self.assertEqual(get_model_name(), "gemini-3.6-flash")

    @patch("src.agent.ChatGoogleGenerativeAI")
    def test_create_inventory_llm_configures_timeout_and_retries(
        self, mock_chat_cls: MagicMock
    ) -> None:
        create_inventory_llm(api_key="fake-test-key", model_name="gemini-3.5-flash-lite")
        mock_chat_cls.assert_called_once_with(
            model="gemini-3.5-flash-lite",
            google_api_key="fake-test-key",
            timeout=30,
            max_retries=1,
        )

    def test_ask_assistant_empty_question_skips_agent(self) -> None:
        mock_agent = MagicMock()
        reply = ask_assistant("   ", agent=mock_agent)
        self.assertIn("inventory", reply.lower())
        mock_agent.invoke.assert_not_called()

    def test_ask_assistant_handles_string_and_block_list_replies(self) -> None:
        mock_agent_str = MagicMock()
        mock_agent_str.invoke.return_value = {
            "messages": [SimpleNamespace(content="5 products are out of stock.")]
        }
        self.assertEqual(
            ask_assistant("Which items are out of stock?", agent=mock_agent_str),
            "5 products are out of stock.",
        )

        mock_agent_blocks = MagicMock()
        mock_agent_blocks.invoke.return_value = {
            "messages": [SimpleNamespace(content=[{"type": "text", "text": "Total value is ₹690,562.00."}])]
        }
        self.assertEqual(
            ask_assistant("Total inventory value?", agent=mock_agent_blocks),
            "Total value is ₹690,562.00.",
        )

    def test_ask_assistant_handles_rate_limit_auth_and_network_errors(self) -> None:
        rate_agent = MagicMock()
        rate_agent.invoke.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")
        self.assertIn("rate limit", ask_assistant("low stock?", agent=rate_agent).lower())

        auth_agent = MagicMock()
        auth_agent.invoke.side_effect = RuntimeError("401 API_KEY_INVALID fake-secret-123")
        auth_reply = ask_assistant("low stock?", agent=auth_agent)
        self.assertIn("authentication failed", auth_reply.lower())
        self.assertNotIn("fake-secret-123", auth_reply)

        net_agent = MagicMock()
        net_agent.invoke.side_effect = RuntimeError("Connection timed out")
        self.assertIn("too long", ask_assistant("low stock?", agent=net_agent).lower())

        deadline_agent = MagicMock()
        deadline_agent.invoke.side_effect = RuntimeError("504 DEADLINE_EXCEEDED")
        self.assertIn("too long", ask_assistant("low stock?", agent=deadline_agent).lower())


if __name__ == "__main__":
    unittest.main()
