"""Offline unit tests for SupplyMind AI's read-only MySQL helpers and SQL tools.

Uses unittest.mock so these tests run without requiring a live MySQL server
or real database credentials.
"""

import os
import re
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.db import PLACEHOLDER_PASSWORD, get_data_source, get_mysql_config
from src.db_inventory_tools import (
    get_out_of_stock_from_db,
    recommend_restock_from_db,
    search_products_from_db,
)


class TestMySQLConfigAndSecurity(unittest.TestCase):
    """Verify safe .env loading, fallback behavior, and read-only SQL."""

    @patch("src.db.load_dotenv")
    @patch.dict(os.environ, {}, clear=True)
    def test_data_source_defaults_to_csv(self, _mock_dotenv: MagicMock) -> None:
        self.assertEqual(get_data_source(), "csv")

    @patch("src.db.load_dotenv")
    @patch.dict(os.environ, {"DATA_SOURCE": "mysql"}, clear=True)
    def test_data_source_accepts_mysql(self, _mock_dotenv: MagicMock) -> None:
        self.assertEqual(get_data_source(), "mysql")

    @patch("src.db.load_dotenv")
    @patch.dict(
        os.environ,
        {"MYSQL_USER": "supplymind_reader", "MYSQL_PASSWORD": PLACEHOLDER_PASSWORD},
        clear=True,
    )
    def test_placeholder_mysql_password_is_rejected(self, _mock_dotenv: MagicMock) -> None:
        with self.assertRaises(ValueError):
            get_mysql_config()

    @patch("src.db.load_dotenv")
    @patch.dict(
        os.environ,
        {
            "MYSQL_HOST": "localhost",
            "MYSQL_PORT": "bad_port",
            "MYSQL_USER": "supplymind_reader",
            "MYSQL_PASSWORD": "mock-password-123",
        },
        clear=True,
    )
    def test_invalid_mysql_port_raises_value_error(self, _mock_dotenv: MagicMock) -> None:
        with self.assertRaises(ValueError):
            get_mysql_config()

    def test_db_inventory_tools_module_is_strictly_read_only(self) -> None:
        source = Path("src/db_inventory_tools.py").read_text(encoding="utf-8")
        # Strip comments/docstrings before checking for mutating SQL keywords.
        code_only = re.sub(r'"""[\s\S]*?"""', "", source)
        code_only = re.sub(r"#.*", "", code_only)
        for keyword in ["INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "TRUNCATE "]:
            self.assertNotIn(keyword, code_only.upper())


class TestMySQLInventoryTools(unittest.TestCase):
    """Verify parameterized SQL generation, injection protection, and output shape."""

    @patch("src.db_inventory_tools._fetch_all")
    def test_search_uses_parameterized_query_and_blocks_bad_field(
        self, mock_fetch: MagicMock
    ) -> None:
        mock_fetch.return_value = [
            {
                "product_id": "PRD-003",
                "product_name": "USB-C 65W Fast Charger",
                "category": "Electronics",
                "stock_quantity": 9,
                "reorder_level": 15,
                "unit_price": 1499.00,
                "supplier": "Deccan Tech Distributors",
                "daily_sales": 3.00,
                "lead_time_days": 6,
            }
        ]
        results = search_products_from_db("charger", field="product_name")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["product_id"], "PRD-003")

        called_sql, called_params = mock_fetch.call_args[0]
        self.assertIn("%s", called_sql)
        self.assertEqual(called_params, ("%charger%",))

        with self.assertRaises(ValueError):
            search_products_from_db("x", field="product_name; DROP TABLE products;")

    @patch("src.db_inventory_tools._fetch_all")
    def test_search_empty_query_skips_database(self, mock_fetch: MagicMock) -> None:
        self.assertEqual(search_products_from_db("   "), [])
        mock_fetch.assert_not_called()

    @patch("src.db_inventory_tools._fetch_all")
    def test_get_out_of_stock_from_db_returns_clean_types(
        self, mock_fetch: MagicMock
    ) -> None:
        mock_fetch.return_value = [
            {
                "product_id": "PRD-008",
                "product_name": "Mechanical Keyboard",
                "category": "Electronics",
                "stock_quantity": 0,
                "reorder_level": 10,
                "unit_price": 3499.00,
                "supplier": "PrimeGlobal Supply",
                "daily_sales": 2.00,
                "lead_time_days": 7,
            }
        ]
        items = get_out_of_stock_from_db()
        self.assertEqual(len(items), 1)
        self.assertIsInstance(items[0]["stock_quantity"], int)
        self.assertIsInstance(items[0]["unit_price"], float)

    @patch("src.db_inventory_tools._fetch_all")
    def test_recommend_restock_from_db_matches_phase3_formula(
        self, mock_fetch: MagicMock
    ) -> None:
        mock_fetch.return_value = [
            {
                "product_id": "PRD-003",
                "product_name": "USB-C 65W Fast Charger",
                "category": "Electronics",
                "stock_quantity": 9,
                "reorder_level": 15,
                "unit_price": 1499.00,
                "supplier": "Deccan Tech Distributors",
                "daily_sales": 3.00,
                "lead_time_days": 6,
            }
        ]
        rec = recommend_restock_from_db(buffer_days=7)
        self.assertEqual(rec["total_items_to_restock"], 1)
        item = rec["recommendations"][0]
        self.assertEqual(item["priority"], "High")
        self.assertEqual(item["days_remaining"], 3.0)
        self.assertEqual(item["target_stock"], 39)
        self.assertEqual(item["recommended_quantity"], 30)
        self.assertEqual(item["estimated_cost_inr"], 44970.0)


if __name__ == "__main__":
    unittest.main()
