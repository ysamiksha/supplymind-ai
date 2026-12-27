"""Unit tests for SupplyMind AI Python inventory tools (built-in unittest)."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.inventory_tools import (
    REQUIRED_COLUMNS,
    calculate_inventory_value,
    get_inventory_summary,
    get_low_stock,
    get_out_of_stock,
    load_inventory,
    recommend_restock,
    search_products,
)


class TestInventoryTools(unittest.TestCase):
    """Tests covering all seven inventory functions and key edge cases."""

    def setUp(self) -> None:
        self.df = load_inventory()

    # --- 1. load_inventory ---
    def test_load_inventory_returns_50_rows_and_9_columns(self) -> None:
        self.assertEqual(self.df.shape, (50, 9))
        self.assertEqual(list(self.df.columns), REQUIRED_COLUMNS)

    def test_load_inventory_missing_file_raises_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_inventory("data/does_not_exist.csv")

    def test_load_inventory_missing_column_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_csv = Path(tmp_dir) / "bad.csv"
            bad_csv.write_text("product_id,product_name\nPRD-999,Sample Item\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_inventory(bad_csv)

    # --- 2. get_low_stock ---
    def test_get_low_stock_returns_13_valid_items(self) -> None:
        low_items = get_low_stock(self.df)
        self.assertEqual(len(low_items), 13)
        for item in low_items:
            self.assertGreater(item["stock_quantity"], 0)
            self.assertLessEqual(item["stock_quantity"], item["reorder_level"])
            self.assertEqual(item["shortfall"], item["reorder_level"] - item["stock_quantity"])

    # --- 3. get_out_of_stock ---
    def test_get_out_of_stock_returns_expected_5_items(self) -> None:
        out_items = get_out_of_stock(self.df)
        self.assertEqual(len(out_items), 5)
        self.assertEqual(
            [item["product_id"] for item in out_items],
            ["PRD-008", "PRD-015", "PRD-023", "PRD-035", "PRD-042"],
        )
        for item in out_items:
            self.assertEqual(item["stock_quantity"], 0)

    # --- 4. get_inventory_summary ---
    def test_get_inventory_summary_totals_match_dataset(self) -> None:
        summary = get_inventory_summary(self.df)
        self.assertEqual(summary["total_products"], 50)
        self.assertEqual(summary["in_stock_count"], 32)
        self.assertEqual(summary["low_stock_count"], 13)
        self.assertEqual(summary["out_of_stock_count"], 5)
        self.assertEqual(
            summary["in_stock_count"] + summary["low_stock_count"] + summary["out_of_stock_count"],
            50,
        )
        self.assertEqual(summary["total_stock_units"], int(self.df["stock_quantity"].sum()))
        self.assertEqual(summary["total_categories"], 5)

    # --- 5. search_products ---
    def test_search_products_by_id_name_category_and_supplier(self) -> None:
        by_id = search_products("PRD-001", field="product_id", df=self.df)
        self.assertEqual(len(by_id), 1)
        self.assertEqual(by_id[0]["product_name"], "Wireless Optical Mouse")

        by_name = search_products("charger", field="product_name", df=self.df)
        self.assertEqual(len(by_name), 1)
        self.assertEqual(by_name[0]["product_id"], "PRD-003")

        by_category = search_products("Home & Kitchen", field="category", df=self.df)
        self.assertEqual(len(by_category), 10)

        by_supplier = search_products("freshharvest", field="supplier", df=self.df)
        self.assertEqual(len(by_supplier), 10)

    def test_search_products_edge_cases(self) -> None:
        self.assertEqual(search_products("   ", df=self.df), [])
        self.assertEqual(search_products("nonexistent_item_xyz", df=self.df), [])
        with self.assertRaises(ValueError):
            search_products("mouse", field="unit_price", df=self.df)

    # --- 6. calculate_inventory_value ---
    def test_calculate_inventory_value_all_and_filtered(self) -> None:
        expected_total = round(float((self.df["stock_quantity"] * self.df["unit_price"]).sum()), 2)
        all_value = calculate_inventory_value(df=self.df)
        self.assertEqual(all_value["product_count"], 50)
        self.assertEqual(all_value["total_value_inr"], expected_total)
        self.assertEqual(len(all_value["top_5_products_by_value"]), 5)

        elec_df = self.df[self.df["category"] == "Electronics"]
        expected_elec = round(float((elec_df["stock_quantity"] * elec_df["unit_price"]).sum()), 2)
        elec_value = calculate_inventory_value(category="electronics", df=self.df)
        self.assertEqual(elec_value["filter_category"], "Electronics")
        self.assertEqual(elec_value["product_count"], 10)
        self.assertEqual(elec_value["total_value_inr"], expected_elec)

    def test_calculate_inventory_value_invalid_category_raises_error(self) -> None:
        with self.assertRaises(ValueError):
            calculate_inventory_value(category="Automotive", df=self.df)

    # --- 7. recommend_restock ---
    def test_recommend_restock_counts_and_worked_example(self) -> None:
        result = recommend_restock(buffer_days=7, df=self.df)
        self.assertEqual(result["buffer_days_used"], 7)
        self.assertEqual(result["total_items_to_restock"], 18)
        self.assertEqual(
            result["priority_counts"],
            {"Critical": 5, "High": 6, "Medium": 7},
        )

        # Every recommended quantity must be a non-negative integer.
        for item in result["recommendations"]:
            self.assertIsInstance(item["recommended_quantity"], int)
            self.assertGreaterEqual(item["recommended_quantity"], 0)

        # Verify worked example for PRD-003 (USB-C 65W Fast Charger).
        prd_003 = next(
            item for item in result["recommendations"] if item["product_id"] == "PRD-003"
        )
        self.assertEqual(prd_003["priority"], "High")
        self.assertEqual(prd_003["days_remaining"], 3.0)
        self.assertEqual(prd_003["target_stock"], 39)
        self.assertEqual(prd_003["recommended_quantity"], 30)
        self.assertEqual(prd_003["estimated_cost_inr"], 44970.0)

    def test_recommend_restock_invalid_buffer_days_raises_error(self) -> None:
        with self.assertRaises(ValueError):
            recommend_restock(buffer_days=-1, df=self.df)
        with self.assertRaises(ValueError):
            recommend_restock(buffer_days=True, df=self.df)

    def test_recommend_restock_handles_zero_daily_sales(self) -> None:
        sample_df = pd.DataFrame(
            [
                {
                    "product_id": "PRD-T01",
                    "product_name": "Slow Item",
                    "category": "Test",
                    "stock_quantity": 2,
                    "reorder_level": 10,
                    "unit_price": 100.0,
                    "supplier": "Test Supplier",
                    "daily_sales": 0.0,
                    "lead_time_days": 5,
                }
            ]
        )
        result = recommend_restock(buffer_days=7, df=sample_df)
        self.assertEqual(result["total_items_to_restock"], 1)
        item = result["recommendations"][0]
        self.assertIsNone(item["days_remaining"])
        self.assertEqual(item["target_stock"], 10)
        self.assertEqual(item["recommended_quantity"], 8)
        self.assertEqual(item["estimated_cost_inr"], 800.0)
        self.assertEqual(item["priority"], "Medium")


if __name__ == "__main__":
    unittest.main()
