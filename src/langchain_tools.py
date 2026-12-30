"""Thin LangChain tool wrappers around SupplyMind AI's inventory functions.

Uses read-only MySQL queries when DATA_SOURCE=mysql in .env, and falls back
to the local CSV dataset (data/inventory.csv) when DATA_SOURCE=csv (default).
No tool modifies inventory data or places orders.
"""

import json
from typing import Any

from langchain_core.tools import tool

from src.db import get_data_source
from src.db_inventory_tools import (
    calculate_inventory_value_from_db,
    get_inventory_summary_from_db,
    get_low_stock_from_db,
    get_out_of_stock_from_db,
    load_inventory_from_db,
    recommend_restock_from_db,
    search_products_from_db,
)
from src.inventory_tools import (
    calculate_inventory_value,
    get_inventory_summary,
    get_low_stock,
    get_out_of_stock,
    load_inventory,
    recommend_restock,
    search_products,
)


def _to_json(data: Any) -> str:
    """Convert Python dicts/lists into clean JSON text for the LLM."""
    return json.dumps(data, ensure_ascii=False)


def _error_json(message: str) -> str:
    """Return a structured error message instead of crashing the agent."""
    return json.dumps({"error": message}, ensure_ascii=False)


def _use_mysql() -> bool:
    """Return True when the app is configured to read from MySQL."""
    return get_data_source() == "mysql"


@tool
def get_dataset_overview_tool() -> str:
    """Return basic metadata about the inventory dataset (row count, columns, categories, and suppliers).

    Use this read-only tool when the user asks what products, categories,
    suppliers, or fields are available in the inventory dataset.
    """
    try:
        df = load_inventory_from_db() if _use_mysql() else load_inventory()
        overview = {
            "total_rows": int(len(df)),
            "columns": list(df.columns),
            "categories": sorted(str(c) for c in df["category"].unique()),
            "suppliers": sorted(str(s) for s in df["supplier"].unique()),
            "currency": "INR",
            "data_source": "mysql" if _use_mysql() else "csv",
        }
        return _to_json(overview)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error_json(str(exc))


@tool
def get_low_stock_tool() -> str:
    """List all products with positive stock at or below their reorder level.

    Use this read-only tool when the user asks which items are running low
    on stock, need attention soon, or are close to running out.
    """
    try:
        data = get_low_stock_from_db() if _use_mysql() else get_low_stock()
        return _to_json(data)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error_json(str(exc))


@tool
def get_out_of_stock_tool() -> str:
    """List all products that currently have zero units in stock.

    Use this read-only tool when the user asks which products are completely
    out of stock, unavailable, or have zero quantity.
    """
    try:
        data = get_out_of_stock_from_db() if _use_mysql() else get_out_of_stock()
        return _to_json(data)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error_json(str(exc))


@tool
def get_inventory_summary_tool() -> str:
    """Return overall inventory counts, total units, INR value, and category breakdown.

    Use this read-only tool for overview questions about total products,
    stock status counts (in-stock, low-stock, out-of-stock), or overall health.
    """
    try:
        data = (
            get_inventory_summary_from_db()
            if _use_mysql()
            else get_inventory_summary()
        )
        return _to_json(data)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error_json(str(exc))


@tool
def search_products_tool(query: str, field: str = "all") -> str:
    """Search for inventory products using a case-insensitive text match.

    Args:
        query: Text to search for (such as a product ID like "PRD-003",
            product name like "charger", category, or supplier name).
        field: Which column to search: "all", "product_id", "product_name",
            "category", or "supplier". Defaults to "all".
    """
    try:
        matches = (
            search_products_from_db(query=query, field=field)
            if _use_mysql()
            else search_products(query=query, field=field)
        )
        return _to_json({"query": query, "field": field, "count": len(matches), "results": matches})
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error_json(str(exc))


@tool
def calculate_inventory_value_tool(category: str = "") -> str:
    """Calculate total inventory value in INR (stock_quantity * unit_price).

    Args:
        category: Optional category name to filter by (for example,
            "Electronics"). Leave empty to calculate value for all categories.
    """
    try:
        selected_category = category.strip() or None
        data = (
            calculate_inventory_value_from_db(category=selected_category)
            if _use_mysql()
            else calculate_inventory_value(category=selected_category)
        )
        return _to_json(data)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error_json(str(exc))


@tool
def recommend_restock_tool(buffer_days: int = 7) -> str:
    """Recommend restock quantities, estimated INR costs, and priorities for low/out-of-stock items.

    Args:
        buffer_days: Extra days of safety stock to include (non-negative whole
            number). Defaults to 7.
    """
    try:
        data = (
            recommend_restock_from_db(buffer_days=buffer_days)
            if _use_mysql()
            else recommend_restock(buffer_days=buffer_days)
        )
        return _to_json(data)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error_json(str(exc))


INVENTORY_TOOLS = [
    get_dataset_overview_tool,
    get_low_stock_tool,
    get_out_of_stock_tool,
    get_inventory_summary_tool,
    search_products_tool,
    calculate_inventory_value_tool,
    recommend_restock_tool,
]
