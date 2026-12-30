"""Read-only MySQL inventory query functions for SupplyMind AI.

Every query uses parameterized SQL (%s placeholders) and an explicit column
allow-list to prevent SQL injection. Returns the exact same dict/list shapes
as src/inventory_tools.py so Streamlit and LangChain tools work seamlessly.

No INSERT, UPDATE, DELETE, DROP, or ALTER statements exist in this module.
"""

import math
from typing import Any

import pandas as pd

from src.db import get_db_connection
from src.inventory_tools import (
    PRIORITY_ORDER,
    SEARCHABLE_FIELDS,
    _calculate_days_remaining,
)

SELECT_COLUMNS = (
    "product_id, product_name, category, stock_quantity, reorder_level, "
    "unit_price, supplier, daily_sales, lead_time_days"
)


def _clean_product_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a MySQL dictionary row into standard Python JSON-safe types."""
    return {
        "product_id": str(row["product_id"]),
        "product_name": str(row["product_name"]),
        "category": str(row["category"]),
        "stock_quantity": int(row["stock_quantity"]),
        "reorder_level": int(row["reorder_level"]),
        "unit_price": round(float(row["unit_price"]), 2),
        "supplier": str(row["supplier"]),
        "daily_sales": round(float(row["daily_sales"]), 2),
        "lead_time_days": int(row["lead_time_days"]),
    }


def _fetch_all(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Run a read-only parameterized SELECT query and return rows as dicts."""
    connection = get_db_connection()
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        cursor.execute(sql, params)
        return cursor.fetchall()
    finally:
        if cursor is not None:
            cursor.close()
        if connection.is_connected():
            connection.close()


def load_inventory_from_db() -> pd.DataFrame:
    """Load all products from MySQL into a Pandas DataFrame."""
    sql = f"SELECT {SELECT_COLUMNS} FROM products ORDER BY product_id;"
    rows = [_clean_product_row(row) for row in _fetch_all(sql)]
    return pd.DataFrame(rows)


def get_low_stock_from_db() -> list[dict[str, Any]]:
    """Fetch products with positive stock at or below their reorder level."""
    sql = (
        f"SELECT {SELECT_COLUMNS} FROM products "
        "WHERE stock_quantity > 0 AND stock_quantity <= reorder_level "
        "ORDER BY product_id;"
    )
    results: list[dict[str, Any]] = []
    for row in _fetch_all(sql):
        item = _clean_product_row(row)
        item["shortfall"] = item["reorder_level"] - item["stock_quantity"]
        item["days_remaining"] = _calculate_days_remaining(
            item["stock_quantity"], item["daily_sales"]
        )
        results.append(item)

    results.sort(
        key=lambda item: (
            item["days_remaining"] is None,
            item["days_remaining"] if item["days_remaining"] is not None else 0.0,
            item["product_id"],
        )
    )
    return results


def get_out_of_stock_from_db() -> list[dict[str, Any]]:
    """Fetch products that currently have zero units in stock."""
    sql = (
        f"SELECT {SELECT_COLUMNS} FROM products "
        "WHERE stock_quantity = 0 "
        "ORDER BY product_id;"
    )
    return [_clean_product_row(row) for row in _fetch_all(sql)]


def get_inventory_summary_from_db() -> dict[str, Any]:
    """Calculate overall inventory counts, units, and INR value using SQL."""
    totals_sql = """
        SELECT
            COUNT(*) AS total_products,
            COALESCE(SUM(stock_quantity), 0) AS total_stock_units,
            COALESCE(SUM(CASE WHEN stock_quantity > reorder_level THEN 1 ELSE 0 END), 0) AS in_stock_count,
            COALESCE(SUM(CASE WHEN stock_quantity > 0 AND stock_quantity <= reorder_level THEN 1 ELSE 0 END), 0) AS low_stock_count,
            COALESCE(SUM(CASE WHEN stock_quantity = 0 THEN 1 ELSE 0 END), 0) AS out_of_stock_count,
            COUNT(DISTINCT category) AS total_categories,
            COUNT(DISTINCT supplier) AS total_suppliers,
            COALESCE(SUM(stock_quantity * unit_price), 0) AS total_inventory_value_inr
        FROM products;
    """
    totals = _fetch_all(totals_sql)[0]

    category_sql = """
        SELECT
            category,
            COUNT(*) AS product_count,
            COALESCE(SUM(stock_quantity), 0) AS stock_units,
            COALESCE(SUM(stock_quantity * unit_price), 0) AS inventory_value_inr
        FROM products
        GROUP BY category
        ORDER BY category ASC;
    """
    breakdown = [
        {
            "category": str(row["category"]),
            "product_count": int(row["product_count"]),
            "stock_units": int(row["stock_units"]),
            "inventory_value_inr": round(float(row["inventory_value_inr"]), 2),
        }
        for row in _fetch_all(category_sql)
    ]

    return {
        "total_products": int(totals["total_products"]),
        "total_stock_units": int(totals["total_stock_units"]),
        "in_stock_count": int(totals["in_stock_count"]),
        "low_stock_count": int(totals["low_stock_count"]),
        "out_of_stock_count": int(totals["out_of_stock_count"]),
        "total_categories": int(totals["total_categories"]),
        "total_suppliers": int(totals["total_suppliers"]),
        "total_inventory_value_inr": round(float(totals["total_inventory_value_inr"]), 2),
        "category_breakdown": breakdown,
    }


def search_products_from_db(query: str, field: str = "all") -> list[dict[str, Any]]:
    """Search inventory products using parameterized SQL LIKE queries."""
    allowed_fields = ["all"] + SEARCHABLE_FIELDS
    selected_field = field.strip().lower()
    if selected_field not in allowed_fields:
        raise ValueError(
            f"Invalid search field '{field}'. Choose from: {', '.join(allowed_fields)}"
        )

    clean_query = query.strip()
    if not clean_query:
        return []

    like_pattern = f"%{clean_query}%"
    if selected_field == "all":
        sql = (
            f"SELECT {SELECT_COLUMNS} FROM products "
            "WHERE LOWER(product_id) LIKE LOWER(%s) "
            "OR LOWER(product_name) LIKE LOWER(%s) "
            "OR LOWER(category) LIKE LOWER(%s) "
            "OR LOWER(supplier) LIKE LOWER(%s) "
            "ORDER BY product_id;"
        )
        params: tuple[Any, ...] = (like_pattern, like_pattern, like_pattern, like_pattern)
    else:
        # selected_field is verified against SEARCHABLE_FIELDS allow-list above.
        sql = (
            f"SELECT {SELECT_COLUMNS} FROM products "
            f"WHERE LOWER({selected_field}) LIKE LOWER(%s) "
            "ORDER BY product_id;"
        )
        params = (like_pattern,)

    return [_clean_product_row(row) for row in _fetch_all(sql, params)]


def calculate_inventory_value_from_db(category: str | None = None) -> dict[str, Any]:
    """Calculate total INR inventory value using SQL aggregation."""
    selected_category: str | None = None
    where_clause = ""
    params: tuple[Any, ...] = ()

    if category is not None and category.strip():
        target = category.strip()
        where_clause = "WHERE LOWER(category) = LOWER(%s) "
        params = (target,)

        check_sql = f"SELECT DISTINCT category FROM products {where_clause}LIMIT 1;"
        found = _fetch_all(check_sql, params)
        if not found:
            valid_rows = _fetch_all("SELECT DISTINCT category FROM products ORDER BY category;")
            valid_categories = [str(r["category"]) for r in valid_rows]
            raise ValueError(
                f"Category '{category}' not found. Valid categories: {', '.join(valid_categories)}"
            )
        selected_category = str(found[0]["category"])

    summary_sql = (
        "SELECT COUNT(*) AS product_count, "
        "COALESCE(SUM(stock_quantity), 0) AS total_units, "
        "COALESCE(SUM(stock_quantity * unit_price), 0) AS total_value_inr "
        f"FROM products {where_clause};"
    )
    summary = _fetch_all(summary_sql, params)[0]

    by_category_sql = (
        "SELECT category, COALESCE(SUM(stock_quantity * unit_price), 0) AS value_inr "
        f"FROM products {where_clause}"
        "GROUP BY category ORDER BY value_inr DESC;"
    )
    value_by_category = [
        {"category": str(r["category"]), "value_inr": round(float(r["value_inr"]), 2)}
        for r in _fetch_all(by_category_sql, params)
    ]

    top_sql = (
        "SELECT product_id, product_name, category, stock_quantity, unit_price, "
        "(stock_quantity * unit_price) AS inventory_value_inr "
        f"FROM products {where_clause}"
        "ORDER BY inventory_value_inr DESC LIMIT 5;"
    )
    top_products = [
        {
            "product_id": str(r["product_id"]),
            "product_name": str(r["product_name"]),
            "category": str(r["category"]),
            "stock_quantity": int(r["stock_quantity"]),
            "unit_price": round(float(r["unit_price"]), 2),
            "inventory_value_inr": round(float(r["inventory_value_inr"]), 2),
        }
        for r in _fetch_all(top_sql, params)
    ]

    return {
        "filter_category": selected_category,
        "product_count": int(summary["product_count"]),
        "total_units": int(summary["total_units"]),
        "total_value_inr": round(float(summary["total_value_inr"]), 2),
        "value_by_category": value_by_category,
        "top_5_products_by_value": top_products,
    }


def recommend_restock_from_db(buffer_days: int = 7) -> dict[str, Any]:
    """Fetch low/out-of-stock rows from MySQL and apply the Phase 3 restock formula."""
    if isinstance(buffer_days, bool) or not isinstance(buffer_days, int) or buffer_days < 0:
        raise ValueError("buffer_days must be a non-negative whole number.")

    sql = (
        f"SELECT {SELECT_COLUMNS} FROM products "
        "WHERE stock_quantity <= reorder_level "
        "ORDER BY product_id;"
    )

    recommendations: list[dict[str, Any]] = []
    for raw_row in _fetch_all(sql):
        row = _clean_product_row(raw_row)
        stock_qty = row["stock_quantity"]
        reorder_lvl = row["reorder_level"]
        unit_price = row["unit_price"]
        daily_sales = row["daily_sales"]
        lead_time = row["lead_time_days"]

        days_remaining = _calculate_days_remaining(stock_qty, daily_sales)
        coverage_units = math.ceil(daily_sales * (lead_time + buffer_days))
        target_stock = max(int(coverage_units), reorder_lvl)
        recommended_qty = max(0, int(target_stock - stock_qty))
        estimated_cost_inr = round(recommended_qty * unit_price, 2)

        if stock_qty == 0:
            priority = "Critical"
        elif days_remaining is not None and days_remaining < lead_time:
            priority = "High"
        else:
            priority = "Medium"

        recommendations.append(
            {
                "product_id": row["product_id"],
                "product_name": row["product_name"],
                "category": row["category"],
                "supplier": row["supplier"],
                "stock_quantity": stock_qty,
                "reorder_level": reorder_lvl,
                "daily_sales": daily_sales,
                "lead_time_days": lead_time,
                "days_remaining": days_remaining,
                "target_stock": target_stock,
                "recommended_quantity": recommended_qty,
                "unit_price": unit_price,
                "estimated_cost_inr": estimated_cost_inr,
                "priority": priority,
            }
        )

    recommendations.sort(
        key=lambda item: (
            PRIORITY_ORDER[item["priority"]],
            item["days_remaining"] is None,
            item["days_remaining"] if item["days_remaining"] is not None else 0.0,
            item["product_id"],
        )
    )

    priority_counts = {
        "Critical": sum(1 for item in recommendations if item["priority"] == "Critical"),
        "High": sum(1 for item in recommendations if item["priority"] == "High"),
        "Medium": sum(1 for item in recommendations if item["priority"] == "Medium"),
    }

    return {
        "buffer_days_used": buffer_days,
        "total_items_to_restock": len(recommendations),
        "priority_counts": priority_counts,
        "total_recommended_units": sum(
            item["recommended_quantity"] for item in recommendations
        ),
        "total_estimated_cost_inr": round(
            sum(item["estimated_cost_inr"] for item in recommendations), 2
        ),
        "recommendations": recommendations,
    }
