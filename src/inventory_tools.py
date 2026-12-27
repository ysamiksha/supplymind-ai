"""Reusable Pandas functions for analyzing the SupplyMind AI inventory dataset.

All monetary values are in Indian Rupees (INR), matching data/inventory.csv.
These plain functions are designed to be easy to read, test, and wrap later
as LangChain tools.
"""

import math
from pathlib import Path
from typing import Any

import pandas as pd

# Build the default path relative to this file so it works from any folder.
DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "inventory.csv"

REQUIRED_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "stock_quantity",
    "reorder_level",
    "unit_price",
    "supplier",
    "daily_sales",
    "lead_time_days",
]

SEARCHABLE_FIELDS = ["product_id", "product_name", "category", "supplier"]

# Used to sort restock recommendations from most urgent to least urgent.
PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2}


def _get_dataframe(df: pd.DataFrame | None) -> pd.DataFrame:
    """Return a copy of the given DataFrame, or load the default CSV."""
    if df is None:
        return load_inventory()
    return df.copy()


def _calculate_days_remaining(stock_quantity: float, daily_sales: float) -> float | None:
    """Estimate how many days of stock are left, avoiding division by zero."""
    if daily_sales <= 0:
        return None
    return round(float(stock_quantity) / float(daily_sales), 1)


def _row_to_clean_dict(row: pd.Series) -> dict[str, Any]:
    """Convert one inventory row into a dict with standard Python types."""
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


def load_inventory(csv_path: str | Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load and validate the inventory CSV dataset using Pandas.

    Args:
        csv_path: Path to the inventory CSV file.

    Returns:
        A validated pandas DataFrame containing the inventory records.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing or values are invalid.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Inventory file not found: {path}")

    df = pd.read_csv(path)

    # Check that every required column is present.
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required column(s): {', '.join(missing_columns)}")

    # Ensure there are no empty/missing values in required columns.
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Inventory dataset contains missing values in required columns.")

    # Basic sanity checks on numeric columns.
    if (df["stock_quantity"] < 0).any():
        raise ValueError("stock_quantity cannot be negative.")
    if (df["unit_price"] < 0).any():
        raise ValueError("unit_price cannot be negative.")
    if (df["daily_sales"] < 0).any():
        raise ValueError("daily_sales cannot be negative.")
    if (df["reorder_level"] <= 0).any():
        raise ValueError("reorder_level must be greater than zero.")
    if (df["lead_time_days"] <= 0).any():
        raise ValueError("lead_time_days must be greater than zero.")

    return df


def get_low_stock(df: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    """Find products with positive stock at or below their reorder level.

    Args:
        df: Optional inventory DataFrame. Loads the default CSV if omitted.

    Returns:
        A list of low-stock product dictionaries sorted by fewest days remaining.
    """
    data = _get_dataframe(df)

    # Exclude out-of-stock items (stock_quantity == 0), which have their own function.
    low_stock_df = data[
        (data["stock_quantity"] > 0) & (data["stock_quantity"] <= data["reorder_level"])
    ]

    results: list[dict[str, Any]] = []
    for _, row in low_stock_df.iterrows():
        item = _row_to_clean_dict(row)
        item["shortfall"] = int(row["reorder_level"] - row["stock_quantity"])
        item["days_remaining"] = _calculate_days_remaining(
            row["stock_quantity"], row["daily_sales"]
        )
        results.append(item)

    # Sort most urgent first; put items with unknown days_remaining (daily_sales == 0) last.
    results.sort(
        key=lambda item: (
            item["days_remaining"] is None,
            item["days_remaining"] if item["days_remaining"] is not None else 0.0,
            item["product_id"],
        )
    )
    return results


def get_out_of_stock(df: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    """Find products that currently have zero units in stock.

    Args:
        df: Optional inventory DataFrame. Loads the default CSV if omitted.

    Returns:
        A list of out-of-stock product dictionaries sorted by product_id.
    """
    data = _get_dataframe(df)
    out_df = data[data["stock_quantity"] == 0].sort_values(by="product_id")

    return [_row_to_clean_dict(row) for _, row in out_df.iterrows()]


def get_inventory_summary(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Calculate high-level inventory counts, total units, and INR value.

    Args:
        df: Optional inventory DataFrame. Loads the default CSV if omitted.

    Returns:
        A dictionary containing overall stock metrics and a category breakdown.
    """
    data = _get_dataframe(df)

    in_stock_count = int((data["stock_quantity"] > data["reorder_level"]).sum())
    low_stock_count = int(
        ((data["stock_quantity"] > 0) & (data["stock_quantity"] <= data["reorder_level"])).sum()
    )
    out_of_stock_count = int((data["stock_quantity"] == 0).sum())
    total_value_inr = round(float((data["stock_quantity"] * data["unit_price"]).sum()), 2)

    category_breakdown: list[dict[str, Any]] = []
    for category, group in data.groupby("category", sort=True):
        category_breakdown.append(
            {
                "category": str(category),
                "product_count": int(len(group)),
                "stock_units": int(group["stock_quantity"].sum()),
                "inventory_value_inr": round(
                    float((group["stock_quantity"] * group["unit_price"]).sum()), 2
                ),
            }
        )

    return {
        "total_products": int(len(data)),
        "total_stock_units": int(data["stock_quantity"].sum()),
        "in_stock_count": in_stock_count,
        "low_stock_count": low_stock_count,
        "out_of_stock_count": out_of_stock_count,
        "total_categories": int(data["category"].nunique()),
        "total_suppliers": int(data["supplier"].nunique()),
        "total_inventory_value_inr": total_value_inr,
        "category_breakdown": category_breakdown,
    }


def search_products(
    query: str,
    field: str = "all",
    df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Search inventory products using a case-insensitive text match.

    Args:
        query: Text to search for (for example, "PRD-001" or "charger").
        field: Column to search: "all", "product_id", "product_name",
            "category", or "supplier".
        df: Optional inventory DataFrame. Loads the default CSV if omitted.

    Returns:
        A list of matching product dictionaries sorted by product_id.

    Raises:
        ValueError: If field is not one of the allowed options.
    """
    allowed_fields = ["all"] + SEARCHABLE_FIELDS
    selected_field = field.strip().lower()
    if selected_field not in allowed_fields:
        raise ValueError(
            f"Invalid search field '{field}'. Choose from: {', '.join(allowed_fields)}"
        )

    clean_query = query.strip()
    if not clean_query:
        return []

    data = _get_dataframe(df)

    # regex=False ensures characters like '&' or '(' are treated as plain text.
    if selected_field == "all":
        match_mask = pd.Series(False, index=data.index)
        for col in SEARCHABLE_FIELDS:
            match_mask = match_mask | data[col].astype(str).str.contains(
                clean_query, case=False, na=False, regex=False
            )
    else:
        match_mask = data[selected_field].astype(str).str.contains(
            clean_query, case=False, na=False, regex=False
        )

    matched_df = data[match_mask].sort_values(by="product_id")
    return [_row_to_clean_dict(row) for _, row in matched_df.iterrows()]


def calculate_inventory_value(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Calculate total inventory value in INR (stock_quantity * unit_price).

    Args:
        category: Optional category name to filter by (case-insensitive).
        df: Optional inventory DataFrame. Loads the default CSV if omitted.

    Returns:
        A dictionary with total INR value, units, product count,
        value_by_category, and top_5_products_by_value.

    Raises:
        ValueError: If the requested category does not exist in the dataset.
    """
    data = _get_dataframe(df)
    data["item_value_inr"] = data["stock_quantity"] * data["unit_price"]

    selected_category = None
    if category is not None and category.strip():
        target = category.strip().lower()
        filtered = data[data["category"].astype(str).str.lower() == target]
        if filtered.empty:
            valid_categories = sorted(str(c) for c in data["category"].unique())
            raise ValueError(
                f"Category '{category}' not found. Valid categories: {', '.join(valid_categories)}"
            )
        selected_category = str(filtered["category"].iloc[0])
        data = filtered

    # Group total INR value by category (highest value first).
    value_by_category: list[dict[str, Any]] = []
    grouped = data.groupby("category", as_index=False)["item_value_inr"].sum()
    grouped = grouped.sort_values(by="item_value_inr", ascending=False)
    for _, row in grouped.iterrows():
        value_by_category.append(
            {
                "category": str(row["category"]),
                "value_inr": round(float(row["item_value_inr"]), 2),
            }
        )

    # List the top 5 products contributing the most INR inventory value.
    top_df = data.sort_values(by="item_value_inr", ascending=False).head(5)
    top_products: list[dict[str, Any]] = []
    for _, row in top_df.iterrows():
        top_products.append(
            {
                "product_id": str(row["product_id"]),
                "product_name": str(row["product_name"]),
                "category": str(row["category"]),
                "stock_quantity": int(row["stock_quantity"]),
                "unit_price": round(float(row["unit_price"]), 2),
                "inventory_value_inr": round(float(row["item_value_inr"]), 2),
            }
        )

    return {
        "filter_category": selected_category,
        "product_count": int(len(data)),
        "total_units": int(data["stock_quantity"].sum()),
        "total_value_inr": round(float(data["item_value_inr"].sum()), 2),
        "value_by_category": value_by_category,
        "top_5_products_by_value": top_products,
    }


def recommend_restock(
    buffer_days: int = 7,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Generate explainable restock recommendations for low and out-of-stock items.

    Formula for each product where stock_quantity <= reorder_level:
      1. days_remaining = stock_quantity / daily_sales (None if daily_sales == 0)
      2. target_stock = max(ceil(daily_sales * (lead_time_days + buffer_days)), reorder_level)
      3. recommended_quantity = max(0, target_stock - stock_quantity)
      4. estimated_cost_inr = round(recommended_quantity * unit_price, 2)

    Priority levels:
      - Critical: Out of stock (stock_quantity == 0)
      - High: Low stock AND will run out before delivery (days_remaining < lead_time_days)
      - Medium: Low stock AND stock lasts until delivery (or daily_sales == 0)

    Args:
        buffer_days: Extra days of safety stock to cover (default: 7).
        df: Optional inventory DataFrame. Loads the default CSV if omitted.

    Returns:
        A dictionary containing sorted recommendations and overall restock totals.

    Raises:
        ValueError: If buffer_days is not a non-negative integer.
    """
    if isinstance(buffer_days, bool) or not isinstance(buffer_days, int) or buffer_days < 0:
        raise ValueError("buffer_days must be a non-negative whole number.")

    data = _get_dataframe(df)
    restock_df = data[data["stock_quantity"] <= data["reorder_level"]]

    recommendations: list[dict[str, Any]] = []
    for _, row in restock_df.iterrows():
        stock_qty = int(row["stock_quantity"])
        reorder_lvl = int(row["reorder_level"])
        unit_price = float(row["unit_price"])
        daily_sales = float(row["daily_sales"])
        lead_time = int(row["lead_time_days"])

        days_remaining = _calculate_days_remaining(stock_qty, daily_sales)

        # Cover delivery time plus safety buffer, and never target below reorder_level.
        coverage_units = math.ceil(daily_sales * (lead_time + buffer_days))
        target_stock = max(int(coverage_units), reorder_lvl)

        # Keep recommended order quantity as a non-negative whole number.
        recommended_qty = max(0, int(target_stock - stock_qty))
        estimated_cost_inr = round(recommended_qty * unit_price, 2)

        # Assign a simple, explainable priority level.
        if stock_qty == 0:
            priority = "Critical"
        elif days_remaining is not None and days_remaining < lead_time:
            priority = "High"
        else:
            priority = "Medium"

        recommendations.append(
            {
                "product_id": str(row["product_id"]),
                "product_name": str(row["product_name"]),
                "category": str(row["category"]),
                "supplier": str(row["supplier"]),
                "stock_quantity": stock_qty,
                "reorder_level": reorder_lvl,
                "daily_sales": round(daily_sales, 2),
                "lead_time_days": lead_time,
                "days_remaining": days_remaining,
                "target_stock": target_stock,
                "recommended_quantity": recommended_qty,
                "unit_price": round(unit_price, 2),
                "estimated_cost_inr": estimated_cost_inr,
                "priority": priority,
            }
        )

    # Sort by priority (Critical -> High -> Medium), then fewest days remaining.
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
