# Inventory Dataset (`inventory.csv`)

> **Disclaimer:** `inventory.csv` contains **synthetic sample data** created purely for learning, testing, and demonstrating **SupplyMind AI**. It does **not** represent real company inventory, sales, pricing, or supplier records.

## Overview

- **File:** `data/inventory.csv`
- **Rows:** 50 products (10 products across each of 5 categories)
- **Categories:** Electronics, Office Supplies, Home & Kitchen, Personal Care, Groceries & Beverages
- **Stock Status Mix:** Includes in-stock, low-stock, and out-of-stock products
- **Currency:** Indian Rupees (**INR**). Prices are stored as plain numeric values (without `₹`) so Pandas can perform calculations directly.

## Columns

| Column | Type | Description |
| :--- | :--- | :--- |
| `product_id` | String | Unique product identifier (e.g., `PRD-001`). |
| `product_name` | String | Name of the product. |
| `category` | String | Product category used for grouping and filtering. |
| `stock_quantity` | Integer | Current units available in stock (`0` means out of stock). |
| `reorder_level` | Integer | Threshold at or below which the product should be reordered. |
| `unit_price` | Float | Price per unit in INR (stored without currency symbols). |
| `supplier` | String | Fictional supplier name for the product. |
| `daily_sales` | Float | Estimated average units sold per day. |
| `lead_time_days` | Integer | Days required for a restock order to arrive after ordering. |
