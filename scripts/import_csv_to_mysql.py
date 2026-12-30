r"""One-time script to import data/inventory.csv into MySQL (supplymind_ai.products).

Prompts for your MySQL admin username and password securely at runtime using
getpass, so your root password never needs to be saved in .env or source code.

Safe to re-run: uses INSERT ... ON DUPLICATE KEY UPDATE so no duplicates are created.

Run from the project root:
    .\.venv\Scripts\python.exe scripts\import_csv_to_mysql.py
"""

import getpass
import sys
from pathlib import Path

import mysql.connector
from mysql.connector import Error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inventory_tools import load_inventory

UPSERT_SQL = """
INSERT INTO products (
    product_id,
    product_name,
    category,
    stock_quantity,
    reorder_level,
    unit_price,
    supplier,
    daily_sales,
    lead_time_days
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    product_name   = VALUES(product_name),
    category       = VALUES(category),
    stock_quantity = VALUES(stock_quantity),
    reorder_level  = VALUES(reorder_level),
    unit_price     = VALUES(unit_price),
    supplier       = VALUES(supplier),
    daily_sales    = VALUES(daily_sales),
    lead_time_days = VALUES(lead_time_days);
"""


def main() -> None:
    """Load data/inventory.csv and upsert all rows into MySQL."""
    df = load_inventory()
    print(f"Loaded {len(df)} products from data/inventory.csv.")

    host = input("MySQL host [localhost]: ").strip() or "localhost"
    port_text = input("MySQL port [3306]: ").strip() or "3306"
    database = input("MySQL database [supplymind_ai]: ").strip() or "supplymind_ai"
    admin_user = input("MySQL admin user [root]: ").strip() or "root"
    admin_password = getpass.getpass(f"Password for {admin_user} (hidden): ")

    try:
        port = int(port_text)
    except ValueError:
        print("Error: port must be a valid integer (e.g., 3306).")
        return

    connection = None
    cursor = None
    try:
        connection = mysql.connector.connect(
            host=host,
            port=port,
            database=database,
            user=admin_user,
            password=admin_password,
            connection_timeout=10,
        )
        cursor = connection.cursor()

        rows = [
            (
                str(row["product_id"]),
                str(row["product_name"]),
                str(row["category"]),
                int(row["stock_quantity"]),
                int(row["reorder_level"]),
                round(float(row["unit_price"]), 2),
                str(row["supplier"]),
                round(float(row["daily_sales"]), 2),
                int(row["lead_time_days"]),
            )
            for _, row in df.iterrows()
        ]

        cursor.executemany(UPSERT_SQL, rows)
        connection.commit()

        cursor.execute("SELECT COUNT(*) FROM products;")
        total_in_db = cursor.fetchone()[0]
        print(f"Import complete. Total rows in '{database}.products': {total_in_db}")
    except Error as exc:
        safe_msg = str(exc).replace(admin_password, "[REDACTED]") if admin_password else str(exc)
        print(f"MySQL error during import: {safe_msg}")
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


if __name__ == "__main__":
    main()
