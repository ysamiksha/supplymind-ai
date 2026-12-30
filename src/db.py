"""MySQL connection helper for SupplyMind AI.

Reads read-only database credentials from the local ignored .env file.
Never hardcodes, prints, or logs database passwords.
"""

import os
from pathlib import Path
from typing import Any

import mysql.connector
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
PLACEHOLDER_PASSWORD = "your_readonly_mysql_password_here"


def get_data_source() -> str:
    """Return the configured data source: 'mysql' or 'csv' (default)."""
    load_dotenv(dotenv_path=ENV_PATH)
    source = os.getenv("DATA_SOURCE", "csv").strip().lower()
    return "mysql" if source == "mysql" else "csv"


def get_mysql_config() -> dict[str, Any]:
    """Load and validate read-only MySQL connection settings from .env.

    Raises:
        ValueError: If required variables are missing or still placeholders.
    """
    load_dotenv(dotenv_path=ENV_PATH)

    host = os.getenv("MYSQL_HOST", "localhost").strip()
    port_text = os.getenv("MYSQL_PORT", "3306").strip()
    database = os.getenv("MYSQL_DATABASE", "supplymind_ai").strip()
    user = os.getenv("MYSQL_USER", "").strip()
    password = os.getenv("MYSQL_PASSWORD", "")

    if not user or not password or password.strip() == PLACEHOLDER_PASSWORD:
        raise ValueError(
            "MySQL credentials are missing or still set to placeholders. "
            "Set MYSQL_USER and MYSQL_PASSWORD in your local .env file."
        )

    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError("MYSQL_PORT must be a valid integer (for example, 3306).") from exc

    return {
        "host": host,
        "port": port,
        "database": database,
        "user": user,
        "password": password,
        "connection_timeout": 10,
    }


def is_mysql_configured() -> bool:
    """Check whether MySQL settings are present without exposing any password."""
    try:
        get_mysql_config()
        return True
    except ValueError:
        return False


def get_db_connection():
    """Open and return a read-only MySQL connection using .env settings.

    Raises:
        RuntimeError: If connecting to MySQL fails (password is always redacted).
    """
    config = get_mysql_config()
    password = str(config["password"])
    try:
        return mysql.connector.connect(**config)
    except mysql.connector.Error as exc:
        safe_msg = str(exc).replace(password, "[REDACTED]") if password else str(exc)
        raise RuntimeError(f"Could not connect to MySQL: {safe_msg}") from exc
