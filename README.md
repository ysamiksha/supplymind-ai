# SupplyMind AI

An agentic AI-powered, read-only inventory management assistant built with Python, Pandas, MySQL, LangChain, Google Gemini, and Streamlit.

> **Disclaimer:** This project uses **synthetic sample data** (`data/inventory.csv`, 50 products across 5 categories, priced in INR) solely for learning and demonstration. It does not contain real company or personal data.

## Features

- **Editorial Streamlit Dashboard (`app.py`):** Three focused tabs — **Overview** (summary figures, minimal Altair charts, category ledger), **Inventory** (search, category/status filters, configurable restock schedule), and **Inventory Assistant** (chat interface with suggested questions).
- **Read-Only Inventory Tools (`src/inventory_tools.py` & `src/db_inventory_tools.py`):** Stock alerts, out-of-stock lookup, summary totals, case-insensitive search, INR valuation, and explainable restock recommendations.
- **Single LangChain Agent (`src/agent.py` & `src/langchain_tools.py`):** Uses Google Gemini (`gemini-3.5-flash-lite` by default) to understand natural-language questions, pick the matching read-only tool, and explain exact tool outputs in INR.
- **MySQL 8.0 + CSV Fallback:** Supports a restricted `SELECT`-only MySQL user (`supplymind_reader`) via `mysql-connector-python` with parameterized SQL queries, while keeping `data/inventory.csv` as an offline fallback.
- **CLI Demo (`cli_demo.py`):** Simple interactive terminal chat for testing the agent directly.

## Architecture

```text
User (Streamlit UI / CLI Demo)
        │
        ├── Overview & Inventory Tabs ────────────┐
        │                                         ▼
        └── Inventory Assistant Tab        DATA_SOURCE switch
                │                       ┌─────────┴─────────┐
                ▼                       ▼                   ▼
        Single LangChain Agent    MySQL 8.0 (SELECT)   CSV Dataset
          (Gemini + Prompt)      (db_inventory_tools) (inventory_tools)
                │                       ▲                   ▲
                ▼                       └─────────┬─────────┘
        7 Read-Only @tool Wrappers (langchain_tools.py)
```

## Project Structure

```text
supplymind-ai/
├── .streamlit/config.toml        # Editorial theme palette (no secrets)
├── data/
│   ├── inventory.csv             # Synthetic 50-product dataset (INR)
│   └── README.md                 # Dataset column documentation
├── scripts/
│   └── import_csv_to_mysql.py    # Idempotent CSV -> MySQL import script
├── sql/
│   ├── schema.sql                # Creates supplymind_ai DB and products table
│   └── create_readonly_user.sql  # Template for SELECT-only MySQL user
├── src/
│   ├── agent.py                  # Gemini LLM, system prompt, error handling
│   ├── db.py                     # .env loader and MySQL connection helper
│   ├── db_inventory_tools.py     # Parameterized read-only SQL queries
│   ├── inventory_tools.py        # Pandas inventory analysis functions
│   └── langchain_tools.py        # 7 read-only @tool wrappers (MySQL or CSV)
├── tests/
│   ├── test_agent.py             # Offline mocked agent & tool tests
│   ├── test_inventory_tools.py   # Pandas & formula unit tests
│   └── test_mysql_tools.py       # Offline mocked SQL & security tests
├── app.py                        # Streamlit web application
├── cli_demo.py                   # Interactive command-line demo
├── .env.example                  # Safe placeholder environment template
└── requirements.txt              # Python dependencies
```

## Setup Guide

### 1. Python Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Environment Variables

Copy `.env.example` to `.env` and fill in your local values (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

Required variables:

- `GEMINI_API_KEY` — your Google AI Studio API key (required for the AI assistant; Overview and Inventory tabs work without it).
- `DATA_SOURCE` — `mysql` (primary read-only database mode) or `csv` (manual offline fallback). If `DATA_SOURCE=mysql` and MySQL is unreachable, the app displays a clear, password-redacted error rather than silently switching to CSV.
- `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DATABASE`, `MYSQL_USER`, `MYSQL_PASSWORD` — read-only MySQL credentials (used only when `DATA_SOURCE=mysql`).

### 3. Optional MySQL 8.0 Setup

1. Ensure MySQL Server 8.0 is running.
2. Execute `sql/schema.sql` in MySQL Workbench (or `mysql -u root -p < sql\schema.sql`) to create the `supplymind_ai` database and `products` table.
3. Copy `sql/create_readonly_user.sql` into a new MySQL Workbench query tab, replace the placeholder password with your own strong password, and execute it. *(Do not save real passwords in `sql/create_readonly_user.sql`.)*
4. Import the 50 synthetic products (prompts securely for your admin password at runtime):
   ```powershell
   .\.venv\Scripts\python.exe scripts\import_csv_to_mysql.py
   ```
5. Update your local `.env` with `DATA_SOURCE=mysql` and the `supplymind_reader` credentials.

## Running the Project

```powershell
# Launch the Streamlit web app
.\.venv\Scripts\streamlit.exe run app.py

# Or test the assistant in the terminal
.\.venv\Scripts\python.exe cli_demo.py

# Run all offline automated unit tests
.\.venv\Scripts\python.exe -m unittest discover -v -s tests
```

## Security Notes

- Real API keys and database passwords belong **only** in your local ignored `.env` file.
- The application connects to MySQL using a restricted `SELECT`-only account (`supplymind_reader`).
- All SQL queries are hand-written and parameterized (`%s` placeholders) with an explicit column allow-list — the LLM never generates arbitrary SQL.
- The assistant is strictly read-only and cannot modify stock levels or place orders.
