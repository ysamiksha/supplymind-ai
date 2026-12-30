r"""SupplyMind AI - Editorial Streamlit interface for read-only inventory analysis.

Run locally from the project root:
    .\.venv\Scripts\streamlit.exe run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

from src.agent import (
    ask_assistant,
    create_inventory_agent,
    get_gemini_api_key,
    get_model_name,
)
from src.db import get_data_source
from src.db_inventory_tools import (
    get_inventory_summary_from_db,
    load_inventory_from_db,
    recommend_restock_from_db,
    search_products_from_db,
)
from src.inventory_tools import (
    get_inventory_summary,
    load_inventory,
    recommend_restock,
    search_products,
)

# Editorial colour palette (matches .streamlit/config.toml)
IVORY = "#FAF8F3"
OATMEAL = "#EDE8E0"
BERRY = "#805563"
SAGE = "#C5CDBD"
TAUPE = "#C9BFA9"
ESPRESSO = "#302D2B"
MUTED = "#66605B"
RULE = "#DFD9CE"

STARTER_PROMPTS = [
    "Which products are out of stock?",
    "Give me an inventory summary.",
    "How much is Electronics worth?",
    "What should we restock first?",
]

# Minimal inline SVG avatars matching the editorial palette (no external files).
SUPPLYMIND_AVATAR = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="4" fill="#805563"/>'
    '<text x="16" y="21" text-anchor="middle" font-family="Georgia, serif" '
    'font-size="16" fill="#FAF8F3">S</text></svg>'
)
USER_AVATAR = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'
    '<rect width="31" height="31" x="0.5" y="0.5" rx="4" fill="#EDE8E0" stroke="#C9BFA9"/>'
    '<text x="16" y="21" text-anchor="middle" font-family="Georgia, serif" '
    'font-size="15" fill="#302D2B">U</text></svg>'
)


def style_status_badge(value: str) -> str:
    """Return subtle editorial cell colours for stock and priority statuses."""
    styles = {
        "In-stock": "background-color: #E2E7DC; color: #353D30;",
        "Low-stock": "background-color: #EFE6D5; color: #634B2C;",
        "Out-of-stock": "background-color: #EFE0E4; color: #6D3B4A;",
        "Critical": "background-color: #EFE0E4; color: #6D3B4A;",
        "High": "background-color: #EFE6D5; color: #634B2C;",
        "Medium": "background-color: #EDE8E0; color: #302D2B;",
    }
    return styles.get(value, "")


def inject_editorial_styles() -> None:
    """Apply minimal CSS for serif headings, flat dividers, and calm spacing."""
    st.markdown(
        f"""
        <style>
            .block-container {{
                width: 100%;
                max-width: 1180px;
                box-sizing: border-box;
                padding-top: 4rem;
                padding-left: 1.5rem;
                padding-right: 1.5rem;
                padding-bottom: 2rem;
            }}
            h1, h2, h3, h4, .editorial-title, .editorial-figure {{
                font-family: Georgia, "Times New Roman", serif !important;
                color: {ESPRESSO};
                font-weight: 400;
                letter-spacing: -0.01em;
            }}
            h4 {{
                margin-top: 0.25rem;
                margin-bottom: 0.5rem;
            }}
            .editorial-title {{
                font-size: 2.2rem;
                margin-bottom: 0.1rem;
                line-height: 1.15;
            }}
            .editorial-subtitle {{
                color: {MUTED};
                font-size: 0.94rem;
                margin-bottom: 0.75rem;
            }}
            .editorial-rule {{
                border: none;
                border-top: 1px solid {RULE};
                margin: 0.85rem 0;
            }}
            .editorial-metric {{
                min-width: 0;
                overflow-wrap: break-word;
            }}
            .editorial-figure {{
                font-size: clamp(1.35rem, 2vw, 1.75rem);
                line-height: 1.15;
                margin: 0.15rem 0;
            }}
            .editorial-label {{
                color: {MUTED};
                font-size: 0.8rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
            }}
            .editorial-note {{
                color: {MUTED};
                font-size: 0.82rem;
                margin-top: 0.1rem;
            }}
            .editorial-footer {{
                color: {MUTED};
                font-size: 0.82rem;
                text-align: center;
                padding-top: 0.4rem;
            }}
            /* Calm navigation tab spacing without stripping focus indicators. */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 1.6rem;
                border-bottom: 1px solid {RULE};
            }}
            .stTabs [data-baseweb="tab"] {{
                border: none;
                padding: 0.45rem 0.15rem;
                color: {MUTED};
                background: transparent;
            }}
            .stTabs [aria-selected="true"] {{
                color: {ESPRESSO};
            }}
            .stTabs [data-baseweb="tab"]:focus-visible,
            .stButton > button:focus-visible {{
                outline: 2px solid {BERRY};
                outline-offset: 2px;
            }}
            .stButton > button {{
                border-radius: 2px;
                border: 1px solid {RULE};
                background-color: {IVORY};
                color: {ESPRESSO};
            }}
            .stButton > button:hover {{
                border-color: {BERRY};
                color: {BERRY};
                background-color: {OATMEAL};
            }}
            /* Keep chat response headings understated and conversation readable. */
            [data-testid="stChatMessage"] {{
                background-color: #F4F0E9;
                border: 1px solid {RULE};
                border-radius: 2px;
                padding: 0.7rem 0.95rem;
                margin-bottom: 0.55rem;
                max-width: 100%;
                box-sizing: border-box;
                overflow-wrap: break-word;
            }}
            [data-testid="stChatMessage"] h1,
            [data-testid="stChatMessage"] h2,
            [data-testid="stChatMessage"] h3,
            [data-testid="stChatMessage"] h4 {{
                font-size: 1.05rem !important;
                margin: 0.4rem 0 0.2rem 0;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_inr(amount: float, decimals: int = 0) -> str:
    """Format a numeric amount using Indian Rupee grouping (e.g., ₹6,90,562)."""
    rounded = round(float(amount), decimals)
    if decimals > 0:
        whole_str, frac_str = f"{rounded:.{decimals}f}".split(".")
    else:
        whole_str, frac_str = f"{int(round(rounded))}", ""

    negative = whole_str.startswith("-")
    digits = whole_str[1:] if negative else whole_str

    if len(digits) > 3:
        last_three = digits[-3:]
        rest = digits[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last_three
    else:
        formatted = digits

    sign = "-" if negative else ""
    suffix = f".{frac_str}" if frac_str else ""
    return f"{sign}₹{formatted}{suffix}"


@st.cache_data
def load_cached_inventory(data_source: str) -> pd.DataFrame:
    """Load and cache the read-only inventory dataset (MySQL or CSV fallback)."""
    if data_source == "mysql":
        return load_inventory_from_db()
    return load_inventory()


@st.cache_resource
def get_cached_agent():
    """Create and cache a stateless LangChain agent across requests.

    This agent has no checkpointer or conversation memory attached, so it
    never shares chat history or mutable user state across sessions.
    Per-user conversation history lives strictly in st.session_state.
    """
    return create_inventory_agent()


def is_api_key_ready() -> bool:
    """Check whether GEMINI_API_KEY is configured without exposing its value."""
    try:
        get_gemini_api_key()
        return True
    except ValueError:
        return False


def render_sidebar(key_ready: bool, data_source: str) -> None:
    """Render a quiet, understated sidebar with dataset and model context."""
    with st.sidebar:
        st.markdown("### SupplyMind AI")
        st.caption(
            "A read-only inventory assistant built with Python, Pandas, "
            "LangChain, Gemini, and Streamlit."
        )
        st.markdown(f'<hr class="editorial-rule">', unsafe_allow_html=True)
        st.markdown("**Dataset**")
        source_label = "MySQL (read-only)" if data_source == "mysql" else "CSV (sample)"
        st.caption(f"Source: {source_label}")
        st.caption("Synthetic sample data · 50 products · 5 categories · INR")
        st.markdown("**Assistant**")
        if key_ready:
            st.caption(f"Model: `{get_model_name()}`")
            st.caption("Status: Configured locally")
        else:
            st.caption("API key not configured in local `.env`.")
            st.caption("Overview and Inventory tabs still work offline.")


def render_overview_tab(df: pd.DataFrame, data_source: str) -> None:
    """Render the flat editorial summary sheet, charts, and category ledger."""
    summary = (
        get_inventory_summary_from_db()
        if data_source == "mysql"
        else get_inventory_summary(df)
    )
    needs_restock = summary["low_stock_count"] + summary["out_of_stock_count"]

    # Flat summary strip separated by whitespace and a bottom hairline rule.
    cols = st.columns(4)
    metrics = [
        ("Total Products", f"{summary['total_products']}", "Across 5 categories"),
        ("Units in Stock", f"{summary['total_stock_units']:,}", "Current warehouse total"),
        ("Inventory Value", format_inr(summary["total_inventory_value_inr"]), "Valuation in INR"),
        (
            "Needs Restock",
            f"{needs_restock}",
            f"{summary['out_of_stock_count']} out · {summary['low_stock_count']} low",
        ),
    ]
    for col, (label, value, note) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class="editorial-metric">
                    <div class="editorial-label">{label}</div>
                    <div class="editorial-figure">{value}</div>
                    <div class="editorial-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<hr class="editorial-rule">', unsafe_allow_html=True)

    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.markdown("#### Value by Category (INR)")
        cat_df = pd.DataFrame(summary["category_breakdown"])
        cat_df["value_label"] = cat_df["inventory_value_inr"].apply(format_inr)
        max_val = float(cat_df["inventory_value_inr"].max()) * 1.32

        value_base = alt.Chart(cat_df).encode(
            x=alt.X(
                "inventory_value_inr:Q",
                title=None,
                scale=alt.Scale(domain=[0, max_val]),
                axis=alt.Axis(grid=False, format="~s"),
            ),
            y=alt.Y(
                "category:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelLimit=165),
            ),
        )
        value_bars = value_base.mark_bar(color=BERRY, size=20).encode(
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("inventory_value_inr:Q", title="Value (INR)", format=",.2f"),
                alt.Tooltip("stock_units:Q", title="Units"),
            ]
        )
        value_labels = value_base.mark_text(
            align="left", dx=6, color=ESPRESSO, fontSize=11.5
        ).encode(text="value_label:N")

        value_chart = (
            (value_bars + value_labels)
            .properties(
                width="container",
                height=200,
                autosize=alt.AutoSizeParams(type="fit", contains="padding"),
                background=IVORY,
            )
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=ESPRESSO, domainColor=RULE, tickColor=RULE)
        )
        st.altair_chart(value_chart, width="stretch")

    with chart_right:
        st.markdown("#### Stock Status Breakdown")
        status_df = pd.DataFrame(
            [
                {"Status": "In-stock", "Products": summary["in_stock_count"]},
                {"Status": "Low-stock", "Products": summary["low_stock_count"]},
                {"Status": "Out-of-stock", "Products": summary["out_of_stock_count"]},
            ]
        )
        max_count = float(status_df["Products"].max()) * 1.24

        status_base = alt.Chart(status_df).encode(
            x=alt.X(
                "Products:Q",
                title=None,
                scale=alt.Scale(domain=[0, max_count]),
                axis=alt.Axis(grid=False),
            ),
            y=alt.Y(
                "Status:N",
                sort=["In-stock", "Low-stock", "Out-of-stock"],
                title=None,
                axis=alt.Axis(labelLimit=120),
            ),
        )
        status_bars = status_base.mark_bar(size=22).encode(
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["In-stock", "Low-stock", "Out-of-stock"],
                    range=[SAGE, TAUPE, BERRY],
                ),
                legend=None,
            ),
            tooltip=["Status:N", "Products:Q"],
        )
        status_labels = status_base.mark_text(
            align="left", dx=6, color=ESPRESSO, fontSize=11.5
        ).encode(text="Products:Q")

        status_chart = (
            (status_bars + status_labels)
            .properties(
                width="container",
                height=200,
                autosize=alt.AutoSizeParams(type="fit", contains="padding"),
                background=IVORY,
            )
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=ESPRESSO, domainColor=RULE, tickColor=RULE)
        )
        st.altair_chart(status_chart, width="stretch")

    st.markdown('<hr class="editorial-rule">', unsafe_allow_html=True)
    st.markdown("#### Category Ledger")
    ledger_df = pd.DataFrame(summary["category_breakdown"]).rename(
        columns={
            "category": "Category",
            "product_count": "Products",
            "stock_units": "Units",
            "inventory_value_inr": "Value (INR)",
        }
    )
    ledger_df["Value (INR)"] = ledger_df["Value (INR)"].apply(lambda v: format_inr(v, decimals=2))
    st.dataframe(ledger_df, hide_index=True, width="stretch")


def render_inventory_tab(df: pd.DataFrame, data_source: str) -> None:
    """Render the searchable catalog and explainable restock schedule."""
    st.markdown("#### Product Catalog")

    f_col1, f_col2, f_col3 = st.columns([2, 1.2, 1.2])
    with f_col1:
        query = st.text_input(
            "Search",
            placeholder="Product ID, name, category, or supplier",
            label_visibility="collapsed",
        )
    with f_col2:
        categories = ["All categories"] + sorted(str(c) for c in df["category"].unique())
        selected_category = st.selectbox(
            "Category",
            categories,
            label_visibility="collapsed",
        )
    with f_col3:
        selected_status = st.selectbox(
            "Status",
            ["All statuses", "In-stock", "Low-stock", "Out-of-stock"],
            label_visibility="collapsed",
        )

    # Reuse parameterized SQL search (MySQL) or Phase 3 search_products() (CSV).
    if query.strip():
        matched_rows = (
            search_products_from_db(query.strip(), field="all")
            if data_source == "mysql"
            else search_products(query.strip(), field="all", df=df)
        )
        filtered = pd.DataFrame(matched_rows)
    else:
        filtered = df.copy()

    if not filtered.empty:
        filtered["Status"] = "In-stock"
        filtered.loc[
            (filtered["stock_quantity"] > 0)
            & (filtered["stock_quantity"] <= filtered["reorder_level"]),
            "Status",
        ] = "Low-stock"
        filtered.loc[filtered["stock_quantity"] == 0, "Status"] = "Out-of-stock"

        if selected_category != "All categories":
            filtered = filtered[filtered["category"] == selected_category]
        if selected_status != "All statuses":
            filtered = filtered[filtered["Status"] == selected_status]

    st.caption(f"Showing {len(filtered)} of {len(df)} products.")

    if filtered.empty:
        st.info("No products match the current filters.")
    else:
        display_df = filtered[
            [
                "product_id",
                "product_name",
                "category",
                "stock_quantity",
                "reorder_level",
                "unit_price",
                "supplier",
                "Status",
            ]
        ].copy()
        display_df["unit_price"] = display_df["unit_price"].apply(
            lambda p: format_inr(p, decimals=2)
        )
        display_df = display_df.rename(
            columns={
                "product_id": "ID",
                "product_name": "Product",
                "category": "Category",
                "stock_quantity": "Stock",
                "reorder_level": "Reorder At",
                "unit_price": "Unit Price",
                "supplier": "Supplier",
            }
        )
        styled_catalog = display_df.style.map(style_status_badge, subset=["Status"])
        st.dataframe(styled_catalog, hide_index=True, width="stretch")

    st.markdown('<hr class="editorial-rule">', unsafe_allow_html=True)
    st.markdown("#### Restock Schedule")

    slider_col, summary_col = st.columns([1.2, 2])
    with slider_col:
        buffer_days = st.slider("Safety buffer (days)", min_value=0, max_value=30, value=7)

    restock = (
        recommend_restock_from_db(buffer_days=buffer_days)
        if data_source == "mysql"
        else recommend_restock(buffer_days=buffer_days, df=df)
    )
    with summary_col:
        counts = restock["priority_counts"]
        st.markdown(
            f"""
            <div style="padding-top: 1.1rem; color: {ESPRESSO}; font-size: 0.94rem; overflow-wrap: break-word;">
                <strong>{restock['total_items_to_restock']}</strong> items to restock
                &nbsp;·&nbsp; <strong>{restock['total_recommended_units']:,}</strong> units
                &nbsp;·&nbsp; Est. cost <strong>{format_inr(restock['total_estimated_cost_inr'], decimals=2)}</strong>
            </div>
            <div class="editorial-note">
                {counts['Critical']} critical &nbsp;·&nbsp; {counts['High']} high &nbsp;·&nbsp; {counts['Medium']} medium
            </div>
            """,
            unsafe_allow_html=True,
        )

    rec_df = pd.DataFrame(restock["recommendations"])
    if not rec_df.empty:
        rec_display = rec_df[
            [
                "priority",
                "product_id",
                "product_name",
                "stock_quantity",
                "days_remaining",
                "lead_time_days",
                "recommended_quantity",
                "estimated_cost_inr",
            ]
        ].copy()
        rec_display["estimated_cost_inr"] = rec_display["estimated_cost_inr"].apply(
            lambda v: format_inr(v, decimals=2)
        )
        rec_display = rec_display.rename(
            columns={
                "priority": "Priority",
                "product_id": "ID",
                "product_name": "Product",
                "stock_quantity": "Stock",
                "days_remaining": "Days Left",
                "lead_time_days": "Lead Time (d)",
                "recommended_quantity": "Order Qty",
                "estimated_cost_inr": "Est. Cost",
            }
        )
        styled_rec = rec_display.style.map(style_status_badge, subset=["Priority"])
        st.dataframe(styled_rec, hide_index=True, width="stretch")

    with st.expander("Method & formula"):
        st.markdown(
            """
            For every product at or below its reorder level:
            - **Days remaining** = `stock_quantity / daily_sales`
            - **Target stock** = `max(ceil(daily_sales × (lead_time_days + buffer_days)), reorder_level)`
            - **Order quantity** = `max(0, target_stock - stock_quantity)`
            - **Estimated cost (INR)** = `order_quantity × unit_price`

            Priority levels: **Critical** (out of stock), **High** (runs out before supplier delivery), and **Medium** (covered during delivery).
            """
        )


def render_assistant_tab(key_ready: bool) -> None:
    """Render the calm Inventory Assistant workspace backed by Phase 4's agent."""
    st.markdown("#### Inventory Assistant")
    st.caption(
        "Ask about stock levels, products, suppliers, INR valuations, or restocking. "
        "Read-only — cannot modify inventory or place orders."
    )

    if not key_ready:
        st.info(
            "GEMINI_API_KEY is not configured in your local `.env` file. "
            "Copy `.env.example` to `.env`, add your key locally, and reload this page. "
            "The Overview and Inventory tabs work without an API key."
        )
        return

    # Keep conversation history strictly per browser session.
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    pending_prompt = None
    if not st.session_state["messages"]:
        st.caption("Suggested questions:")
        p_cols = st.columns(2)
        for idx, prompt_text in enumerate(STARTER_PROMPTS):
            with p_cols[idx % 2]:
                if st.button(prompt_text, key=f"starter_{idx}", width="stretch"):
                    pending_prompt = prompt_text
    else:
        if st.button("Clear conversation"):
            st.session_state["messages"] = []
            st.rerun()

    # Keep the conversation thread grouped above the chat input box.
    conversation_box = st.container()
    with conversation_box:
        for message in st.session_state["messages"]:
            avatar = SUPPLYMIND_AVATAR if message["role"] == "assistant" else USER_AVATAR
            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

    # Place chat input naturally below the conversation inside this tab.
    typed_prompt = st.chat_input("Ask an inventory question...")
    user_prompt = pending_prompt or typed_prompt

    if user_prompt:
        st.session_state["messages"].append({"role": "user", "content": user_prompt})
        with conversation_box:
            with st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(user_prompt)

            with st.chat_message("assistant", avatar=SUPPLYMIND_AVATAR):
                with st.spinner("Consulting inventory data..."):
                    try:
                        agent = get_cached_agent()
                        reply = ask_assistant(user_prompt, agent=agent)
                    except ValueError as exc:
                        reply = str(exc)
                st.markdown(reply)

        st.session_state["messages"].append({"role": "assistant", "content": reply})


def main() -> None:
    """Configure page layout, theme, and tabs."""
    st.set_page_config(
        page_title="SupplyMind AI",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_editorial_styles()

    key_ready = is_api_key_ready()
    data_source = get_data_source()
    render_sidebar(key_ready, data_source)

    st.markdown('<div class="editorial-title">SupplyMind AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="editorial-subtitle">'
        "Inventory ledger, restocking notes, and conversational assistant"
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        df = load_cached_inventory(data_source)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        st.error(f"Could not load inventory dataset ({data_source}): {exc}")
        return

    tab_overview, tab_inventory, tab_assistant = st.tabs(
        ["Overview", "Inventory", "Assistant"]
    )

    with tab_overview:
        render_overview_tab(df, data_source)
    with tab_inventory:
        render_inventory_tab(df, data_source)
    with tab_assistant:
        render_assistant_tab(key_ready)

    st.markdown('<hr class="editorial-rule">', unsafe_allow_html=True)
    st.markdown(
        '<div class="editorial-footer">Designed &amp; developed by Samiksha Yadav.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
