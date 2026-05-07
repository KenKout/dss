from __future__ import annotations

from pathlib import Path

import altair as alt
import duckdb
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
WAREHOUSE_PATH = PROJECT_ROOT / "warehouse" / "retail_forecast.duckdb"

PALETTE = {
    "primary": "#1E40AF",
    "secondary": "#3B82F6",
    "accent": "#F59E0B",
    "background": "#F8FAFC",
    "ink": "#0F172A",
    "muted": "#475569",
    "line": "#DBEAFE",
    "danger": "#B91C1C",
    "success": "#047857",
}


SCHEMA_CATALOG = pd.DataFrame(
    [
        {
            "Object": "dim_date",
            "Layer": "Dimension",
            "Grain": "One row per calendar date",
            "Decision use": "Daily and weekly planning windows.",
        },
        {
            "Object": "dim_time",
            "Layer": "Dimension",
            "Grain": "One row per hour",
            "Decision use": "Hourly demand and stockout-risk patterns.",
        },
        {
            "Object": "dim_store",
            "Layer": "Dimension",
            "Grain": "One row per store/location",
            "Decision use": "Store-level order planning.",
        },
        {
            "Object": "dim_product",
            "Layer": "Dimension",
            "Grain": "One row per product/category/subcategory",
            "Decision use": "Category and product portfolio analysis.",
        },
        {
            "Object": "dim_promotion",
            "Layer": "Dimension",
            "Grain": "One row per promotion/holiday/discount context",
            "Decision use": "Understand event-driven demand spikes.",
        },
        {
            "Object": "dim_model",
            "Layer": "Dimension",
            "Grain": "One row per forecasting model",
            "Decision use": "Trace which model produced recommendations.",
        },
        {
            "Object": "fact_demand_hourly",
            "Layer": "Fact",
            "Grain": "Store-product-hour",
            "Decision use": "Observed demand, true demand, latent gap, stockout, price, discount.",
        },
        {
            "Object": "fact_forecast_hourly",
            "Layer": "Fact",
            "Grain": "Store-product-hour-model",
            "Decision use": "Forecast units by model and planning horizon.",
        },
        {
            "Object": "fact_inventory_recommendation",
            "Layer": "Fact",
            "Grain": "Store-product-hour",
            "Decision use": "Order quantity, safety stock, risk scores, action label.",
        },
        {
            "Object": "mart_inventory_recommendation_168h",
            "Layer": "DSS Mart",
            "Grain": "Store-product for 168-hour horizon",
            "Decision use": "Top next-week replenishment recommendations.",
        },
        {
            "Object": "mart_daily_order_plan",
            "Layer": "DSS Mart",
            "Grain": "Date-store-category",
            "Decision use": "Daily store/category replenishment plan.",
        },
        {
            "Object": "mart_category_dss_summary",
            "Layer": "DSS Mart",
            "Grain": "Category-subcategory",
            "Decision use": "Latent demand and stockout exposure by category.",
        },
    ]
)


SQL_EXAMPLES = {
    "Top 168-hour recommendations": """
SELECT
    store_id,
    product_id,
    product_category,
    forecast_units_168h,
    recommended_order_qty_168h,
    avg_stockout_risk_score,
    urgent_hours
FROM mart_inventory_recommendation_168h
ORDER BY recommended_order_qty_168h DESC
LIMIT 10;
""".strip(),
    "Daily order plan": """
SELECT
    date,
    store_id,
    product_category,
    forecast_units,
    safety_stock_units,
    recommended_order_qty,
    avg_stockout_risk_score
FROM mart_daily_order_plan
ORDER BY date, store_id, recommended_order_qty DESC;
""".strip(),
    "Recovered latent demand": """
SELECT
    product_category,
    product_subcategory,
    true_demand_units,
    observed_sales_units,
    recovered_latent_demand_units,
    stockout_rate
FROM mart_category_dss_summary
ORDER BY recovered_latent_demand_units DESC;
""".strip(),
}


st.set_page_config(page_title="RetailForecast Warehouse DSS", layout="wide")


def inject_styles() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600;700&family=Fira+Sans:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Fira Sans', system-ui, sans-serif;
        }}
        .stApp {{
            background:
                radial-gradient(circle at top left, rgba(59, 130, 246, .16), transparent 34rem),
                linear-gradient(180deg, {PALETTE['background']} 0%, #EFF6FF 100%);
            color: {PALETTE['ink']};
        }}
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stDeployButton"],
        #MainMenu,
        footer {{
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }}
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 3rem;
            max-width: 1440px;
        }}
        section[data-testid="stSidebar"] {{
            background: rgba(255, 255, 255, .86);
            border-right: 1px solid rgba(30, 64, 175, .14);
        }}
        h1, h2, h3 {{
            letter-spacing: -.035em;
        }}
        code, pre {{
            font-family: 'Fira Code', ui-monospace, monospace;
        }}
        .rf-hero {{
            border: 1px solid rgba(30, 64, 175, .16);
            background: linear-gradient(135deg, rgba(255, 255, 255, .96), rgba(219, 234, 254, .92));
            border-radius: 28px;
            padding: 26px 30px;
            box-shadow: 0 24px 70px rgba(30, 64, 175, .12);
            margin-bottom: 20px;
        }}
        .rf-eyebrow {{
            color: {PALETTE['primary']};
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: .13em;
            font-size: .78rem;
            margin-bottom: .38rem;
        }}
        .rf-title {{
            color: {PALETTE['ink']};
            font-size: clamp(2.1rem, 4vw, 4.6rem);
            line-height: .98;
            font-weight: 700;
            margin: 0;
        }}
        .rf-copy {{
            color: {PALETTE['muted']};
            font-size: 1.04rem;
            max-width: 860px;
            margin-top: 14px;
        }}
        .rf-pill-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 18px;
        }}
        .rf-pill {{
            border: 1px solid rgba(30, 64, 175, .18);
            background: rgba(255, 255, 255, .76);
            color: #1E3A8A;
            border-radius: 999px;
            padding: 7px 12px;
            font-size: .88rem;
            font-weight: 600;
        }}
        .rf-card {{
            border: 1px solid rgba(30, 64, 175, .15);
            background: rgba(255, 255, 255, .88);
            border-radius: 20px;
            padding: 18px;
            box-shadow: 0 14px 36px rgba(15, 23, 42, .07);
            min-height: 126px;
        }}
        .rf-card-label {{
            color: {PALETTE['muted']};
            font-size: .78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: .09em;
        }}
        .rf-card-value {{
            color: {PALETTE['primary']};
            font-family: 'Fira Code', ui-monospace, monospace;
            font-size: clamp(1.34rem, 2vw, 1.95rem);
            font-weight: 700;
            margin-top: 9px;
            word-break: break-word;
        }}
        .rf-card-note {{
            color: {PALETTE['muted']};
            font-size: .9rem;
            margin-top: 7px;
        }}
        .rf-callout {{
            border-left: 5px solid {PALETTE['accent']};
            background: rgba(255, 251, 235, .9);
            color: #78350F;
            border-radius: 16px;
            padding: 14px 16px;
            margin: 12px 0 18px;
        }}
        .rf-section {{
            border: 1px solid rgba(148, 163, 184, .28);
            background: rgba(255, 255, 255, .82);
            border-radius: 22px;
            padding: 20px;
            margin-bottom: 18px;
        }}
        div[data-testid="stDataFrame"] {{
            border-radius: 18px;
            overflow: hidden;
        }}
        @media (max-width: 768px) {{
            .rf-hero {{ padding: 22px; border-radius: 22px; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            * {{ scroll-behavior: auto !important; transition: none !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def human_number(value: float, digits: int = 0) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "N/A"
    return f"{numeric:,.{digits}f}"


def human_percent(value: float, digits: int = 1) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "N/A"
    return f"{numeric * 100:,.{digits}f}%"


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="rf-card">
            <div class="rf-card-label">{label}</div>
            <div class="rf-card-value">{value}</div>
            <div class="rf-card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <div class="rf-hero">
            <div class="rf-eyebrow">RetailForecast warehouse DSS</div>
            <h1 class="rf-title">Inventory decisions from dimensional facts.</h1>
            <p class="rf-copy">
                This dashboard turns the DuckDB star schema into a manager-ready cockpit: 168-hour order recommendations,
                stockout risk, recovered latent demand, and warehouse validation evidence.
            </p>
            <div class="rf-pill-row">
                <span class="rf-pill">DuckDB warehouse</span>
                <span class="rf-pill">Star schema</span>
                <span class="rf-pill">Hourly grain</span>
                <span class="rf-pill">DSS marts</span>
                <span class="rf-pill">168-hour planning</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def warehouse_mtime() -> float:
    return WAREHOUSE_PATH.stat().st_mtime if WAREHOUSE_PATH.exists() else 0.0


@st.cache_data(show_spinner="Loading warehouse marts...")
def load_warehouse_data(mtime: float) -> dict[str, pd.DataFrame]:
    del mtime
    if not WAREHOUSE_PATH.exists():
        return {}

    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as conn:
        object_rows = conn.sql(
            """
            SELECT table_name AS object_name, table_type AS object_type
            FROM information_schema.tables
            WHERE table_schema = 'main'
            ORDER BY object_type, table_name
            """
        ).fetchall()

        counts = []
        for object_name, object_type in object_rows:
            count = conn.sql(f'SELECT COUNT(*) AS row_count FROM "{object_name}"').fetchone()[0]
            counts.append(
                {
                    "Object": object_name,
                    "Type": object_type,
                    "Rows": int(count),
                }
            )

        hourly_sql = """
            SELECT
                dd.date,
                dt.hour,
                s.store_id,
                p.product_id,
                p.product_category,
                p.product_subcategory,
                r.forecast_units,
                r.safety_stock_units,
                r.recommended_order_qty,
                r.stockout_risk_score,
                r.waste_risk_score,
                r.decision_action
            FROM fact_inventory_recommendation r
            JOIN dim_date dd ON r.date_key = dd.date_key
            JOIN dim_time dt ON r.time_key = dt.time_key
            JOIN dim_store s ON r.store_key = s.store_key
            JOIN dim_product p ON r.product_key = p.product_key
        """

        return {
            "recommendations": conn.sql(
                "SELECT * FROM mart_inventory_recommendation_168h ORDER BY recommended_order_qty_168h DESC"
            ).df(),
            "daily_plan": conn.sql(
                "SELECT * FROM mart_daily_order_plan ORDER BY date, store_id, recommended_order_qty DESC"
            ).df(),
            "categories": conn.sql(
                "SELECT * FROM mart_category_dss_summary ORDER BY recommended_order_qty DESC"
            ).df(),
            "hourly": conn.sql(hourly_sql).df(),
            "metadata": conn.sql("SELECT * FROM warehouse_run_metadata").df(),
            "counts": pd.DataFrame(counts),
        }


def render_missing_warehouse() -> None:
    st.error("Warehouse database was not found.")
    st.markdown(
        f"Expected file: `{WAREHOUSE_PATH}`. Build it before opening this dashboard."
    )
    st.code(
        "uv pip install --python ../.venv/bin/python -r requirements.txt\n"
        "../.venv/bin/python warehouse/build_warehouse.py --skip-xgboost",
        language="bash",
    )


def apply_recommendation_filters(
    recommendations: pd.DataFrame,
    selected_stores: list[str],
    selected_categories: list[str],
    selected_products: list[str],
    min_risk: float,
) -> pd.DataFrame:
    filtered = recommendations.copy()
    if selected_stores:
        filtered = filtered[filtered["store_id"].astype(str).isin(selected_stores)]
    if selected_categories:
        filtered = filtered[filtered["product_category"].astype(str).isin(selected_categories)]
    if selected_products:
        filtered = filtered[filtered["product_id"].astype(str).isin(selected_products)]
    filtered = filtered[filtered["avg_stockout_risk_score"].fillna(0) >= min_risk]
    return filtered


def sidebar_filters(recommendations: pd.DataFrame) -> tuple[list[str], list[str], list[str], float, int]:
    st.sidebar.title("Warehouse DSS")
    st.sidebar.caption("Global filters apply to all dashboard pages.")

    stores = sorted(recommendations["store_id"].astype(str).unique())
    categories = sorted(recommendations["product_category"].astype(str).unique())
    products = sorted(recommendations["product_id"].astype(str).unique())

    selected_stores = st.sidebar.multiselect("Stores", stores, default=[])
    selected_categories = st.sidebar.multiselect("Categories", categories, default=[])
    selected_products = st.sidebar.multiselect("Products", products[:500], default=[])
    min_risk = st.sidebar.slider("Minimum stockout risk", 0.0, 1.0, 0.0, 0.05)
    top_n = st.sidebar.slider("Rows shown", 5, 50, 12)
    return selected_stores, selected_categories, selected_products, min_risk, top_n


def bar_recommendations(df: pd.DataFrame, top_n: int) -> alt.Chart:
    chart_df = df.head(top_n).copy()
    chart_df["item"] = chart_df["store_id"].astype(str) + " / " + chart_df["product_id"].astype(str)
    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopRight=8, cornerRadiusBottomRight=8)
        .encode(
            x=alt.X("recommended_order_qty_168h:Q", title="Recommended order units"),
            y=alt.Y("item:N", title="Store / product", sort="-x"),
            color=alt.Color("avg_stockout_risk_score:Q", title="Stockout risk", scale=alt.Scale(scheme="blues")),
            tooltip=[
                alt.Tooltip("store_id:N", title="Store"),
                alt.Tooltip("product_id:N", title="Product"),
                alt.Tooltip("product_category:N", title="Category"),
                alt.Tooltip("forecast_units_168h:Q", title="Forecast", format=",.2f"),
                alt.Tooltip("recommended_order_qty_168h:Q", title="Order", format=",.0f"),
                alt.Tooltip("avg_stockout_risk_score:Q", title="Risk", format=".2%"),
            ],
        )
        .properties(height=max(300, 28 * min(top_n, len(chart_df))))
    )


def risk_scatter(df: pd.DataFrame) -> alt.Chart:
    chart_df = df.copy()
    chart_df["item"] = chart_df["store_id"].astype(str) + " / " + chart_df["product_id"].astype(str)
    return (
        alt.Chart(chart_df)
        .mark_circle(opacity=.78)
        .encode(
            x=alt.X("forecast_units_168h:Q", title="Forecast units"),
            y=alt.Y("recommended_order_qty_168h:Q", title="Recommended order units"),
            size=alt.Size("urgent_hours:Q", title="Urgent hours", scale=alt.Scale(range=[40, 650])),
            color=alt.Color("avg_stockout_risk_score:Q", title="Stockout risk", scale=alt.Scale(scheme="orangered")),
            tooltip=[
                alt.Tooltip("item:N", title="Store / product"),
                alt.Tooltip("product_category:N", title="Category"),
                alt.Tooltip("forecast_units_168h:Q", title="Forecast", format=",.2f"),
                alt.Tooltip("recommended_order_qty_168h:Q", title="Order", format=",.0f"),
                alt.Tooltip("avg_stockout_risk_score:Q", title="Risk", format=".2%"),
                alt.Tooltip("urgent_hours:Q", title="Urgent hours"),
            ],
        )
        .properties(height=360)
    )


def daily_plan_chart(daily_plan: pd.DataFrame) -> alt.Chart:
    chart_df = daily_plan.copy()
    chart_df["date"] = pd.to_datetime(chart_df["date"])
    daily = (
        chart_df.groupby("date", as_index=False)
        .agg(
            recommended_order_qty=("recommended_order_qty", "sum"),
            forecast_units=("forecast_units", "sum"),
            avg_stockout_risk_score=("avg_stockout_risk_score", "mean"),
        )
        .sort_values("date")
    )
    return (
        alt.Chart(daily)
        .mark_area(line=True, opacity=.28, color=PALETTE["secondary"])
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("recommended_order_qty:Q", title="Recommended order units"),
            tooltip=[
                alt.Tooltip("date:T", title="Date"),
                alt.Tooltip("recommended_order_qty:Q", title="Order", format=",.0f"),
                alt.Tooltip("forecast_units:Q", title="Forecast", format=",.2f"),
                alt.Tooltip("avg_stockout_risk_score:Q", title="Risk", format=".2%"),
            ],
        )
        .properties(height=300)
    )


def category_latent_chart(categories: pd.DataFrame, top_n: int) -> alt.Chart:
    chart_df = categories.head(top_n).copy()
    chart_df["category"] = chart_df["product_category"].astype(str) + " / " + chart_df["product_subcategory"].astype(str)
    melted = chart_df.melt(
        id_vars=["category", "stockout_rate", "avg_stockout_risk_score"],
        value_vars=["observed_sales_units", "recovered_latent_demand_units"],
        var_name="Demand type",
        value_name="Units",
    )
    melted["Demand type"] = melted["Demand type"].map(
        {
            "observed_sales_units": "Observed sales",
            "recovered_latent_demand_units": "Recovered hidden demand",
        }
    )
    return (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("Units:Q", title="Units"),
            y=alt.Y("category:N", title="Category / subcategory", sort="-x"),
            color=alt.Color("Demand type:N", title="Demand type", scale=alt.Scale(range=[PALETTE["secondary"], PALETTE["accent"]])),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("Demand type:N"),
                alt.Tooltip("Units:Q", format=",.2f"),
                alt.Tooltip("stockout_rate:Q", title="Stockout rate", format=".2%"),
            ],
        )
        .properties(height=max(320, 30 * min(top_n, len(chart_df))))
    )


def hourly_heatmap(hourly: pd.DataFrame) -> alt.Chart:
    if hourly.empty:
        return alt.Chart(pd.DataFrame({"x": [], "y": [], "value": []})).mark_rect()
    chart_df = (
        hourly.groupby(["date", "hour"], as_index=False)
        .agg(
            recommended_order_qty=("recommended_order_qty", "sum"),
            stockout_risk_score=("stockout_risk_score", "mean"),
        )
        .sort_values(["date", "hour"])
    )
    chart_df["hour_label"] = chart_df["hour"].map(lambda value: f"{int(value):02d}:00")
    return (
        alt.Chart(chart_df)
        .mark_rect()
        .encode(
            x=alt.X("hour_label:N", title="Hour", sort=None),
            y=alt.Y("date:N", title="Date"),
            color=alt.Color("recommended_order_qty:Q", title="Order units", scale=alt.Scale(scheme="blues")),
            tooltip=[
                alt.Tooltip("date:N", title="Date"),
                alt.Tooltip("hour_label:N", title="Hour"),
                alt.Tooltip("recommended_order_qty:Q", title="Order", format=",.2f"),
                alt.Tooltip("stockout_risk_score:Q", title="Risk", format=".2%"),
            ],
        )
        .properties(height=310)
    )


def filter_daily_plan(
    daily_plan: pd.DataFrame,
    selected_stores: list[str],
    selected_categories: list[str],
) -> pd.DataFrame:
    filtered = daily_plan.copy()
    if selected_stores:
        filtered = filtered[filtered["store_id"].astype(str).isin(selected_stores)]
    if selected_categories:
        filtered = filtered[filtered["product_category"].astype(str).isin(selected_categories)]
    return filtered


def filter_categories(categories: pd.DataFrame, selected_categories: list[str]) -> pd.DataFrame:
    filtered = categories.copy()
    if selected_categories:
        filtered = filtered[filtered["product_category"].astype(str).isin(selected_categories)]
    return filtered.sort_values("recommended_order_qty", ascending=False)


def filter_hourly(
    hourly: pd.DataFrame,
    selected_stores: list[str],
    selected_categories: list[str],
    selected_products: list[str],
) -> pd.DataFrame:
    filtered = hourly.copy()
    if selected_stores:
        filtered = filtered[filtered["store_id"].astype(str).isin(selected_stores)]
    if selected_categories:
        filtered = filtered[filtered["product_category"].astype(str).isin(selected_categories)]
    if selected_products:
        filtered = filtered[filtered["product_id"].astype(str).isin(selected_products)]
    return filtered


def render_overview(
    recommendations: pd.DataFrame,
    daily_plan: pd.DataFrame,
    categories: pd.DataFrame,
    top_n: int,
) -> None:
    total_order = recommendations["recommended_order_qty_168h"].sum()
    total_forecast = recommendations["forecast_units_168h"].sum()
    avg_risk = recommendations["avg_stockout_risk_score"].mean()
    urgent_hours = recommendations["urgent_hours"].sum()

    kpi_cols = st.columns(5)
    with kpi_cols[0]:
        metric_card("168h order units", human_number(total_order), "Total recommended replenishment.")
    with kpi_cols[1]:
        metric_card("Forecast units", human_number(total_forecast, 2), "Expected demand over selected scope.")
    with kpi_cols[2]:
        metric_card("Avg stockout risk", human_percent(avg_risk), "Mean DSS stockout-risk score.")
    with kpi_cols[3]:
        metric_card("Urgent hours", human_number(urgent_hours), "Hours marked urgent by the recommendation fact.")
    with kpi_cols[4]:
        metric_card("Products", human_number(recommendations["product_id"].nunique()), "Distinct products in scope.")

    st.markdown(
        """
        <div class="rf-callout">
            DSS reading: prioritize products with high recommended order quantity, high urgent hours, and elevated stockout risk.
            The dashboard aggregates from dimensional facts, not from raw notebook rows.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("### Top 168-hour order recommendations")
        st.altair_chart(bar_recommendations(recommendations, top_n), use_container_width=True)
    with right:
        st.markdown("### Forecast volume vs order quantity")
        st.altair_chart(risk_scatter(recommendations.head(max(50, top_n))), use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Daily order plan")
        if daily_plan.empty:
            st.info("No daily plan rows match the filters.")
        else:
            st.altair_chart(daily_plan_chart(daily_plan), use_container_width=True)
    with right:
        st.markdown("### Category hidden demand")
        if categories.empty:
            st.info("No category rows match the filters.")
        else:
            st.altair_chart(category_latent_chart(categories, min(top_n, 14)), use_container_width=True)


def render_decision_workbench(recommendations: pd.DataFrame, hourly: pd.DataFrame, top_n: int) -> None:
    st.markdown("### Decision Workbench")
    st.write("Use this page during the final demo to explain exact order recommendations and the hour-level evidence behind them.")

    if recommendations.empty:
        st.warning("No recommendation rows match the current filters.")
        return

    focus_options = recommendations.head(500).copy()
    focus_options["label"] = (
        focus_options["store_id"].astype(str)
        + " / product "
        + focus_options["product_id"].astype(str)
        + " / order "
        + focus_options["recommended_order_qty_168h"].round(0).astype(int).astype(str)
    )
    selected_label = st.selectbox("Focus recommendation", focus_options["label"].tolist())
    focus_row = focus_options[focus_options["label"] == selected_label].iloc[0]

    focus_cols = st.columns(5)
    with focus_cols[0]:
        metric_card("Store", str(focus_row["store_id"]), "Decision location.")
    with focus_cols[1]:
        metric_card("Product", str(focus_row["product_id"]), str(focus_row["product_category"]))
    with focus_cols[2]:
        metric_card("Forecast", human_number(focus_row["forecast_units_168h"], 2), "Expected demand units.")
    with focus_cols[3]:
        metric_card("Recommended order", human_number(focus_row["recommended_order_qty_168h"]), "Including safety stock.")
    with focus_cols[4]:
        metric_card("Stockout risk", human_percent(focus_row["avg_stockout_risk_score"]), "Average risk score.")

    focus_hourly = hourly[
        (hourly["store_id"].astype(str) == str(focus_row["store_id"]))
        & (hourly["product_id"].astype(str) == str(focus_row["product_id"]))
    ]

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Hourly order heatmap")
        st.altair_chart(hourly_heatmap(focus_hourly), use_container_width=True)
    with right:
        st.markdown("#### Action distribution")
        if focus_hourly.empty:
            st.info("No hourly rows for this focus product.")
        else:
            action_rows = (
                focus_hourly.groupby("decision_action", as_index=False)
                .agg(hours=("hour", "count"), recommended_order_qty=("recommended_order_qty", "sum"))
                .sort_values("recommended_order_qty", ascending=False)
            )
            chart = (
                alt.Chart(action_rows)
                .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
                .encode(
                    x=alt.X("decision_action:N", title="Decision action"),
                    y=alt.Y("recommended_order_qty:Q", title="Order units"),
                    color=alt.Color("decision_action:N", legend=None, scale=alt.Scale(range=[PALETTE["accent"], PALETTE["secondary"], PALETTE["success"]])),
                    tooltip=["decision_action", "hours", alt.Tooltip("recommended_order_qty:Q", format=",.2f")],
                )
                .properties(height=310)
            )
            st.altair_chart(chart, use_container_width=True)
            st.dataframe(action_rows, use_container_width=True, hide_index=True)

    st.markdown("#### Recommendation list")
    display_cols = [
        "store_id",
        "product_id",
        "product_category",
        "product_subcategory",
        "selected_model",
        "forecast_units_168h",
        "safety_stock_units_168h",
        "recommended_order_qty_168h",
        "avg_stockout_risk_score",
        "avg_waste_risk_score",
        "urgent_hours",
        "planned_hours",
    ]
    st.dataframe(
        recommendations[display_cols].head(top_n).style.format(
            {
                "forecast_units_168h": "{:,.2f}",
                "safety_stock_units_168h": "{:,.2f}",
                "recommended_order_qty_168h": "{:,.0f}",
                "avg_stockout_risk_score": "{:.2%}",
                "avg_waste_risk_score": "{:.2%}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_risk_and_demand(categories: pd.DataFrame, hourly: pd.DataFrame, top_n: int) -> None:
    st.markdown("### Risk and Demand")
    st.write("This page explains why the warehouse stores true demand and latent demand gap instead of relying only on observed sales.")

    if categories.empty:
        st.warning("No category rows match the current filters.")
        return

    total_true = categories["true_demand_units"].sum()
    total_observed = categories["observed_sales_units"].sum()
    total_gap = categories["recovered_latent_demand_units"].sum()
    avg_stockout = categories["stockout_rate"].mean()

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        metric_card("True demand", human_number(total_true, 2), "Recovered demand signal.")
    with kpi_cols[1]:
        metric_card("Observed sales", human_number(total_observed, 2), "Raw censored demand.")
    with kpi_cols[2]:
        metric_card("Recovered gap", human_number(total_gap, 2), "Estimated hidden demand.")
    with kpi_cols[3]:
        metric_card("Stockout rate", human_percent(avg_stockout), "Average category exposure.")

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Observed vs recovered demand")
        st.altair_chart(category_latent_chart(categories, top_n), use_container_width=True)
    with right:
        st.markdown("#### Order pressure by category")
        chart_df = categories.head(top_n).copy()
        chart_df["category"] = chart_df["product_category"].astype(str) + " / " + chart_df["product_subcategory"].astype(str)
        chart = (
            alt.Chart(chart_df)
            .mark_circle(opacity=.78)
            .encode(
                x=alt.X("recovered_latent_demand_units:Q", title="Recovered hidden demand"),
                y=alt.Y("recommended_order_qty:Q", title="Recommended order"),
                size=alt.Size("true_demand_units:Q", title="True demand", scale=alt.Scale(range=[50, 900])),
                color=alt.Color("stockout_rate:Q", title="Stockout rate", scale=alt.Scale(scheme="orangered")),
                tooltip=[
                    alt.Tooltip("category:N", title="Category"),
                    alt.Tooltip("true_demand_units:Q", title="True demand", format=",.2f"),
                    alt.Tooltip("recovered_latent_demand_units:Q", title="Recovered gap", format=",.2f"),
                    alt.Tooltip("recommended_order_qty:Q", title="Order", format=",.0f"),
                    alt.Tooltip("stockout_rate:Q", title="Stockout", format=".2%"),
                ],
            )
            .properties(height=380)
        )
        st.altair_chart(chart, use_container_width=True)

    st.markdown("#### Hourly risk heatmap")
    st.altair_chart(hourly_heatmap(hourly), use_container_width=True)


def render_warehouse_explorer(
    metadata: pd.DataFrame,
    counts: pd.DataFrame,
) -> None:
    st.markdown("### Warehouse Explorer")
    st.write("Use this page to prove the application is backed by a real dimensional warehouse and not only an ML notebook.")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Object inventory")
        st.dataframe(counts, use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Run metadata")
        st.dataframe(metadata, use_container_width=True, hide_index=True)

    st.markdown("#### Schema catalog")
    st.dataframe(SCHEMA_CATALOG, use_container_width=True, hide_index=True)

    st.markdown("#### Reusable DSS SQL")
    selected_query = st.selectbox("SQL example", list(SQL_EXAMPLES.keys()))
    st.code(SQL_EXAMPLES[selected_query], language="sql")


def main() -> None:
    inject_styles()
    render_hero()

    data = load_warehouse_data(warehouse_mtime())
    if not data:
        render_missing_warehouse()
        return

    recommendations = data["recommendations"]
    selected_stores, selected_categories, selected_products, min_risk, top_n = sidebar_filters(recommendations)

    filtered_recommendations = apply_recommendation_filters(
        recommendations,
        selected_stores,
        selected_categories,
        selected_products,
        min_risk,
    )
    filtered_daily = filter_daily_plan(data["daily_plan"], selected_stores, selected_categories)
    filtered_categories = filter_categories(data["categories"], selected_categories)
    filtered_hourly = filter_hourly(data["hourly"], selected_stores, selected_categories, selected_products)

    if filtered_recommendations.empty:
        st.warning("No recommendations match the selected filters. Lower the risk threshold or clear filters.")
        return

    page = st.sidebar.radio(
        "Dashboard page",
        ["Executive Overview", "Decision Workbench", "Risk and Demand", "Warehouse Explorer"],
    )

    if page == "Executive Overview":
        render_overview(filtered_recommendations, filtered_daily, filtered_categories, top_n)
    elif page == "Decision Workbench":
        render_decision_workbench(filtered_recommendations, filtered_hourly, top_n)
    elif page == "Risk and Demand":
        render_risk_and_demand(filtered_categories, filtered_hourly, top_n)
    else:
        render_warehouse_explorer(data["metadata"], data["counts"])


if __name__ == "__main__":
    main()
