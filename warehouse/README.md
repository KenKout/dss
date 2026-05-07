# RetailForecast Data Warehouse

This folder turns the forecasting project into a reproducible Data Warehouse and Decision Support System deliverable for CO4031.

The warehouse is built with DuckDB from the notebook artifacts already produced by `pipeline_final.ipynb`:

- `sample_xgb.pkl`: hourly store-product feature/evaluation sample.
- `sample_chronos_hist.pkl`: historical hourly demand used for a warehouse baseline forecast.
- `trained_model_xgboost.pkl`: optional ML forecast source. On macOS, XGBoost may require `libomp`; if unavailable, the builder still creates the warehouse with the historical baseline forecast.
- `meta_model_stacker.pkl`: static XGBoost/Chronos weights stored as run metadata.

## Build

From `RetailForecast/`:

```bash
uv pip install --python ../.venv/bin/python -r requirements.txt
../.venv/bin/python warehouse/build_warehouse.py
```

If the local XGBoost runtime cannot load, use the warehouse baseline only:

```bash
../.venv/bin/python warehouse/build_warehouse.py --skip-xgboost
```

Output:

```text
warehouse/retail_forecast.duckdb
```

The `.duckdb` file is generated and ignored by Git. Rebuild it from the committed script and artifacts before the final demo.

## Architecture

```mermaid
flowchart LR
    A[FreshRetailNet / Notebook Artifacts] --> B[Warehouse Builder]
    B --> C[Dimension Tables]
    B --> D[Demand Fact]
    B --> E[Forecast Fact]
    E --> F[Inventory Recommendation Fact]
    D --> F
    F --> G[Decision Marts]
    G --> H[Manager Dashboard / Final Demo]
```

## Star Schema

Grain: one row per `store_id + product_id + timestamp hour`.

Dimensions:

| Table | Purpose |
|---|---|
| `dim_date` | Date, day, week, month, year, weekend flag. |
| `dim_time` | Hour and day-part analysis. |
| `dim_store` | Store/location dimension. |
| `dim_product` | Product/category/subcategory dimension. |
| `dim_promotion` | Promotion, holiday, and discount-band context. |
| `dim_model` | Forecast model metadata for baseline and XGBoost. |

Facts:

| Table | Grain | Purpose |
|---|---|---|
| `fact_demand_hourly` | Store-product-hour | Observed sales, recovered true demand, stockout flag, price, discount, and latent demand gap. |
| `fact_forecast_hourly` | Store-product-hour-model | Forecast units generated from the warehouse historical baseline and, when available, XGBoost. |
| `fact_inventory_recommendation` | Store-product-hour | Selected forecast, safety stock, recommended order quantity, stockout risk, waste risk, and decision action. |

Decision marts:

| View | Decision supported |
|---|---|
| `mart_inventory_recommendation_168h` | Which products should each store order for the next week? |
| `mart_daily_order_plan` | What is the daily restocking plan by store and category? |
| `mart_category_dss_summary` | Which categories have high latent demand, stockout exposure, and replenishment need? |

## Example DSS Queries

Open the warehouse:

```bash
duckdb warehouse/retail_forecast.duckdb
```

Top 10 168-hour order recommendations:

```sql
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
```

Categories with the largest recovered latent demand:

```sql
SELECT
    product_category,
    product_subcategory,
    true_demand_units,
    observed_sales_units,
    recovered_latent_demand_units,
    stockout_rate,
    recommended_order_qty
FROM mart_category_dss_summary
ORDER BY recovered_latent_demand_units DESC
LIMIT 10;
```

Daily restocking plan:

```sql
SELECT
    date,
    store_id,
    product_category,
    forecast_units,
    safety_stock_units,
    recommended_order_qty,
    avg_stockout_risk_score
FROM mart_daily_order_plan
ORDER BY date, store_id, recommended_order_qty DESC
LIMIT 50;
```

## CO4031 Positioning

This warehouse makes the project explicitly course-aligned:

- Data warehouse: dimensional star schema with fact and dimension tables.
- DSS: decision marts answer inventory ordering and stockout-risk questions for managers.
- Modern decision support: warehouse facts feed ML/forecasting and an interactive Streamlit application.
- Evaluation: the forecast layer can be compared using MAE, RMSE, WMAPE, and Bias from the report/notebook.

## Warehouse Dashboard

The dedicated dashboard is available at `../warehouse_dashboard.py`.

```bash
streamlit run warehouse_dashboard.py
```

Dashboard pages:

| Page | Purpose |
|---|---|
| Executive Overview | KPI cards, top order recommendations, forecast-vs-order chart, daily order plan, and category hidden demand. |
| Decision Workbench | Focused store-product recommendation with hourly heatmap and action distribution. |
| Risk and Demand | Explains observed sales vs recovered latent demand and stockout exposure. |
| Warehouse Explorer | Shows object counts, metadata, schema catalog, and reusable DSS SQL queries. |

The full explanation is documented in `WAREHOUSE_DETAIL_REPORT.md`.
