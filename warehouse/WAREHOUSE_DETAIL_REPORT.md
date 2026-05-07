# RetailForecast Warehouse Detail Report

## 1. Purpose

This document describes the data warehouse and decision support layer added to RetailForecast for the CO4031 final submission. The original project already contained a strong forecasting pipeline and Streamlit application. The warehouse layer makes the solution explicit as a Data Warehouse and Decision Support System by adding a dimensional model, fact tables, analytical marts, and a manager-facing dashboard.

The DSS goal is to help category managers answer one operational question:

```text
For each store and product, how many units should be ordered for the next 168 hours, and which decisions are most urgent?
```

## 2. Business Context

Fresh retail organizations manage products with short shelf lives, sparse hourly demand, promotion-driven spikes, and frequent stockout periods. Observed sales alone are not enough because stockouts censor actual demand. If a product is unavailable, the sales record may be zero even though customers wanted to buy it.

The warehouse stores both observed demand and recovered true demand so managers can distinguish between low sales and hidden demand caused by stockouts.

## 3. Decision Makers

| Decision maker | Decision supported | Warehouse evidence |
|---|---|---|
| Inventory staff | Immediate restocking and stockout monitoring | `fact_inventory_recommendation`, `mart_daily_order_plan` |
| Category manager | Weekly product/store order quantities | `mart_inventory_recommendation_168h` |
| Store manager | Store-level demand pressure and risk | `dim_store`, `fact_demand_hourly`, `fact_inventory_recommendation` |
| Executive manager | Category performance and replenishment risk | `mart_category_dss_summary` |

## 4. Warehouse Architecture

```mermaid
flowchart LR
    A[FreshRetailNet source] --> B[pipeline_final.ipynb]
    B --> C[sample_xgb.pkl]
    B --> D[sample_chronos_hist.pkl]
    B --> E[trained_model_xgboost.pkl]
    C --> F[warehouse/build_warehouse.py]
    D --> F
    E --> F
    F --> G[DuckDB star schema]
    G --> H[DSS marts]
    H --> I[warehouse_dashboard.py]
    H --> J[Final report and demo]
```

The implementation uses DuckDB because it is portable, file-based, fast for analytical queries, and easy to reproduce on a student machine without maintaining a database server.

## 5. Data Sources

| Artifact | Origin | Warehouse use |
|---|---|---|
| `sample_xgb.pkl` | Exported by `pipeline_final.ipynb` | Main hourly feature and demand source |
| `sample_chronos_hist.pkl` | Exported by `pipeline_final.ipynb` | Historical hourly baseline forecast source |
| `trained_model_xgboost.pkl` | Exported by training pipeline | Optional ML forecast materialization |
| `meta_model_stacker.pkl` | Exported by ensemble pipeline | Stores XGBoost/Chronos weights in warehouse metadata |

## 6. Warehouse Grain

The main analytical grain is:

```text
one row per store_id + product_id + timestamp hour
```

This grain was selected because the DSS makes hourly and weekly restocking decisions. The 168-hour forecast horizon is an aggregation of this base grain.

## 7. Star Schema

### 7.1 Dimension Tables

| Table | Primary key | Description |
|---|---|---|
| `dim_date` | `date_key` | Calendar attributes for daily and weekly analysis |
| `dim_time` | `time_key` | Hour and day-part attributes |
| `dim_store` | `store_key` | Store and location attributes |
| `dim_product` | `product_key` | Product, category, and subcategory attributes |
| `dim_promotion` | `promotion_key` | Promotion, holiday, and discount-band context |
| `dim_model` | `model_key` | Forecast model metadata |

### 7.2 Fact Tables

| Table | Grain | Main measures |
|---|---|---|
| `fact_demand_hourly` | Store-product-hour | `observed_demand`, `true_demand`, `latent_demand_gap`, `stockout_flag`, `discount`, `stock_on_hand` |
| `fact_forecast_hourly` | Store-product-hour-model | `forecast_units`, `forecast_horizon_hours`, `forecast_run` |
| `fact_inventory_recommendation` | Store-product-hour | `forecast_units`, `safety_stock_units`, `recommended_order_qty`, `stockout_risk_score`, `waste_risk_score`, `decision_action` |

## 8. Dimensional Model Diagram

```mermaid
erDiagram
    dim_date ||--o{ fact_demand_hourly : date_key
    dim_time ||--o{ fact_demand_hourly : time_key
    dim_store ||--o{ fact_demand_hourly : store_key
    dim_product ||--o{ fact_demand_hourly : product_key
    dim_promotion ||--o{ fact_demand_hourly : promotion_key

    dim_date ||--o{ fact_forecast_hourly : date_key
    dim_time ||--o{ fact_forecast_hourly : time_key
    dim_store ||--o{ fact_forecast_hourly : store_key
    dim_product ||--o{ fact_forecast_hourly : product_key
    dim_promotion ||--o{ fact_forecast_hourly : promotion_key
    dim_model ||--o{ fact_forecast_hourly : model_key

    dim_date ||--o{ fact_inventory_recommendation : date_key
    dim_time ||--o{ fact_inventory_recommendation : time_key
    dim_store ||--o{ fact_inventory_recommendation : store_key
    dim_product ||--o{ fact_inventory_recommendation : product_key
    dim_promotion ||--o{ fact_inventory_recommendation : promotion_key
    dim_model ||--o{ fact_inventory_recommendation : model_key
```

## 9. ETL Flow

The ETL process is implemented in `warehouse/build_warehouse.py`.

| Step | Transformation |
|---|---|
| Extract | Load notebook artifacts from pickle files |
| Normalize | Parse timestamps, derive date and hour keys, coerce numeric measures |
| Dimension load | Deduplicate date, time, store, product, promotion, and model records |
| Demand fact load | Store observed demand, recovered true demand, stockout, price, and promotion signals |
| Forecast fact load | Generate historical hourly baseline forecasts and optionally XGBoost forecasts |
| Recommendation fact load | Add safety stock, recommended order quantity, risk scores, and decision action |
| Mart build | Create SQL views for final decision support questions |

Build command:

```bash
uv pip install --python ../.venv/bin/python -r requirements.txt
../.venv/bin/python warehouse/build_warehouse.py
```

Baseline-only build command when local XGBoost runtime support is unavailable:

```bash
../.venv/bin/python warehouse/build_warehouse.py --skip-xgboost
```

## 10. DSS Marts

| Mart | Decision question |
|---|---|
| `mart_inventory_recommendation_168h` | Which store-product pairs require the largest next-week orders? |
| `mart_daily_order_plan` | How much should each store order by date and category? |
| `mart_category_dss_summary` | Which categories have high stockout exposure and recovered hidden demand? |

## 11. Example Queries

Top 168-hour recommendations:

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

Daily order plan:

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
ORDER BY date, store_id, recommended_order_qty DESC;
```

Recovered latent demand by category:

```sql
SELECT
    product_category,
    product_subcategory,
    true_demand_units,
    observed_sales_units,
    recovered_latent_demand_units,
    stockout_rate
FROM mart_category_dss_summary
ORDER BY recovered_latent_demand_units DESC;
```

## 12. Dashboard Design

The dedicated dashboard is implemented in `warehouse_dashboard.py`. It uses a data-dense professional design for operational decision support.

Design system:

| Token | Choice |
|---|---|
| Style | Data-dense operational dashboard |
| Primary color | `#1E40AF` |
| Secondary color | `#3B82F6` |
| Accent color | `#F59E0B` |
| Background | `#F8FAFC` |
| Typography | Fira Sans for UI, Fira Code for numeric KPIs |

Dashboard pages:

| Page | Purpose |
|---|---|
| Executive Overview | Show total recommendation volume, stockout risk, urgent hours, top products, and daily plan trend |
| Decision Workbench | Filter by store/category/product and inspect the exact recommended order list |
| Risk and Demand | Compare true demand, observed demand, recovered hidden demand, and stockout risk by category |
| Warehouse Explorer | Show table counts, schema, metadata, and reusable SQL queries |

Run command:

```bash
streamlit run warehouse_dashboard.py
```

## 13. Validation Evidence

The current build from the available artifacts produced:

| Object | Rows |
|---|---:|
| `dim_date` | 7 |
| `dim_time` | 24 |
| `dim_store` | 3 |
| `dim_product` | 134 |
| `dim_promotion` | 11 |
| `dim_model` | 2 |
| `fact_demand_hourly` | 33,600 |
| `fact_forecast_hourly` | 33,600 |
| `fact_inventory_recommendation` | 33,600 |
| `mart_inventory_recommendation_168h` | 200 |
| `mart_daily_order_plan` | 329 |
| `mart_category_dss_summary` | 39 |

These counts show that the warehouse is not only conceptual. It is generated from real artifacts and contains queryable dimensions, facts, and marts.

## 14. Simon's DSS Framework Mapping

| Phase | RetailForecast implementation |
|---|---|
| Intelligence | Detect stockout exposure, latent demand gaps, and high-demand categories from warehouse facts |
| Design | Generate forecast alternatives through warehouse baseline and ML/foundation models |
| Choice | Rank store-product recommendations using order quantity and risk scores |
| Implementation | Present recommendations in Streamlit and expose model inference through Ray Serve |

## 15. Final Demo Script

Recommended final demo sequence:

1. Run `warehouse/build_warehouse.py` and show the generated DuckDB tables.
2. Open `warehouse_dashboard.py` and show the Executive Overview KPIs.
3. Use Decision Workbench filters to select one store and category.
4. Show the top recommended products and explain forecast units, safety stock, risk score, and order quantity.
5. Open Risk and Demand to show why observed sales alone are insufficient.
6. Open Warehouse Explorer to show the star schema and reusable SQL queries.
7. Optionally run `app.py` and demonstrate the forecasting API dashboard.

## 16. Limitations and Future Work

| Limitation | Future improvement |
|---|---|
| XGBoost local loading may require macOS `libomp` | Install `libomp` or run in the intended serving environment |
| Current recommendation formula is rule-based on top of forecasts | Tune safety stock using service-level targets and lead-time variance |
| DuckDB file is local | Deploy to PostgreSQL, BigQuery, Snowflake, or another managed warehouse for production |
| Current dashboard is single-user | Add authentication, user roles, and saved scenario plans |

## 17. Conclusion

The added warehouse layer changes RetailForecast from a forecasting-only application into a course-aligned Data Warehouse and Decision Support System. It provides a clear dimensional model, reproducible ETL, fact tables, analytical marts, and an interactive dashboard for decision makers.
