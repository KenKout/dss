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

### 9.1 Source-To-Warehouse Transformation Detail

The warehouse builder converts notebook and model artifacts into a DuckDB dimensional warehouse. The complete lineage is:

```text
FreshRetailNet source
    -> pipeline_final.ipynb
    -> sample_xgb.pkl, sample_chronos_hist.pkl, trained_model_xgboost.pkl, meta_model_stacker.pkl
    -> warehouse/build_warehouse.py
    -> warehouse/retail_forecast.duckdb
    -> DSS marts and warehouse_dashboard.py
```

The raw FreshRetailNet data is first processed by the notebook pipeline. The warehouse script does not read the raw dataset directly. Instead, it reads the exported artifacts that already contain engineered demand, promotion, stockout, weather, and forecasting features.

### 9.2 Extraction Layer

The script starts in `main()` by resolving file paths and loading the main source artifact:

```python
require_file(args.sample_xgb, "sample_xgb.pkl")
sample = read_pickle(args.sample_xgb)
```

The required artifact is `sample_xgb.pkl`. It must contain a pandas DataFrame. This file defines the base warehouse grain:

```text
one row per store_id + product_id + timestamp hour
```

Additional artifacts are loaded when available:

| Artifact | Transformation use |
|---|---|
| `sample_xgb.pkl` | Main store-product-hour source for dimensions and demand facts |
| `sample_chronos_hist.pkl` | Historical demand source for warehouse baseline forecasts |
| `trained_model_xgboost.pkl` | Optional model used to materialize XGBoost forecast facts |
| `meta_model_stacker.pkl` | Optional ensemble weights written to warehouse metadata |

### 9.3 Normalization Layer

Normalization is handled by `normalize_sample()`. This function standardizes source columns before loading dimensions and facts.

| Source issue | Warehouse transformation |
|---|---|
| Missing `id` | Creates `id = store_id + "_" + product_id` |
| Date column may be named `date` or `timestamp` | Converts the available column into a normalized pandas datetime |
| Missing or invalid `hour` | Extracts the hour from the parsed timestamp |
| Mixed date and hour format | Rebuilds `timestamp` as normalized date plus hour |
| Missing text attributes | Fills defaults such as `unknown` or `none` |
| Numeric values stored as text or missing | Coerces values with `pd.to_numeric()` and applies defaults |
| Discount stored as continuous value | Converts it into a warehouse-friendly `discount_band` |

The normalized time keys are created as:

```python
df["timestamp"] = df["date"].dt.normalize() + pd.to_timedelta(df["hour"], unit="h")
df["date_key"] = df["timestamp"].dt.strftime("%Y%m%d").astype(int)
df["time_key"] = df["hour"].astype(int)
```

The demand measures are also standardized in this stage:

```python
df["observed_demand"] = numeric(df["units_ordered"], default=0.0)
df["true_demand"] = pd.to_numeric(df["true_demand"], errors="coerce")
df["demand_signal"] = df["true_demand"].fillna(df["observed_demand"]).clip(lower=0)
df["latent_demand_gap"] = (df["demand_signal"] - df["observed_demand"]).clip(lower=0)
```

This logic separates actual observed sales from recovered demand. If `true_demand` exists, it is treated as the best estimate of customer demand. If it is missing, the script falls back to observed sales. The `latent_demand_gap` captures hidden demand that may have been lost because of stockouts.

Discount values are converted into analytical bands:

| Discount range | Warehouse band |
|---|---|
| `0` | `none` |
| `0 < discount <= 0.25` | `low` |
| `0.25 < discount <= 0.50` | `medium` |
| `0.50 < discount <= 0.75` | `high` |
| `discount > 0.75` | `very_high` |

### 9.4 Dimension Load

Dimensions are generated by `build_dimensions()`. The script deduplicates normalized source attributes and assigns surrogate keys where needed.

| Dimension | Source columns | Transformation |
|---|---|---|
| `dim_date` | `date_key`, `timestamp` | Deduplicates dates and derives day, month, year, day of week, week of year, and weekend flag |
| `dim_time` | Static 0-23 hour range | Creates one row per hour and assigns `day_part` |
| `dim_store` | `store_id`, `location` | Deduplicates stores and assigns `store_key` |
| `dim_product` | `product_id`, `product_category`, `product_subcategory` | Deduplicates products and assigns `product_key` |
| `dim_promotion` | `promotion_type`, `is_promotion`, `holiday`, `discount_band` | Deduplicates promotion contexts and assigns `promotion_key` |
| `dim_model` | Static model metadata | Creates rows for `warehouse_baseline` and `xgboost` |

The model dimension contains two possible forecasting sources:

| `model_key` | `model_code` | Meaning |
|---:|---|---|
| 1 | `warehouse_baseline` | Historical hourly baseline generated inside the warehouse build |
| 2 | `xgboost` | Optional trained XGBoost model loaded from `trained_model_xgboost.pkl` |

### 9.5 Surrogate Key Attachment

The normalized rows still contain business attributes such as `store_id`, `product_id`, and `promotion_type`. The function `attach_dimension_keys()` joins those rows back to the generated dimensions so each source row receives warehouse foreign keys.

```python
keyed = df.merge(dims["dim_store"], on=["store_id", "location"], how="left")
keyed = keyed.merge(dims["dim_product"], on=["product_id", "product_category", "product_subcategory"], how="left")
keyed = keyed.merge(dims["dim_promotion"], on=["promotion_type", "is_promotion", "holiday", "discount_band"], how="left")
```

After this step, each warehouse fact row can reference:

```text
date_key, time_key, store_key, product_key, promotion_key
```

### 9.6 Demand Fact Load

The demand fact table is created by `build_demand_fact()` as `fact_demand_hourly`.

Its grain is:

```text
one row per store-product-hour
```

The table keeps both raw operational signals and recovered demand signals:

| Fact column | Meaning |
|---|---|
| `observed_demand` | Source `units_ordered`, representing actual observed sales or orders |
| `true_demand` | Recovered demand signal, using `true_demand` when available and observed demand otherwise |
| `latent_demand_gap` | Hidden demand calculated as `true_demand - observed_demand`, clipped at zero |
| `stockout_flag` | Indicates whether inventory availability likely censored demand |
| `stock_on_hand` | Available inventory context when present in the source |
| `discount` | Numeric discount used in promotion analysis |
| `selling_price`, `product_price` | Price context when present in the source |
| `store_traffic_lag_1h` | Recent store traffic signal |
| `category_momentum` | Category-level demand momentum feature |
| `days_since_last_sale` | Product recency feature |
| `weather_condition` | Weather context retained for analysis |

The output is tagged with:

```python
fact["source_system"] = "sample_xgb.pkl"
```

### 9.7 Forecast Fact Load

The forecast fact table is created by `build_forecast_fact()` as `fact_forecast_hourly`.

Its grain is:

```text
one row per store-product-hour-model
```

The script always attempts to create a warehouse baseline forecast. It may also create XGBoost forecast rows if the local model can be loaded.

Baseline forecast logic is implemented in `build_baseline_forecast()`. If `sample_chronos_hist.pkl` exists and contains `id`, `timestamp`, and `target`, the script computes historical averages in fallback order:

| Priority | Baseline source |
|---:|---|
| 1 | Average `target` for the same `id` and hour |
| 2 | Average `target` for the same `id` |
| 3 | Average `target` for the same hour |
| 4 | Global average target |
| 5 | Current observed demand fallback if the Chronos history artifact is unavailable or invalid |

The XGBoost forecast logic is implemented in `try_xgboost_predictions()`. If `trained_model_xgboost.pkl` exists and `--skip-xgboost` is not used, the script loads the model, prepares the expected features, predicts demand, and clips negative forecasts to zero.

```python
model = read_pickle(model_path)
features = prediction_features(df, model)
predictions = model.predict(features)
```

Each forecast row stores:

| Forecast field | Meaning |
|---|---|
| `model_key` | Forecast source from `dim_model` |
| `forecast_units` | Predicted demand units for the hour |
| `forecast_horizon_hours` | Fixed to `168`, matching the next-week DSS horizon |
| `forecast_run` | UTC timestamp for the warehouse build |
| `source_artifact` | Artifact used to generate the forecast |

### 9.8 Recommendation Fact Load

The recommendation fact table is created by `build_recommendation_fact()` as `fact_inventory_recommendation`.

This table converts forecasts into decision-support recommendations. First, the script selects one forecast per store-product-hour. XGBoost is preferred when available because it has a lower selection priority value:

| Model | Selection priority |
|---|---:|
| XGBoost | 10 |
| Warehouse baseline | 20 |

Then the selected forecast is joined with demand context from `fact_demand_hourly`, including stockout flags, latent demand gap, discount, and stock on hand.

Safety stock is calculated as:

```text
safety_stock_units = forecast_units * (0.10 + promotion_buffer + stockout_buffer)
```

The buffers are:

| Buffer | Rule |
|---|---|
| Base buffer | Always 10 percent |
| Promotion buffer | Add 5 percent when `discount > 0` |
| Stockout buffer | Add 15 percent when `stockout_flag > 0` |

Recommended order quantity is calculated as:

```text
recommended_order_qty = forecast_units + safety_stock_units - stock_on_hand
```

The result is clipped at zero so the warehouse never recommends negative orders.

The stockout risk score combines stockout history, hidden demand, and promotion pressure:

```text
stockout_risk_score =
    0.45 * stockout_flag
  + 0.35 * latent_demand_gap / (forecast_units + 1)
  + 0.20 * promotion_buffer
```

The waste risk score estimates over-ordering risk:

```text
waste_risk_score = recommended_order_qty / (forecast_units + 1) - 1
```

The final action is assigned as:

| Rule | `decision_action` |
|---|---|
| `stockout_risk_score >= 0.55` | `urgent_restock` |
| `recommended_order_qty > 0` | `planned_restock` |
| Otherwise | `monitor` |

### 9.9 Metadata And Warehouse Write

The table `warehouse_run_metadata` is created by `metadata_table()`. It stores the warehouse name, grain, source row count, artifact paths, XGBoost load status, optional ensemble weights, and build timestamp.

The function `write_warehouse()` writes all pandas DataFrames into DuckDB tables, replacing the previous DuckDB file if it exists:

```python
conn.register(f"_{table_name}", frame)
conn.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _{table_name}")
```

The final physical warehouse contains:

```text
dim_date
dim_time
dim_store
dim_product
dim_promotion
dim_model
fact_demand_hourly
fact_forecast_hourly
fact_inventory_recommendation
warehouse_run_metadata
```

### 9.10 Mart Build

After writing the physical tables, `write_warehouse()` creates three DuckDB views for decision support.

| Mart view | Transformation purpose |
|---|---|
| `mart_inventory_recommendation_168h` | Aggregates hourly recommendations into next-week store-product order quantities |
| `mart_daily_order_plan` | Aggregates recommendations by date, store, and product category |
| `mart_category_dss_summary` | Compares true demand, observed sales, recovered latent demand, stockout rate, and recommended order quantity by category |

These marts are the final manager-facing layer used by the dashboard and demo queries.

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
